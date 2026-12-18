# !/usr/bin/python
# coding=utf-8
"""The Scene Exporter's orchestration shell, written once for both DCCs.

mayatk's and blendertk's ``SceneExporter`` subclass :class:`SceneExporterBase`
for its configuration and add only what reaches their scene: the export write
itself (``perform_export``), the object scope, the FBX/USD options and presets,
and the naming tokens a scene spells.  They override none of it: what the
shell reads of the scene comes through the host's scene store (``STORE``).
What they share is here: the logging setup, the run's ``(current, total,
message)`` progress stream, the task pipeline run with its per-check override
decision, the export button's contract
(:meth:`SceneExporterBase.run_config_from_values` over
:class:`~pythontk.ExportProfile`), the export folder, and the run log -- one
file per scene in the per-user cache (:class:`~pythontk.RunLog`).

Configuration (set on the DCC subclass; defaults describe no scene) and the
two seams a panel answers:

=====================================  ======================================
``TASK_MANAGER_CLASS``                 the host's ``TaskManager`` (a
                                       :class:`~pythontk.SceneTasksBase`),
                                       built with the exporter's logger
``STORE``                              the host's scene store (a
                                       :class:`~pythontk.SceneStoreBase`, its
                                       ``DataNodes``): ``scene_path()`` is the
                                       open scene's saved path, ``""`` unsaved
``KEPT_EDITS_ADVICE``                  what a run that stopped before its
                                       write tells the user about the edits
                                       it kept
``NAME_TOKENS``, ``name_context()``    the naming tokens a scene spells, and
                                       their values in the open scene (the
                                       host adds the method)
``confirm(question)``                  consent for an export-time side effect
                                       (a panel passes its dialog: ``confirm=``)
``decide_check_failure(check, ...)``   override this failed check, every one
                                       from here, or stop (a panel passes its
                                       three-button dialog:
                                       ``decide_check_failure=``)
=====================================  ======================================

A panel composes an exporter rather than subclassing it: it builds the host's
``SceneExporter`` with its own ``logger`` and its two dialogs
(:meth:`SceneExporterBase.__init__`) and calls the panel-facing API --
:meth:`~SceneExporterBase.definition_tables`,
:meth:`~SceneExporterBase.run_config_from_values`,
:meth:`~SceneExporterBase.resolve_export_dir`,
:meth:`~SceneExporterBase.note_retired_panel_state`,
:meth:`~SceneExporterBase.note_retired_preset_rows`,
:meth:`~SceneExporterBase.migrate_legacy_regex` and
:attr:`~SceneExporterBase.export_cancelled` (tentacle's shared Scene Exporter
panel is the one caller).
"""

import html
import json
import logging
import os
import re
from collections.abc import Hashable
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import pythontk as ptk
from pythontk.core_utils.logging_mixin import LoggerExt, LoggingMixin, RunLog


class SceneExporterBase(LoggingMixin):
    """The DCC-free half of a Scene Exporter: progress, consent, run config.

    Subclass per host to configure it (:attr:`TASK_MANAGER_CLASS`,
    :attr:`STORE`; see the module docstring) and add the host's export, never
    to override it.  The ``export_dir`` / ``export_path`` attributes
    the run-log helpers read are stamped by the host's ``perform_export``.
    """

    #: The host's task/check pipeline class (a ``ptk.SceneTasksBase`` subclass),
    #: constructed as ``TASK_MANAGER_CLASS(logger)``; set by the DCC subclass.
    TASK_MANAGER_CLASS: Any = None

    #: The host's scene store (a ``ptk.SceneStoreBase``: its ``DataNodes``),
    #: what the shell reads the open scene's saved path from; set by the DCC
    #: subclass. ``None``: no scene.
    STORE: Any = None

    #: The FBX preset a run loads when none is chosen, by name. Each host
    #: ships or writes a preset of this name, listed and edited with the
    #: rest: the exporter's defaults are that file, never values held in code.
    DEFAULT_FBX_PRESET = "game_asset"

    #: Said after the list of edits a run kept when it stopped before its
    #: write -- the host words its own undo story.
    KEPT_EDITS_ADVICE = "Revert to the saved file if that is not what you want."

    #: The naming tokens a scene spells, ``{token: what it reads}`` (the
    #: Output Filename's help); set by the DCC subclass. None: no scene.
    NAME_TOKENS: Dict[str, str] = {}
    #: Each token of :attr:`NAME_TOKENS` but the counter, valued from the open
    #: scene: the host adds it (:meth:`resolve_export_path` reads it). Declared,
    #: never bound: a default here would be an override of each host's.
    name_context: Callable[[], Dict[str, str]]

    def __init__(
        self,
        log_level: Optional[str] = "WARNING",
        log_handler: Optional[object] = None,
        *,
        logger: Optional[logging.Logger] = None,
        confirm: Optional[Callable[[str], bool]] = None,
        decide_check_failure: Optional[
            Callable[[str, List[str], List[str]], str]
        ] = None,
    ):
        """Build the exporter and its task manager.

        Parameters:
            log_level: The logger's level; ``None`` leaves it as it is (a panel
                passing its own *logger* keeps the panel's level).
            log_handler: A handler to add to the logger.
            logger: Log through this logger instead of the class-shared one
                (``LoggingMixin.use_logger``) -- a panel's, so the run lands in
                its log. Adopted before the task manager is built, which takes
                the same logger, so every task's line lands there too.
            confirm: Replaces :meth:`confirm` for this instance (a panel's
                Yes/No dialog).
            decide_check_failure: Replaces :meth:`decide_check_failure` for this
                instance (a panel's three-button dialog).
        """
        if logger is not None:
            self.use_logger(logger)
        # The seams a panel answers with its dialogs: an instance attribute
        # shadows the method, and every caller reads ``self.<seam>``.
        if confirm is not None:
            self.confirm = confirm
        if decide_check_failure is not None:
            self.decide_check_failure = decide_check_failure
        self._setup_logging(log_level, log_handler)

        self.task_manager = self.TASK_MANAGER_CLASS(self.logger)
        #: Checks a run failed but the user chose to override at the failure
        #: point (see decide_check_failure). Re-stamped by every
        #: ``perform_export``, so the success banner reports the deliverable
        #: as shipped-with-failures rather than claiming a clean pass.
        self._overridden_checks: List[str] = []
        #: The ``(current, total, message)`` stream of the run in flight and
        #: its bookkeeping -- see :meth:`_progress_begin`; cleared when
        #: ``perform_export`` returns.
        self._progress_callback: Optional[Callable] = None
        self._progress_current = 0
        self._progress_total = 0
        self._progress_base = 0
        self._progress_open = False
        self._progress_cancellable = False
        self._progress_cancel_ignored = False
        #: Whether the last run stopped on a cancel (vs. any other abort) --
        #: what the panel's footer reports after the run.
        self._export_cancelled = False
        self.logger.debug("Task manager initialized in SceneExporter.")

    @classmethod
    def default_preset_first(cls, presets: Dict[str, Any]) -> Dict[str, Any]:
        """*presets* with :attr:`DEFAULT_FBX_PRESET` leading, the rest in the
        order given: the entry a panel lists first, and so shows where nothing
        is saved. A copy; a list without the default comes back as it is."""
        name = cls.DEFAULT_FBX_PRESET
        return {name: presets[name], **presets} if name in presets else dict(presets)

    @property
    def export_cancelled(self) -> bool:
        """Whether the last :meth:`perform_export` stopped on a cancel (Esc held
        over a panel, a caller's ``False``) rather than any other abort -- what
        a panel's footer says after the run."""
        return bool(getattr(self, "_export_cancelled", False))

    def _setup_logging(
        self, log_level: Optional[str], log_handler: Optional[object]
    ) -> None:
        """Apply a log level and/or handler; ``None`` leaves the level as it is.

        ``perform_export`` calls this with its own ``log_level`` argument, so
        a level there would silently override the one the constructor set --
        ``SceneExporter(log_level="DEBUG").perform_export(...)`` used to run
        at WARNING and drop every per-task line the caller had asked for.
        """
        if log_level is not None:
            self.logger.setLevel(log_level)
        if log_handler:
            self.logger.addHandler(log_handler)

    def _setup_file_logging(self) -> None:
        """Open this scene's run log for the run in flight.

        Appends to :meth:`log_file_path` -- the SCENE's log, whatever the
        Output Filename resolves to -- after trimming it to its newest runs and
        sweeping the folder's stale logs (:class:`~pythontk.RunLog`), and first
        clears the per-export logs earlier versions left beside the
        deliverables in this export folder (:meth:`_remove_legacy_logs`).
        The host's ``perform_export`` calls it once the export path is known,
        and :meth:`_close_file_logging` on every exit. A log that cannot open
        (an unwritable cache, a full disk, a header that cannot encode) is
        warned about, never the reason an export stops: the panel shows the
        run either way.
        """
        self._remove_legacy_logs()
        path = self.log_file_path()
        RunLog.sweep(os.path.dirname(path), keep=[path])
        RunLog.trim(path)
        scene = self._saved_scene_path() or "(unsaved)"
        # The files the run's format ships (the run is adopted before the log
        # opens): a GLB-only export's path names its temp FBX, not the GLB.
        output_format = getattr(
            getattr(self.task_manager, "run", None), "output_format", None
        )
        stem = os.path.splitext(self.export_path)[0]
        shipped = self.OUTPUT_EXTENSIONS.get(output_format) or ()
        output = ", ".join(stem + ext for ext in shipped) or self.export_path
        try:
            self.setup_file_logging(
                path, header=f"Scene Exporter | scene: {scene} | output: {output}"
            )
        except (OSError, ValueError) as error:  # UnicodeError is a ValueError
            self.logger.warning(f"The run log could not be opened ({error}): {path}")

    def _saved_scene_path(self) -> str:
        """The open scene's saved path, ``""`` while it is unsaved: the host's
        scene store's (``STORE.scene_path``); ``""`` with no store."""
        if self.STORE is None:
            return ""
        return self.STORE.scene_path() or ""

    def confirm(self, question: str) -> bool:
        """Yes/no consent for an export-time side effect (a tool download).

        The seam the panel overrides with a dialog. Headless it asks on the
        console when there is one -- an interactive headless session gets a
        ``[y/N]`` -- and answers no otherwise: nobody is there to consent, and
        the caller's own message names the manual install.

        Parameters:
            question: Plain-text question; newlines allowed.
        """
        return bool(ptk.AppInstaller.consent(True, question))

    #: The check-failure dialog's buttons, in order: label -> the answer
    #: :attr:`pythontk.TaskFactory.failed_check_handler` takes.
    CHECK_FAILURE_CHOICES: Dict[str, str] = {
        "Override All": ptk.TaskFactory.CHECK_OVERRIDE_ALL,
        "Override": ptk.TaskFactory.CHECK_OVERRIDE,
        "Cancel": ptk.TaskFactory.CHECK_ABORT,
    }
    #: How much of a failure the dialog shows before deferring to the log.
    CHECK_FAILURE_MAX_MESSAGES = 6
    CHECK_FAILURE_MAX_REMAINING = 12

    def decide_check_failure(
        self, check: str, messages: List[str], remaining: List[str]
    ) -> str:
        """Seam: what to do about *check*, which just failed mid-run.

        Asked at the failure point, while the tasks that ran are still staged:
        overriding costs nothing here, where re-running with the panel's
        Override Checks armed repeats every task over a scene the first run
        already mutated. Answers one of ``ptk.TaskFactory.CHECK_*``: carry on
        past this check (a later failure asks again), past every check from
        here on, or stop before anything is written.

        The panel overrides this with a three-button dialog over
        :meth:`check_failure_html`. Headless it routes through
        :meth:`confirm` -- a console ``[y/N]`` for this one check, and no when
        nobody is there to ask, so a batch run still stops on a failed check.

        Parameters:
            check: The failed check's name.
            messages: What the check reported: text carrying log links
                (``TaskFactory``), read here as plain text.
            remaining: The checks still to run, in order.
        """
        shown = messages[: self.CHECK_FAILURE_MAX_MESSAGES]
        lines = [f"Check failed: {self.check_label(check)}."]
        lines += [f"  {LoggerExt.linked_text(str(m))}" for m in shown]
        if len(messages) > len(shown):
            lines.append(f"  ... {len(messages) - len(shown)} more in the log.")
        if remaining:
            lines.append(f"{len(remaining)} check(s) still to run.")
        lines.append("\nOverride this check and continue the export?")
        if self.confirm("\n".join(lines)):
            return ptk.TaskFactory.CHECK_OVERRIDE
        return ptk.TaskFactory.CHECK_ABORT

    def check_label(self, check: str) -> str:
        """*check*'s name as the panel spells it -- its row's label.

        A check with no row (a headless caller's own) reads as its name made
        legible: ``check_path_length`` -> "Path Length".
        """
        definition = self.definition_tables()[1].get(check) or {}
        label = definition.get("setText") or definition.get("set_row_label")
        if label:
            return str(label)
        name = check[len("check_") :] if check.startswith("check_") else check
        return name.replace("_", " ").strip().title()

    def check_failure_html(
        self, check: str, messages: List[str], remaining: List[str]
    ) -> str:
        """The check-failure dialog's body: the failure, then what is left.

        Rich text for the panel's message box: the failed check and what it
        reported (capped at :attr:`CHECK_FAILURE_MAX_MESSAGES`, the rest
        deferred to the log), the checks still to run (capped at
        :attr:`CHECK_FAILURE_MAX_REMAINING`), any this run already overrode,
        and what each button does. Every piece of text is escaped; a message
        is text carrying log links (``TaskFactory``), read as the log reads
        it but each link shown as its label -- the box hands a clicked link
        to the OS, which cannot follow ``action://``. Built without newlines:
        the box's rich-text pipeline turns each one into a break.
        """
        error = self.LOG_COLORS["ERROR"]
        # Secondary, but read before choosing a button: the log's own gray
        # (DEBUG) is too faint on the box at this size.
        muted = "#B4B4B4"

        def flat(text) -> str:
            # Whitespace collapsed: a newline inside a label or message is a
            # stray break in the box (the pipeline renders each one).
            return " ".join(str(text).split())

        def esc(text) -> str:
            return html.escape(flat(text))

        def linked(message) -> str:
            return LoggerExt.linked_html(flat(message), follow=False)

        def block(lines, *, small=True, color="", gap=0) -> str:
            # One block per section, each line inside its own font: a break
            # left OUTSIDE a smaller font is laid out at the box's larger base
            # size, which opened a gap above every section's last line.
            tint = f" color='{color}'" if color else ""
            size = " size='3'" if small else ""
            margin = f" style='margin-top:{gap}px'" if gap else ""
            body = "<br>".join(lines)
            return f"<div{margin}><font{size}{tint}>{body}</font></div>"

        parts = [
            block(
                [
                    f"<b><font color='{error}'>Check failed:</font></b> "
                    f"<hl>{esc(self.check_label(check))}</hl>"
                ],
                small=False,
            )
        ]
        reported = [m for m in messages if str(m).strip()]
        shown = reported[: self.CHECK_FAILURE_MAX_MESSAGES]
        if shown:
            lines = [f"&nbsp;&nbsp;{linked(m)}" for m in shown]
            if len(reported) > len(shown):
                more = len(reported) - len(shown)
                lines.append(
                    f"<font color='{muted}'>&nbsp;&nbsp;&hellip; {more} more in "
                    "the log</font>"
                )
            parts.append(block(lines, color=error))

        if remaining:
            listed = remaining[: self.CHECK_FAILURE_MAX_REMAINING]
            lines = [f"&nbsp;&nbsp;&bull; {esc(self.check_label(c))}" for c in listed]
            if len(remaining) > len(listed):
                more = len(remaining) - len(listed)
                lines.append(f"&nbsp;&nbsp;&hellip; and {more} more")
            parts.append(
                block([f"<b>Still to run ({len(remaining)}):</b>"], small=False, gap=10)
            )
            parts.append(block(lines))
        else:
            parts.append(
                block(["No checks left to run after this one."], color=muted, gap=10)
            )
        overridden = list(self._overridden_checks)
        if overridden:
            parts.append(
                block(
                    [
                        "Already overridden this run: "
                        + ", ".join(esc(self.check_label(c)) for c in overridden)
                    ],
                    color=muted,
                    gap=6,
                )
            )
        parts.append(
            block(
                [
                    "<b>Override All</b> &mdash; export, and let every check from "
                    "here on through (failures are still logged).",
                    "<b>Override</b> &mdash; continue past this check; the next one "
                    "that fails asks again.",
                    "<b>Cancel</b> &mdash; stop before anything is written.",
                ],
                color=muted,
                gap=12,
            )
        )
        return "".join(parts)

    def _warn_stopped_before_write(self, verdict: str) -> None:
        """Warn that the run stopped before its write, naming what it left behind.

        Every staged edit unwinds in :meth:`perform_export`'s ``finally``, on this
        exit as on any other. What stays is what a finished export keeps too --
        the repairs, and a write-back mode's in-place edits -- which the tasks
        record as they make them (``TaskFactory.kept_edits``). Named only when a
        task left one: a fixed list here said key snapping and tying remained
        after runs that had restored every key.
        """
        kept = self.task_manager.kept_edits
        if not kept:
            self.logger.warning(verdict)
            return
        self.logger.warning(
            f"{verdict} Kept in the scene, as a finished export keeps them: "
            f"{', '.join(kept)}. {self.KEPT_EDITS_ADVICE}"
        )

    def _run_task_pipeline(self, tasks: Dict[str, Any]) -> bool:
        """Run *tasks* through the task manager; True when the write may follow.

        Each failed check is put to :meth:`decide_check_failure` the moment it
        fails (``TaskFactory.failed_check_handler``), so an override carries
        the SAME run on -- every task and check below the failure still runs,
        and a later failure asks again unless the answer was Override All.
        What was overridden is recorded for the success banner
        (``_overridden_checks``). A failure that stands stops the run: the
        verdict is logged with the edits the tasks kept, and the staged ones
        unwind in ``perform_export``'s ``finally``. A raising task does the
        same and re-raises.
        """
        tm = self.task_manager

        def decide(check: str, messages: List[str], remaining: List[str]) -> str:
            answer = self.decide_check_failure(check, messages, remaining)
            if answer in (
                ptk.TaskFactory.CHECK_OVERRIDE,
                ptk.TaskFactory.CHECK_OVERRIDE_ALL,
            ):
                self._overridden_checks.append(check)
            return answer

        tm.failed_check_handler = decide
        try:
            proceed = tm.run_tasks(tasks)
        except Exception as e:
            # A raising task stops the run before its write, as a failed check
            # does: the staged edits unwind in perform_export's finally, and
            # what the tasks kept is named before the error goes on.
            self._warn_stopped_before_write(f"Export stopped by an error: {e}.")
            raise
        finally:
            tm.failed_check_handler = None
        # The runner's list is the record: an Override All lets later failures
        # through without asking, so only it names every one.
        self._overridden_checks = list(
            getattr(tm, "_last_overridden_checks", None) or self._overridden_checks
        )
        if not proceed:
            self._warn_stopped_before_write("Export blocked by failed checks.")
            return False
        if self._overridden_checks:
            self.logger.warning(
                "Checks overridden — writing the file despite "
                f"{len(self._overridden_checks)} failed check(s): "
                f"{', '.join(self._overridden_checks)}."
            )
        return True

    # ------------------------------------------------------------------
    # Progress -- one (current, total, message) stream for the whole run
    # ------------------------------------------------------------------

    def _progress_begin(
        self, callback: Optional[Callable], tasks: Dict[str, Any], phases: int
    ) -> None:
        """Arm the run's progress stream (see ``perform_export``).

        ``current`` counts finished steps: every pipeline entry that will
        dispatch is one (the task manager reports them through its
        ``progress_callback``), and each of the *phases* after the pipeline
        -- the write, a GLB conversion, the sidecar, ... -- is one more.
        """
        self._progress_callback = callback
        self._progress_total = self.task_manager._dispatchable_count(tasks) + phases
        self._progress_current = 0
        self._progress_base = 0
        self._progress_open = False
        self._progress_cancellable = True
        self._progress_cancel_ignored = False
        self._export_cancelled = False
        self.task_manager.progress_callback = self._on_pipeline_progress

    def _progress_end(self) -> None:
        """Disarm the stream; a later run of the task manager reports nothing."""
        self.task_manager.progress_callback = None
        self._progress_callback = None

    def _emit_progress(self, message: Optional[str]) -> bool:
        """Report the current position; False when the caller asked to stop.

        A ``False`` from the callback is honored only while nothing has been
        written. Once the write starts the deliverable is finished regardless
        -- a GLB abandoned between its conversion and its texture pass is a
        file that looks complete and is not -- and the request is reported
        once instead. A callback that raises is a feedback bug: logged, never
        allowed to fail the export.
        """
        callback = self._progress_callback
        if callback is None:
            return True
        try:
            keep_going = callback(self._progress_current, self._progress_total, message)
        except ptk.OperationCancelled:
            raise
        except Exception as e:  # noqa: BLE001 -- feedback never fails an export
            self.logger.debug(f"Progress callback failed: {e}")
            return True
        if keep_going is not False:
            return True
        if self._progress_cancellable:
            return False
        if not self._progress_cancel_ignored:
            self._progress_cancel_ignored = True
            self.logger.warning(
                "Cancel requested after the write began — finishing the "
                "deliverable rather than leaving it half-written."
            )
        return True

    def _on_pipeline_progress(self, current, total, message) -> bool:
        """The task manager's hook: its entry index rides on the run's base.

        ``(None, None, text)`` is a text-only tick and leaves the count alone.
        """
        if current is not None:
            self._progress_current = self._progress_base + int(current)
            self._progress_open = False
        return self._emit_progress(message)

    def _progress_step(self, message: str) -> None:
        """Start a post-pipeline phase; the one before it is thereby done."""
        if self._progress_open:
            self._progress_current += 1
        self._progress_open = True
        if not self._emit_progress(message):
            raise ptk.OperationCancelled(f"canceled before {message}")

    def _progress_note(self, message: str) -> None:
        """Narrate inside a phase without moving the count."""
        if not self._emit_progress(message):
            raise ptk.OperationCancelled(f"canceled before {message}")

    def _progress_finish(self, message: str) -> None:
        """The last tick, snapped to the total (skipped checks leave a gap)."""
        self._progress_current = self._progress_total
        self._progress_open = False
        self._emit_progress(message)

    # ------------------------------------------------------------------
    # The export button's contract (the panel's b000, written once)
    # ------------------------------------------------------------------

    #: The Output Format row (:attr:`SETTINGS_DEFINITIONS`): label ->
    #: ``output_format`` token. APPEND-ONLY -- the combo (and every saved
    #: preset) persists by index.
    OUTPUT_FORMATS = ptk.ExportProfile.OUTPUT_FORMATS

    #: The Settings rows the export reads that are no task or check definition,
    #: declared as rows: the panel reads them with its task and check rows, and
    #: :meth:`run_config_from_values` takes each from the values by its
    #: objectName. That objectName is a saved name every export preset stores,
    #: so it is never renamed, here or in a host binding: the panel builds its
    #: widget under the same spelling (tentacle's ``SceneExporterSlots``, held
    #: to this row by its test). ``output_format``: the Output Format combo,
    #: whose value ``perform_export`` reads as ``tasks["output_format"]``.
    SETTINGS_DEFINITIONS: Dict[str, Dict[str, Any]] = {
        "output_format": {"widget_type": "ComboBox", "object_name": "cmb004"},
    }

    def definition_tables(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """``(tasks, checks)`` -- the panel's two definition tables, built once.

        The two properties assemble every row's tooltip on each access, and a
        button press consults them more than once.
        """
        tables = getattr(self, "_definition_tables_cache", None)
        if tables is None:
            tm = self.task_manager
            tables = (tm.task_definitions, tm.check_definitions)
            self._definition_tables_cache = tables
        return tables

    def run_config_from_values(
        self,
        values: Dict[str, Any],
        override_checks: bool = False,
        ignore_groups_case_sensitive: bool = False,
    ) -> Dict[str, Any]:
        """Widget values -> the inputs :meth:`perform_export` takes.

        The export button's contract, through
        :meth:`pythontk.ExportProfile.run_config` (the one copy both DCC panels
        turn their rows' values into a run with); this adds the Settings row
        that is no task definition (:attr:`SETTINGS_DEFINITIONS`):
        ``output_format`` into the tasks.

        Parameters:
            values: ``{objectName: value}`` -- every task, check and
                :attr:`SETTINGS_DEFINITIONS` row the panel read.
            override_checks: Override Checks is armed: the checks are dropped.
            ignore_groups_case_sensitive: The Exclude ▸ Groups row's case toggle.

        Returns:
            ``{"tasks", "export_mode", "export_visible"}``.
        """
        tasks_def, checks_def = self.definition_tables()
        config = ptk.ExportProfile.run_config(
            values,
            tasks_def,
            checks_def,
            override_checks=override_checks,
            ignore_groups_case_sensitive=ignore_groups_case_sensitive,
        )
        row = self.SETTINGS_DEFINITIONS["output_format"]
        output_format = values.get(ptk.ExportProfile.widget_key("output_format", row))
        if output_format:
            config["tasks"]["output_format"] = output_format
        return config

    #: How a row's spec reads at rest, ``spec -> (found, value)``: a host's
    #: configuration, as a ``"module:qualified.name"`` target imported on use
    #: (uitk's ``"uitk.managers.widget_spec:WidgetSpec.default"``) or the
    #: callable itself. ``None``: :meth:`panel_defaults` is unavailable.
    #: pythontk knows no widget, so it never reads a spec itself.
    ROW_DEFAULT: Any = None

    def panel_defaults(self) -> Dict[str, Any]:
        """``{objectName: value}`` a fresh panel of this exporter holds: every row
        of :meth:`definition_tables` at rest (:attr:`ROW_DEFAULT`).

        Raises:
            NotImplementedError: The host configured no :attr:`ROW_DEFAULT`.
        """
        reader = self.ROW_DEFAULT
        if reader is None:
            raise NotImplementedError(
                f"{type(self).__name__} reads no panel defaults: a host's exporter sets ROW_DEFAULT"
            )
        if isinstance(reader, str):
            reader = ptk.Operation.resolve_target(reader)
        values: Dict[str, Any] = {}
        for table in self.definition_tables():
            for name, spec in table.items():
                found, value = reader(spec)
                if found:
                    values[ptk.ExportProfile.widget_key(name, spec)] = value
        return values

    def export_with_values(
        self,
        export_dir: str,
        objects: Any,
        values: Dict[str, Any],
        output_name: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
        output_format: str = "fbx",
    ) -> Optional[str]:
        """Export *objects* with a panel's *values*, a few rows changed: the run
        a hand-off makes (a host's bridge into another app exports what the Scene
        Exporter writes, with its checks, records and finishing pass). A fresh
        panel's values are uitk's to read off the definitions
        (``ValueManager.spec_values``): pythontk knows no widget.

        Parameters:
            export_dir: The folder to write into.
            objects: The scope, resolved (the given objects are exported, as a
                panel's export-selected run does).
            values: ``{objectName: value}``, as :meth:`run_config_from_values` takes.
            output_name: The file's name (no extension); ``None``: the exporter's.
            overrides: ``{row name: value}`` over *values*, by the row's task or
                check name (``False`` switches a task off).
            output_format: The deliverable's format (``tasks["output_format"]``).

        Returns:
            The written file's path, or ``None`` when the run stopped (said in
            its log: a failed check, nothing to export, a cancel).

        Raises:
            KeyError: An override names no row.
        """
        tasks_def, checks_def = self.definition_tables()
        values = dict(values)
        for name, value in (overrides or {}).items():
            spec = tasks_def.get(name) or checks_def.get(name)
            if spec is None:
                raise KeyError(f"{name!r} is no Scene Exporter row")
            values[ptk.ExportProfile.widget_key(name, spec)] = value
        config = self.run_config_from_values(values)
        config["tasks"]["output_format"] = output_format
        exported = self.perform_export(
            export_dir=export_dir,
            objects=objects,
            output_name=output_name,
            export_visible=False,
            create_log_file=True,
            tasks=config["tasks"],
        )
        return getattr(self, "export_path", None) if exported else None

    def note_retired_preset_rows(
        self, name: str, stored: Optional[Dict[str, Any]]
    ) -> None:
        """Log what preset *name* asked of a row that has since retired.

        Both panels call this when a preset is picked: the load skips a key no
        widget takes, so a preset saved before a row retired would otherwise
        stop doing what it asked without a word
        (:meth:`pythontk.ExportProfile.retired_row_notes`).

        Parameters:
            name: The preset's name, as its combo shows it.
            stored: Its ``{objectName: value}`` (``PresetManager.read``);
                ``None`` when it cannot be read.
        """
        if not name or not stored:
            return
        tasks_def, checks_def = self.definition_tables()
        for level, message in ptk.ExportProfile.retired_row_notes(
            stored, tasks_def, checks_def
        ):
            getattr(self.logger, level)(f"Preset '{name}': {message}")

    @staticmethod
    def _saved_widget_values(store: Any, names: Iterable[str]) -> Dict[str, Any]:
        """``{objectName: value}`` a panel's settings store holds for *names*.

        The switchboard saves each widget under ``<objectName>/<signal>``
        (uitk's ``StateManager``), so a row is found by its key's first
        segment, whatever signal saved it.

        Parameters:
            store: The panel's settings store (``keys()`` / ``value(key)``).
            names: The objectNames to read.
        """
        wanted = set(names)
        found: Dict[str, Any] = {}
        for key in store.keys():
            name = str(key).split("/", 1)[0]
            if name in wanted and name not in found:
                found[name] = store.value(key)
        return found

    def note_retired_panel_state(self, store: Any) -> None:
        """Say once what the panel's saved state asked of a row since retired.

        The state a panel saves outlives a row it no longer builds: a restore
        skips a key no widget takes, so a user whose saved state ran a check
        through its own row -- beside its fix row off -- would lose the check
        with nothing said (:meth:`note_retired_preset_rows` says the same for
        a preset). Both panels call this when they open, with their window's
        settings store; the notes are
        :meth:`pythontk.ExportProfile.retired_row_notes`, read off the
        retired rows' saved values and the live fix rows' (saved, or their
        definition's default). The retired rows' keys are then removed
        through the same store, so the notes are said once.

        A row whose widget changed type (:attr:`pythontk.ExportProfile.
        RETYPED_ROWS`) saved its value under its old widget's signal, where
        the new widget never looks: the value moves first, as the new widget
        reads it, before the restore that follows (:meth:`_move_retyped_rows`).

        Parameters:
            store: The panel's settings store -- ``keys()``, ``value(key)``,
                ``setValue(key, value)``, ``remove(key)`` and optionally
                ``sync()``, as uitk's ``SettingsManager`` (the window's
                ``ui.settings``) has.
        """
        try:
            self._move_retyped_rows(store)
        except Exception as e:  # noqa: BLE001 -- a migration never blocks the panel
            self.logger.debug(f"Retyped-row state not moved: {e}")
        try:
            profile = ptk.ExportProfile
            tasks_def, checks_def = self.definition_tables()
            retired = profile.retired_row_keys(tasks_def, checks_def)
            fixes = {
                profile.widget_key(task, tasks_def[task]): tasks_def[task]
                for task in profile.VERIFYING_CHECKS
                if task in tasks_def
            }
            saved = self._saved_widget_values(store, (*retired, *fixes))
            orphaned = [key for key in retired if key in saved]
            if not orphaned:
                return
            # A fix row with no saved value opens at its definition's default.
            stored = {
                key: spec["setChecked"]
                for key, spec in fixes.items()
                if "setChecked" in spec
            }
            stored.update(saved)
            for level, message in profile.retired_row_notes(
                stored, tasks_def, checks_def
            ):
                getattr(self.logger, level)(f"The panel's saved state: {message}")
            for key in orphaned:
                store.remove(key)
            sync = getattr(store, "sync", None)
            if callable(sync):
                sync()
        except Exception as e:  # noqa: BLE001 -- a notice never blocks the panel
            self.logger.debug(f"Retired-row state not read: {e}")

    @staticmethod
    def _move_retyped_rows(store: Any) -> None:
        """Move each retyped row's saved value to the key its widget restores
        from, mapped as :attr:`pythontk.ExportProfile.RETYPED_ROWS` says,
        and remove the old key -- once. A value the new widget already saved
        stands; one the table cannot map just goes, the row at its default."""
        keys = {str(key) for key in store.keys()}
        moved = False
        for row, (old, new, values) in ptk.ExportProfile.RETYPED_ROWS.items():
            old_key, new_key = f"{row}/{old}", f"{row}/{new}"
            if old_key not in keys:
                continue
            value = store.value(old_key)
            mapped = isinstance(value, Hashable) and value in values
            if mapped and new_key not in keys:
                store.setValue(new_key, values[value])
            store.remove(old_key)
            moved = True
        sync = getattr(store, "sync", None)
        if moved and callable(sync):
            sync()

    #: The objectName the retired RegEx field saved its value under.
    _RETIRED_REGEX_ROW = "txt002"

    def migrate_legacy_regex(
        self, store: Any, name_row: str, save: Callable[[str], Any]
    ) -> Optional[str]:
        """Fold the retired RegEx field's saved value into the Output Filename, once.

        The field is retired: the regex is an inline modifier on the name token
        now (``{scene:PATTERN->REPLACEMENT}``). Its saved value outlives its
        widget, so the user's naming rule would quietly stop applying. Both
        panels call this when they open -- BEFORE the switchboard restores their
        widgets: the Output Filename's saved pattern and the RegEx field's saved
        value (:meth:`_saved_widget_values`) fold through
        :meth:`pythontk.ExportProfile.fold_legacy_naming`, and
        *save* stores the result as the Output Filename's value, so the restore
        that follows shows it. (Set on the widget instead, the fold was
        overwritten by that restore.) The retired key goes only once the fold
        is stored -- so this runs once and never loses the rule; a blank one
        just goes.

        Parameters:
            store: The panel's settings store -- ``keys()``, ``value(key)``,
                ``remove(key)`` and optionally ``sync()``.
            name_row: The Output Filename's objectName.
            save: Stores a pattern as the Output Filename's value -- the
                panel's ``ui.state.save(widget, value)``, which keys it the way
                the restore reads it.

        Returns:
            The folded pattern; ``None`` when nothing was folded.
        """
        retired = self._RETIRED_REGEX_ROW
        try:
            saved = self._saved_widget_values(store, (name_row, retired))
            if retired not in saved:
                return None
            regex = str(saved[retired] or "")
            folded = None
            if regex.strip():
                folded = ptk.ExportProfile.fold_legacy_naming(
                    str(saved.get(name_row) or ""), name_regex=regex
                )
                save(folded)
                stored = self._saved_widget_values(store, (name_row,)).get(name_row)
                if stored != folded:
                    self.logger.debug(
                        "The retired RegEx field's fold was not stored; it is "
                        "kept for the next open."
                    )
                    return None
            store.remove(retired)
            sync = getattr(store, "sync", None)
            if callable(sync):
                sync()
            if folded:
                self.logger.info(
                    "The Output Filename's RegEx field is retired: its pattern "
                    f"is now part of the name itself &mdash; {folded!r}."
                )
            return folded
        except Exception as e:  # noqa: BLE001 -- a migration never blocks the panel
            self.logger.debug(f"Retired RegEx field not migrated: {e}")
            return None

    # ------------------------------------------------------------------
    # Output naming and the export folder
    # ------------------------------------------------------------------

    #: Stamped by ``perform_export``: the Output Filename pattern, any retired
    #: naming input already folded in. A class-level default so a name can be
    #: resolved before the first run -- the panel's live tooltip preview
    #: resolves one on every hover.
    output_name: Optional[str] = None

    #: The Output Filename's wildcard (``*``), version counter (``{n}``) and the
    #: files each output format ships: the contract ``ptk.ExportProfile`` owns
    #: for both DCC panels, re-exposed so the panel reads them off ``self``.
    NAME_WILDCARD = ptk.ExportProfile.NAME_WILDCARD
    VERSION_TOKEN = ptk.ExportProfile.VERSION_TOKEN
    OUTPUT_EXTENSIONS = ptk.ExportProfile.OUTPUT_EXTENSIONS

    def resolve_export_dir(self, export_dir: Optional[str]) -> str:
        """The folder an export writes to: *export_dir* expanded, else the saved
        scene's own folder; ``""`` when there is neither (an unsaved scene with
        no directory set, which :meth:`perform_export` refuses)."""
        if export_dir:
            return os.path.abspath(os.path.expandvars(export_dir))
        scene_path = self._saved_scene_path()
        return os.path.dirname(scene_path) if scene_path else ""

    def resolve_export_path(
        self,
        pattern: Optional[str] = None,
        export_dir: Optional[str] = None,
        output_format: str = "fbx",
        *,
        report: bool = True,
    ) -> Dict[str, Any]:
        """Resolve the Output Filename field into the file(s) an export writes.

        ONE call behind the write (``perform_export``,
        :meth:`generate_export_path`) and the panel's "writes" preview, so the
        two cannot disagree: this scene's tokens (the host's
        ``name_context()``, listed in its ``NAME_TOKENS``) through
        ``ptk.ExportProfile.resolve_output_path`` (wildcard, ``{n}`` counter,
        the files the format ships).

        Parameters:
            pattern: The Output Filename text.
            export_dir: The folder written to; the counter scans it.
            output_format: An :attr:`OUTPUT_EXTENSIONS` key.
            report: Log what the pattern hit. The tooltip passes False: it
                resolves on every hover and shows the diagnostics itself.

        Returns:
            ``ExportProfile.resolve_output_path``'s dict (``path``, ``paths``,
            ``n``, ``expanded``, ...) plus ``"context"``, the token values it
            resolved against.
        """
        context = self.name_context()
        resolved = ptk.ExportProfile.resolve_output_path(
            pattern,
            context,
            export_dir or "",
            output_format=output_format,
        )
        if report:
            for level, message in ptk.ExportProfile.naming_report(
                resolved, self.NAME_TOKENS
            ):
                getattr(self.logger, level)(message)
        return dict(resolved, context=context)

    def generate_export_path(
        self,
        *,
        extension: str = ".fbx",
        output_format: Optional[str] = None,
    ) -> str:
        """The full export path, from the fields ``perform_export`` stamps.

        A view of :meth:`resolve_export_path`, which the panel's preview calls
        too.

        Parameters:
            extension: ``.usdz`` (or ``.usd``) selects the USD format when
                *output_format* is not given; anything else FBX.
            output_format: An :attr:`OUTPUT_EXTENSIONS` key.
        """
        if output_format is None:
            output_format = "usd" if extension.lower() in (".usdz", ".usd") else "fbx"
        return self.resolve_export_path(
            self.output_name,
            self.export_dir,
            output_format=output_format,
        )["path"]

    # ------------------------------------------------------------------
    # The run's log
    # ------------------------------------------------------------------

    #: Where every scene's run log lives, under the per-user cache
    #: (``UserConfig.cache_dir``): one ``RunLog`` file per scene, shared by
    #: both DCCs -- never beside the deliverable, where one per export piled
    #: up in every delivery folder (2026-10-13).
    LOG_FOLDER: Tuple[str, ...] = ("logs", "scene_exporter")

    #: The first line of a log an earlier version wrote beside a deliverable:
    #: a record in ``RunLog.FORMAT``, or a box (a quiet level logs only the
    #: closing banner). :meth:`_remove_legacy_logs` deletes nothing else.
    _LEGACY_LOG_START = re.compile(
        r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} - [A-Z]+ - |[\u2500-\u257f])"
    )

    def log_file_path(self) -> str:
        """This scene's run log: ``<scene>_<hash>.log`` in :attr:`LOG_FOLDER`.

        Keyed by the saved scene's path (:meth:`RunLog.file_name
        <pythontk.RunLog.file_name>`), so every export of a scene appends to
        one file whatever its Output Filename resolves to, two same-named
        scenes keep apart, and an unsaved scene logs to ``untitled.log``.
        """
        folder = ptk.UserConfig.cache_dir(*self.LOG_FOLDER)
        return os.path.join(str(folder), RunLog.file_name(self._saved_scene_path()))

    def setup_file_logging(self, log_file_path: str, header: Optional[str] = None):
        """Tee :attr:`logger` into *log_file_path* for the run in flight.

        On :attr:`logger` -- the one the exporter and its task manager both
        log through. It sat on a bare logger named after the class, which
        nothing logs to, so every run's ``.log`` was empty (2026-10-09).
        UTF-8 and plain text (:meth:`RunLog.attach <pythontk.RunLog.attach>`):
        in the locale's code page the run's closing banner -- box glyphs, a
        check mark -- raised on write, so a clean run at the ERROR level left
        the file empty (2026-10-10); without the strip its markup and links
        landed as tags. Appends, the run opening on *header*, and records
        every level down to DEBUG whatever the panel shows (``capture``): the
        panel tells the run's story, the file keeps the detail to diagnose it.
        """
        self.close_file_handlers()  # a run that never closed its own
        self.file_handler = RunLog.attach(
            self.logger, log_file_path, header=header, capture=logging.DEBUG
        )
        self.logger.debug(f"File logging setup complete. Log file: {log_file_path}")

    def _state_lod_variants(
        self, written: str, plan: List[Dict[str, Any]], author: Callable[[str, List[Dict[str, Any]]], List[str]]
    ) -> List[str]:
        """State a written USD layer's LOD groups (*plan*: ``LodChain.variant_plan``)
        as variant sets ``LOD`` through *author* (``UsdLayers.author_lod_variants``,
        over the host's own USD), and say what came of it -- the one
        report every host's exporter gives. Returns the groups stated, by prim
        path."""
        if not plan:
            return []
        stated = author(written, plan)
        if stated:
            self.logger.info(f"USD: {len(stated)} LOD group(s) stated as variant sets LOD (LOD0 selected).")
        found = {path.rsplit("/", 1)[-1] for path in stated}
        missed = [entry["group"] for entry in plan if entry["group"] not in found]
        if missed:
            self.logger.warning(
                f"USD: {len(missed)} LOD group(s) not found by name in the written layer "
                f"(a namespace the writer stripped?), so they ship as plain prims: {', '.join(missed)}."
            )
        return stated

    def _state_usd_materials(
        self,
        written: str,
        uv_sets: Iterable[str],
        read_inputs: Callable[[], Tuple[Iterable[Dict[str, Any]], Iterable[str], str]],
    ) -> Dict[str, str]:
        """Write the ``materials`` record this run ships into the USD layer it
        wrote, as ``UsdPreviewSurface`` networks over the host's own Material
        prims (``ptk.UsdMaterials``): the statement the FBX and the GLB carry,
        so the layer loses nothing a host's own conversion drops (a chained
        normal map, a packed map) and reads the same from either host. Each map
        the record names is copied into ``textures/`` beside the layer, which
        names it there: a pack the write made, else the file the scene itself
        uses (the ``sources`` of the host's statements), else found as the FBX
        delivery finds a name (``ptk.MaterialFamilies.locate``). *read_inputs*
        returns the host's ``(statements, search folders, walk root)``, called
        inside the step's guard; *uv_sets* is the UV primvar each ``texCoord``
        reads. Nothing here fails the export: the layer is written, so a
        failure, or a map that cannot be copied, is said and left, the layer
        keeping the materials its host wrote.
        Returns ``{material name: Material prim path}``."""
        snapshot = getattr(self.task_manager, "_scene_snapshot", None)
        record = snapshot.record("materials") if snapshot is not None else None
        if not record or not record.get("materials"):
            return {}
        if not os.path.isfile(str(written)):
            return {}
        try:
            return self._write_usd_materials(written, record, tuple(uv_sets), read_inputs)
        except Exception as error:  # noqa: BLE001 -- the layer is written; it keeps its host's
            self.logger.warning(f"USD: the materials record was not written into the layer: {error}")
            self.logger.debug("USD materials step failed.", exc_info=True)
            return {}

    def _write_usd_materials(self, written: str, record: Dict[str, Any], uv_sets, read_inputs) -> Dict[str, str]:
        """:meth:`_state_usd_materials`' work, inside its guard."""
        import copy
        import shutil
        from urllib.parse import quote

        entries, search_dirs, walk_root = read_inputs()
        names = [i.get("uri") for i in record.get("images") or [] if i.get("uri")]
        # The scene's own file ahead of every folder (a USD names each map it
        # reads), by the rule the delivery's memo holds (``source_file``).
        used = ptk.MaterialFamilies.source_paths(entries)

        def own(name: str) -> Optional[str]:
            path = used.get(ptk.MaterialFamilies.file_name(name).casefold())
            return path if path and os.path.isfile(path) else None

        files = {n: p for n in names for p in [ptk.MaterialFamilies.packed_file(n) or own(n)] if p}
        found, _missing, twins = ptk.MaterialFamilies.locate(
            [n for n in names if n not in files], search_dirs, walk_root
        )
        files.update(found)
        document = copy.deepcopy(record)
        folder = os.path.join(os.path.dirname(os.path.abspath(written)), "textures")
        missing, placed = [], 0
        for image in document.get("images") or []:
            uri = image.get("uri")
            source = files.get(uri)
            if not source:
                missing.append(uri)
                continue
            target = os.path.join(folder, ptk.MaterialFamilies.file_name(uri))
            try:
                os.makedirs(folder, exist_ok=True)
                if os.path.normcase(os.path.abspath(source)) != os.path.normcase(target):
                    shutil.copyfile(source, target)  # no permission bits: a read-only source stays rewritable
            except OSError as error:
                if not os.path.isfile(target):
                    self.logger.warning(f"USD: {uri} could not be copied beside the layer ({error}).")
                    missing.append(uri)
                    continue
                self.logger.warning(f"USD: {uri} could not be copied ({error}); the copy already there is kept.")
            # The record names a file as it is; a glTF uri is percent-encoded (its
            # reader decodes), so a name holding a percent sign stays that file's.
            image["uri"] = "./textures/" + quote(ptk.MaterialFamilies.file_name(uri))
            placed += 1
        written_materials = ptk.UsdMaterials.write(written, document, uv_sets=uv_sets, only_existing=True)
        self.logger.info(
            f"USD: {len(written_materials)} material(s) written from the materials "
            f"record as UsdPreviewSurface, {placed} map(s) in textures/."
        )
        skipped = [
            m.get("name") for m in document["materials"] if m.get("name") not in written_materials
        ]
        if skipped:
            self.logger.warning(
                f"USD: {len(skipped)} material(s) of the record name no material the "
                f"layer holds, so they keep the host's network: {', '.join(map(str, skipped))}."
            )
        if missing:
            self.logger.warning(
                f"USD: {len(missing)} map(s) the record names were not found, or not copied"
                + (f" ({len(twins)} under {walk_root} more than once)" if twins else "")
                + f", so the layer names them as the record does: {', '.join(map(str, missing))}."
            )
        return written_materials

    def _usd_records(
        self,
        carriers: Iterable[Tuple[str, bool, Dict[str, Any]]],
        takes: Iterable[Dict[str, Any]] = (),
    ) -> Optional[Dict[str, str]]:
        """The records a USD delivery states on its one ``data_export`` prim
        (``ptk.UsdDelivery.package``): each channel as a reader of the FBX
        applies it -- the scene's own carrier's, else the first module's, a
        module's note never (``SceneStoreBase.reader_values``) -- so one read
        returns the same records from either file. An FBX ships every carrier
        as a node of its own; a USD prim cannot spell a module's name
        (``NS:data_export``), and a delivery holds one node. The one record
        that differs is ``animation``, which adds each shot's range. A channel that is
        a number (an FBX carries it as a property, a keyed one's curve as
        animation) is left, and said once. A USD holds one timeline and no
        takes, so the ``animation`` record states each shot's range from
        *takes* (``AnimationRecord.ranged``): a stand-in until OpenUSD states
        takes (``pythontk.core_utils.upstream_patches.OPENUSD_TAKES``).

        Parameters:
            carriers: ``(name or path, whether it stands at the scene's root,
                {channel: value})`` for each carrier the write ships, in the
                store's order (the scene's own first).
            takes: ``[{"name", "start", "end"}]`` in frames: the takes an FBX
                of the scene splits (the hosts' ``FbxUtils.declared_takes``).

        Returns:
            ``{channel: JSON text}``; ``None`` when the write ships no carrier.
        """
        rows, numeric, shipped = [], 0, False
        for name, root_level, values in carriers:
            shipped = True
            for channel, value in values.items():
                if not isinstance(value, str):
                    numeric += 1
                elif value:
                    rows.append((name, root_level, channel, value))
        if not shipped:
            return None
        if numeric:
            self.logger.warning(
                f"USD: {numeric} numeric channel(s) of '{self.STORE.name(ptk.Scope.DELIVERABLE)}' "
                "are not carried (an FBX carries each as a property, a keyed one's curve as "
                "animation); its records are."
            )
        records = {key: text for key, (text, _own) in self.STORE.reader_values(rows).items()}
        shots = ptk.SceneRecords.SHOTS
        payload = shots.decode(records.get(shots.key))
        if shots.is_current(payload):
            records[shots.key] = shots.encode(ptk.AnimationRecord.ranged(payload, takes))
        omitted = self._usd_omissions(records)
        for line in omitted:
            self.logger.warning(f"USD: {line}.")
        # A reader holding the file alone is told too: the note's left_out.
        note_spec = ptk.SceneRecords.HANDOFF
        note = note_spec.decode(records.get(note_spec.key)) if omitted else None
        if isinstance(note, dict):
            note["left_out"] = [*(note.get("left_out") or ()), *omitted]
            records[note_spec.key] = note_spec.encode(note)
        return records

    @staticmethod
    def _usd_omissions(records: Dict[str, str]) -> List[str]:
        """What a USD delivery's *records* (:meth:`_usd_records`) state less
        than the FBX of the same scene, each ``"<record>: <why>"`` as the
        note's ``left_out`` states it, and said at the export. An FBX's takes
        are its shots' timing, and a USD holds one timeline, so a shot whose
        range the record does not state cannot be cut from it
        (``animation``)."""

        def held(spec) -> Dict[str, Any]:
            try:
                value = json.loads(records.get(spec.key) or "null")
            except ValueError:
                return {}
            return value if isinstance(value, dict) else {}

        said = []
        shots_spec = ptk.SceneRecords.SHOTS
        animation = held(shots_spec)
        shots = animation.get("shots") or []
        unranged = [s for s in shots if not (isinstance(s, dict) and "start" in s)]
        if unranged:
            if not shots_spec.is_current(animation):
                why = (
                    f"the record is version {animation.get('version')}, and ranges join "
                    f"version {shots_spec.version} alone"
                )
            elif ptk.AnimationRecord.rate(animation):
                why = "no take of its name is declared"
            else:
                why = "the record states no rate ('fps') to turn its takes' frames into seconds"
            said.append(
                f"{shots_spec.key}: {len(unranged)} shot(s) with no range ({why}); a USD holds "
                "one timeline and no takes, so a reader of it cannot cut them (an FBX's takes "
                "are their timing)"
            )
        return said

    def _deliver(self, staged: str, destination: str) -> str:
        """Put the finished *staged* file at *destination* (``ptk.FileUtils.deliver_file``),
        its records out of it first where the run leaves the data node out
        (``ExportRun.plain``; a USD is packaged without them).

        Returns where the file is now: *destination* when it landed; else the
        copy parked beside it, or *staged* itself when the output folder takes
        nothing, or its records cannot be taken out -- each named in the log,
        so the run's output is never lost with its stage.
        """
        if self.task_manager.run.plain and not staged.lower().endswith(".usdz"):
            try:
                dropped = ptk.MeshConvert.drop_records(staged)
            except (OSError, ValueError) as e:
                self.logger.error(f"The scene data node could not be left out of {destination}: {e}")
                self.logger.warning(f"The file was kept, the node in it, at: {staged}")
                return staged
            if dropped:
                self.logger.info(
                    f"Scene data node left out of {os.path.basename(destination)}: {', '.join(dropped)}."
                )
        placed, reason = ptk.FileUtils.deliver_file(staged, destination)
        if reason:
            self.logger.error(f"Could not write {destination}: {reason}")
            self.logger.warning(f"The finished file was kept at: {placed}")
        return placed

    def _glb_created(self, path: str) -> None:
        """Say the run's GLB landed at *path*, and keep it for the run's last
        line: :meth:`_close_file_logging` links it to the WebXR preview."""
        self._shipped_glb = path
        self.logger.success(f"GLB created: {path}")

    def _close_file_logging(self, succeeded: bool) -> None:
        """Close the run's log on how the run ended, and link it in the panel.

        The footer reaches the file at every level, so a run that failed at a
        quiet one still says so; the links go to the handlers that remain
        (the panel, the console) once the file's is gone: the log, then one
        closing line of what to do with the result -- the folder a successful
        run delivered into (``action://open``) and the GLB the run shipped
        (:meth:`_glb_created`) as an ``action://preview`` link the host's
        dispatcher opens in the WebXR preview. The host's ``perform_export``
        calls it on every exit.
        """
        glb, self._shipped_glb = getattr(self, "_shipped_glb", None), None
        handler = getattr(self, "file_handler", None)
        if handler is not None:
            if getattr(self, "_export_cancelled", False):
                outcome = "Export canceled"
            else:
                outcome = "Export succeeded" if succeeded else "Export failed"
            self.close_file_handlers(footer=outcome)
            path = handler.baseFilename
            link = self.logger.log_link(path, "open", path=path)
            self.logger.log_raw(f"Log: {link}")
        links = []
        folder = os.path.dirname(getattr(self, "export_path", None) or "")
        if succeeded and folder:
            links.append(
                self.logger.log_link("Open containing folder", "open", path=folder)
            )
        if glb:
            name = os.path.basename(glb)
            links.append(
                self.logger.log_link(f"Open {name} in WebXR", "preview", path=glb)
            )
        if links:
            self.logger.log_raw(" · ".join(links))

    def close_file_handlers(self, footer: Optional[str] = None):
        """Close and remove the handler :meth:`setup_file_logging` added; a
        caller's own handlers on the same logger are left alone. *footer*,
        when given, closes the run in the file (:meth:`RunLog.detach
        <pythontk.RunLog.detach>`)."""
        handler = getattr(self, "file_handler", None)
        if handler is None:
            return
        self.file_handler = None
        RunLog.detach(self.logger, handler, footer=footer)
        self.logger.debug("File handler closed and removed.")

    def _remove_legacy_logs(self) -> List[str]:
        """Delete the per-export logs earlier versions left in the export folder.

        Each export used to write ``<export name>.log`` (``.<name>.log`` when
        hidden off Windows) beside its deliverable, and nothing removed one.
        A log goes only when it is the exporter's own: a deliverable of its
        name sits beside it, and it is empty (the 2026-10-09 wrong-logger
        runs) or opens on the exporter's record or banner
        (:attr:`_LEGACY_LOG_START`). Best-effort, per file.

        Returns:
            list: The paths removed.
        """
        folder = getattr(self, "export_dir", None)
        if not folder or not os.path.isdir(folder):
            return []
        extensions = {
            ext for exts in ptk.ExportProfile.OUTPUT_EXTENSIONS.values() for ext in exts
        }
        # The exports that wrote those logs shipped a USD as a bare layer.
        extensions.add(".usd")
        names = os.listdir(folder)
        shipped = {
            os.path.splitext(n)[0].casefold()
            for n in names
            if os.path.splitext(n)[1].lower() in extensions
        }
        removed = []
        for name in names:
            stem, ext = os.path.splitext(name)
            if ext.lower() != RunLog.EXTENSION:
                continue
            if stem.lstrip(".").casefold() not in shipped:
                continue
            path = os.path.join(folder, name)
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    first = next((ln for ln in fh if ln.strip()), "")
                if first and not self._LEGACY_LOG_START.match(first):
                    continue
                os.remove(path)
                removed.append(path)
            except OSError:
                continue
        if removed:
            self.logger.info(
                f"Removed {len(removed)} old export log(s) from {folder}: the "
                "run log is one file per scene now."
            )
        return removed


class SceneExportHandoff(object):
    """A hand-off bridge whose payload is the Scene Exporter's deliverable.

    Mixed in over a :class:`HandoffBridge`: :meth:`produce_scene_export` exports
    the resolved scope with the host's exporter (:attr:`SCENE_EXPORTER`) as a
    fresh panel would (:meth:`SceneExporterBase.panel_defaults`), a few rows
    changed (:attr:`SCENE_EXPORT_OVERRIDES`), into the run's scratch folder; the
    deliverer takes it from there. What the target app gets is then exactly what
    the Scene Exporter writes -- its tasks, checks, records and finishing pass --
    with no second export path to keep in step. Written once here: a host's
    bridge configures the two attributes and calls it from its ``_produce``.
    """

    #: The host's Scene Exporter class, or its ``"module:qualified.name"``
    #: target, imported on use (so naming it costs the bridge no import).
    SCENE_EXPORTER: Any = None
    #: ``{row name: value}`` the hand-off changes from a fresh panel's.
    SCENE_EXPORT_OVERRIDES: Dict[str, Any] = {}
    #: What to do when a check fails mid-export (the exporter's
    #: ``decide_check_failure`` seam: a panel's dialog); ``None``: the
    #: exporter's own, which asks the console and stops when nobody answers.
    decide_check_failure: Optional[Callable[[str, List[str], List[str]], str]] = None
    #: The Scene Exporter of the send under way (after it, the last one's): what
    #: a :attr:`decide_check_failure` dialog words itself with, as the Scene
    #: Exporter's own panel does (``check_failure_html``, ``CHECK_FAILURE_CHOICES``).
    exporter: Optional["SceneExporterBase"] = None

    def scene_exporter(self) -> "SceneExporterBase":
        """The host's Scene Exporter (:attr:`SCENE_EXPORTER`), logging into this
        bridge's log and asking :attr:`decide_check_failure` on a failed check;
        kept as :attr:`exporter`."""
        cls = self.SCENE_EXPORTER
        if cls is None:
            raise NotImplementedError(f"{type(self).__name__} sets no SCENE_EXPORTER")
        if isinstance(cls, str):
            cls = ptk.Operation.resolve_target(cls)
        self.exporter = cls(log_level=None, logger=self.logger, decide_check_failure=self.decide_check_failure)
        return self.exporter

    def produce_scene_export(self, objects, request):
        """The scope as the Scene Exporter writes it, the payload a bridge's
        ``_produce`` returns; ``None`` when the export stopped (said in its log:
        a failed check, nothing to export)."""
        from pythontk.core_utils.handoff.app_handoff import Payload

        exporter = self.scene_exporter()
        name = self._default_asset_name(objects)
        path = exporter.export_with_values(
            self._scratch_dir(request, "export"),
            objects,
            exporter.panel_defaults(),
            output_name=name,
            overrides=self.SCENE_EXPORT_OVERRIDES,
        )
        if not path:
            return None
        return Payload(primary=path, extras={"default_asset_name": name})

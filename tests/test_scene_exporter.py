# !/usr/bin/python
# coding=utf-8
"""Tests for :class:`pythontk.SceneExporterBase` -- the exporter's DCC-free shell.

The DCC suites (mayatk / blendertk ``test_scene_exporter``) drive it through
their ``SceneExporter`` subclasses and real task managers; these pin the shell
on a stub task manager: the progress stream, the per-check override decision
and its dialog body, and the hooks a host plugs into.
"""

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import pythontk as ptk
from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord
from pythontk.core_utils.engines.scene_export.scene_exporter import (
    SceneExporterBase,
)


class _StubTasks:
    """The slice of a host TaskManager the shell talks to."""

    def __init__(self, logger):
        self.logger = logger
        self.progress_callback = None
        self.kept_edits = []
        self._last_failed_checks = []
        self._last_skipped_tasks = []
        self._last_skipped_checks = []
        self._last_task_count = 0
        self._last_check_count = 0
        self.task_definitions = {}
        self.check_definitions = {}

    def _dispatchable_count(self, tasks):
        return len(tasks)

    def run_tasks(self, tasks):
        """Fail every ``check_*`` in *tasks*, asking the handler as the real
        runner does; the run proceeds when each failure was overridden."""
        self.handler_seen = self.failed_check_handler
        checks = [n for n in tasks if n.startswith("check_")]
        overridden, every = [], False
        for i, name in enumerate(checks):
            if every:
                overridden.append(name)
                continue
            answer = self.failed_check_handler(name, ["bad"], checks[i + 1 :])
            if answer == "abort":
                break
            every = answer == "override_all"
            overridden.append(name)
        self._last_failed_checks = list(checks)
        self._last_overridden_checks = overridden
        return len(overridden) == len(checks)


def _rest_value(spec):
    """A row reader, named by target in a test."""
    return True, f"rest:{spec.get('setChecked')}"


class _Exporter(SceneExporterBase):
    TASK_MANAGER_CLASS = _StubTasks


class _SettingsStore:
    """uitk's SettingsManager surface: ``<objectName>/<signal>`` keys;
    ``remove(name)`` drops the row's whole group."""

    def __init__(self, data):
        self.data, self.synced = dict(data), False

    def keys(self):
        return list(self.data)

    def value(self, key, default=None):
        return self.data.get(key, default)

    def setValue(self, key, value):
        self.data[key] = value

    def remove(self, key):
        for k in [k for k in self.data if k == key or k.startswith(key + "/")]:
            del self.data[k]

    def sync(self):
        self.synced = True


class TestHooks(unittest.TestCase):
    def test_the_naming_hooks_are_declared_and_a_bare_shell_has_no_tokens(self):
        """``name_context`` is the host's to add (declared, never bound: a
        default would be an override of each host's); ``NAME_TOKENS``
        configuration that describes no scene. Added: 2026-12-09"""
        self.assertEqual(_Exporter.NAME_TOKENS, {})
        self.assertIn("name_context", SceneExporterBase.__annotations__)
        self.assertFalse(hasattr(SceneExporterBase, "name_context"))

    def test_the_host_task_manager_is_built_with_the_exporter_logger(self):
        exporter = _Exporter()
        self.assertIsInstance(exporter.task_manager, _StubTasks)
        self.assertIs(exporter.task_manager.logger, exporter.logger)
        self.assertEqual(exporter.logger.name.rsplit(".", 1)[-1], "_Exporter")

    def test_a_panel_passes_its_logger_and_dialogs_in(self):
        """A panel composes the exporter: its logger is adopted BEFORE the task
        manager is built (so every task logs into the panel), its dialogs answer
        the two seams, and ``log_level=None`` leaves the panel's level alone.
        The class-shared logger and the default seams are untouched."""
        import logging

        panel_logger = logging.getLogger("test_scene_exporter_panel_logger")
        panel_logger.setLevel(logging.INFO)
        asked = []

        def confirm(question):
            asked.append(question)
            return True

        def decide(check, messages, remaining):
            return "override_all"

        exporter = _Exporter(
            log_level=None,
            logger=panel_logger,
            confirm=confirm,
            decide_check_failure=decide,
        )
        self.assertIs(exporter.logger, panel_logger)
        self.assertIs(exporter.task_manager.logger, panel_logger)
        self.assertEqual(panel_logger.level, logging.INFO)
        self.assertIs(exporter.confirm, confirm)
        self.assertIs(exporter.decide_check_failure, decide)
        self.assertEqual(
            exporter.decide_check_failure("check_a", [], []), "override_all"
        )
        # The headless default routes through the instance's confirm.
        self.assertEqual(
            _Exporter.decide_check_failure(exporter, "check_a", ["bad"], []),
            "override",
        )
        self.assertTrue(asked)
        plain = _Exporter()
        self.assertIsNot(plain.logger, panel_logger)
        self.assertNotIn("confirm", vars(plain))

    def test_export_cancelled_reads_the_last_run(self):
        exporter = _Exporter()
        self.assertFalse(exporter.export_cancelled)
        exporter._export_cancelled = True
        self.assertTrue(exporter.export_cancelled)

    def test_the_saved_scene_is_the_host_scene_stores(self):
        """The shell reads the open scene's path from the host's scene store
        (``STORE.scene_path``), configuration a host sets; it overrides
        nothing."""

        class _Store:
            path = ""

            @classmethod
            def scene_path(cls):
                return cls.path

        class _Bound(_Exporter):
            STORE = _Store

        self.assertEqual(_Exporter()._saved_scene_path(), "")
        exporter = _Bound()
        self.assertEqual(exporter._saved_scene_path(), "")
        _Store.path = os.path.join("proj", "scenes", "a.ma")
        self.assertEqual(exporter._saved_scene_path(), _Store.path)
        self.assertEqual(
            exporter.resolve_export_dir(None), os.path.join("proj", "scenes")
        )
        # A store answering None for an unsaved scene still reads as unsaved.
        _Store.path = None
        self.assertEqual(exporter._saved_scene_path(), "")

    def test_the_export_folder_falls_back_to_the_saved_scene(self):
        exporter = _Exporter()
        self.assertEqual(exporter.resolve_export_dir(None), "")
        exporter._saved_scene_path = lambda: os.path.join("proj", "scenes", "a.ma")
        self.assertEqual(
            exporter.resolve_export_dir(None), os.path.join("proj", "scenes")
        )
        self.assertEqual(exporter.resolve_export_dir("out"), os.path.abspath("out"))

    def test_the_log_file_records_what_the_run_logs(self):
        """Measured 2026-10-09: a production export's ``.log`` was 0 bytes --
        the handler sat on a bare logger named after the class, which neither
        the exporter nor its task manager logs through. Closing removes only
        that handler: a caller's own on the same logger stays.
        Added: 2026-10-09"""
        import logging

        from pythontk.file_utils.temp_artifacts import TempArtifacts

        exporter = _Exporter(log_level="INFO")
        caller = logging.NullHandler()
        exporter.logger.addHandler(caller)
        self.addCleanup(exporter.logger.removeHandler, caller)
        with TempArtifacts("test_scene_exporter_log", policy="scoped") as temp:
            path = os.path.join(temp.dir_path(), "run.log")
            exporter.setup_file_logging(path)
            exporter.task_manager.logger.info("Executing Task #1/1: smart_bake")
            exporter.close_file_handlers()
            with open(path, encoding="utf-8") as fh:
                self.assertIn("Executing Task #1/1: smart_bake", fh.read())
        self.assertIn(caller, exporter.logger.handlers)
        self.assertFalse(
            [h for h in exporter.logger.handlers if isinstance(h, logging.FileHandler)]
        )

    def test_the_log_file_keeps_the_run_banner_at_every_level(self):
        """Measured 2026-10-10 on real Maya exports: at the panel's ERROR level
        a clean run's ``.log`` was 0 bytes, and at every level the EXPORT
        SUCCESSFUL box was missing -- the file opened in cp1252, so the box's
        glyphs raised on write. The banner bypasses the level, so with it
        written the file always records how the run ended; its markup and the
        records' links are stripped to plain text.
        Added: 2026-10-10"""
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        exporter = _Exporter(log_level="ERROR")
        with TempArtifacts("test_scene_exporter_banner", policy="scoped") as temp:
            path = os.path.join(temp.dir_path(), "run.log")
            exporter.setup_file_logging(path)
            try:
                exporter.logger.log_box(
                    "EXPORT SUCCESSFUL",
                    ["✓ File written successfully", "Path: café.fbx"],
                    level="SUCCESS",
                )
                link = exporter.logger.log_link("pCube1", "select", node="|pCube1")
                exporter.logger.error(f"Missing → {link}")
            finally:
                exporter.close_file_handlers()
            with open(path, encoding="utf-8") as fh:
                content = fh.read()
        self.assertIn("EXPORT SUCCESSFUL", content)
        self.assertIn("✓ File written successfully", content)
        self.assertIn("Missing → pCube1", content)
        self.assertNotIn("<span", content)
        self.assertNotIn("<a ", content)

    def test_the_kept_edits_advice_is_the_hosts_word(self):
        exporter = _Exporter()
        exporter.task_manager.kept_edits = ["tied keys"]
        exporter.KEPT_EDITS_ADVICE = "Undo is on you."
        with self.assertLogs(exporter.logger, "WARNING") as log:
            exporter._warn_stopped_before_write("Stopped.")
        self.assertIn("tied keys. Undo is on you.", log.output[0])


class TestDefaultFbxPreset(unittest.TestCase):
    """The preset a run loads when none is chosen is named once, here, and
    leads each host's list: what a panel shows first, and so selects where
    nothing is saved."""

    def test_the_default_leads_and_the_rest_keep_their_order(self):
        name = SceneExporterBase.DEFAULT_FBX_PRESET
        listed = {"zeta": 1, "alpha": 2, name: 3, "mid": 4}
        ordered = SceneExporterBase.default_preset_first(listed)
        self.assertEqual(list(ordered), [name, "zeta", "alpha", "mid"])
        self.assertEqual(ordered, listed)
        self.assertEqual(list(listed)[0], "zeta", "the argument is left as given")

    def test_a_list_without_the_default_is_returned_as_it_is(self):
        listed = {"zeta": 1, "alpha": 2}
        ordered = SceneExporterBase.default_preset_first(listed)
        self.assertEqual(list(ordered), ["zeta", "alpha"])
        self.assertIsNot(ordered, listed)


class TestRunLog(unittest.TestCase):
    """The run's log: ONE file per scene in the per-user cache
    (``ptk.RunLog``), never one per export beside the deliverable."""

    def setUp(self):
        from unittest import mock

        from pythontk.core_utils.user_config import UserConfig
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        temp = TempArtifacts("test_scene_exporter_run_log", policy="scoped")
        self.addCleanup(temp.cleanup)
        root = temp.dir_path()
        self.out = os.path.join(root, "out")
        os.makedirs(self.out)
        env = mock.patch.dict(
            os.environ, {UserConfig.CACHE_ROOT_ENV_VAR: os.path.join(root, "cache")}
        )
        env.start()
        self.addCleanup(env.stop)
        self.exporter = _Exporter(log_level="INFO")
        self.addCleanup(self.exporter.close_file_handlers)
        self.exporter.export_dir = self.out
        self.scene = os.path.join(root, "shot1", "hero.ma")
        self.exporter._saved_scene_path = lambda: self.scene

    def _export(self, name, succeeded=True):
        self.exporter.export_path = os.path.join(self.out, name + ".fbx")
        self.exporter._setup_file_logging()
        self.exporter.logger.info("exporting " + name)
        self.exporter._close_file_logging(succeeded)

    def _read_log(self):
        with open(self.exporter.log_file_path(), encoding="utf-8") as fh:
            return fh.read()

    def test_every_export_of_a_scene_appends_to_one_log(self):
        """Measured 2026-10-13: each export wrote ``<export name>.log`` beside
        the deliverable, so a timestamped Output Filename left a new log in the
        delivery folder on every run, and nothing ever removed one.
        Added: 2026-10-13"""
        self._export("hero_2026-10-13_10-00-00")
        self._export("hero_2026-10-13_10-05-00", succeeded=False)
        self.assertEqual([f for f in os.listdir(self.out) if f.endswith(".log")], [])
        log = self.exporter.log_file_path()
        self.assertEqual(os.listdir(os.path.dirname(log)), [os.path.basename(log)])
        content = self._read_log()
        self.assertIn("exporting hero_2026-10-13_10-00-00", content)
        self.assertIn("exporting hero_2026-10-13_10-05-00", content)
        self.assertIn("Export succeeded", content)
        self.assertIn("Export failed", content)
        self.assertIn(self.scene, content)

    def test_another_scene_of_the_same_name_keeps_its_own_log(self):
        first = self.exporter.log_file_path()
        self.scene = os.path.join(os.path.dirname(self.out), "shot2", "hero.ma")
        self.assertNotEqual(self.exporter.log_file_path(), first)
        self.assertTrue(os.path.basename(first).startswith("hero_"), first)

    def test_the_log_keeps_debug_detail_the_panel_never_shows(self):
        """The panel has no Log Level option any more: it shows the run at
        INFO and the run log records down to DEBUG. Added: 2026-10-14"""
        import io
        import logging

        stream = io.StringIO()
        panel = logging.StreamHandler(stream)
        self.exporter.logger.addHandler(panel)
        self.addCleanup(self.exporter.logger.removeHandler, panel)
        self.exporter.export_path = os.path.join(self.out, "hero.fbx")
        self.exporter._setup_file_logging()
        self.exporter.logger.debug("per-object detail")
        self.exporter._close_file_logging(True)
        self.assertIn("per-object detail", self._read_log())
        self.assertNotIn("per-object detail", stream.getvalue())
        self.assertEqual(self.exporter.logger.level, logging.INFO)

    def test_the_header_names_the_files_the_format_ships(self):
        """A GLB-only run's export path names its temp FBX; the header must
        name the GLB that actually ships."""
        from types import SimpleNamespace

        self.exporter.task_manager.run = SimpleNamespace(output_format="glb")
        self._export("hero")
        header = next(
            ln for ln in self._read_log().splitlines() if ln.startswith("===== ")
        )
        self.assertIn(os.path.join(self.out, "hero.glb"), header)
        self.assertNotIn("hero.fbx", header)

    def test_a_cancelled_run_says_so(self):
        self.exporter._export_cancelled = True
        self._export("hero")
        self.assertIn("Export canceled", self._read_log())

    def test_the_panel_gets_a_link_to_the_log(self):
        import io
        import logging

        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        self.exporter.logger.addHandler(handler)
        self.addCleanup(self.exporter.logger.removeHandler, handler)
        self._export("hero")
        self.assertIn(self.exporter.log_file_path(), stream.getvalue())

    def _panel(self):
        import io
        import logging

        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        self.exporter.logger.addHandler(handler)
        self.addCleanup(self.exporter.logger.removeHandler, handler)
        return stream

    def test_a_shipped_glb_ends_the_run_with_a_webxr_link(self):
        """The run's last line opens the GLB it shipped in the WebXR preview,
        once: the next run names its own file or none. Added: 2026-10-14"""
        stream = self._panel()
        glb = os.path.join(self.out, "hero.glb")
        self.exporter.export_path = os.path.join(self.out, "hero.fbx")
        self.exporter._setup_file_logging()
        self.exporter._glb_created(glb)
        self.exporter._close_file_logging(True)
        lines = stream.getvalue().strip().splitlines()
        self.assertIn("action://preview", lines[-1])
        self.assertIn("hero.glb", lines[-1])
        self.assertIn("GLB created", stream.getvalue())
        self.assertNotIn("action://preview", self._read_log(), "a panel link")

        self._export("prop")  # no GLB this time
        self.assertEqual(stream.getvalue().count("action://preview"), 1)

    def test_the_webxr_link_survives_a_log_that_never_opened(self):
        stream = self._panel()
        self.exporter._glb_created(os.path.join(self.out, "hero.glb"))
        self.exporter._close_file_logging(True)
        self.assertIn("action://preview", stream.getvalue())

    def test_a_successful_run_ends_with_a_link_to_its_folder(self):
        """The run's last line opens the folder the deliverable landed in,
        beside the WebXR link when a GLB shipped; a run that shipped nothing
        links no folder. Added: 2026-10-19"""
        import html
        import re
        from urllib.parse import parse_qs, urlsplit

        stream = self._panel()
        self._export("hero")
        last = stream.getvalue().strip().splitlines()[-1]
        href = re.search(r'href="(action://open[^"]+)"', last).group(1)
        query = parse_qs(urlsplit(html.unescape(href)).query)
        self.assertEqual(query["path"], [self.out])

        self.exporter._glb_created(os.path.join(self.out, "hero.glb"))
        self._export("hero")
        last = stream.getvalue().strip().splitlines()[-1]
        self.assertIn("action://open", last)
        self.assertIn("action://preview", last)

        before = stream.getvalue().count("Open containing folder")
        self._export("prop", succeeded=False)
        self.assertEqual(stream.getvalue().count("Open containing folder"), before)

    def test_old_logs_beside_deliverables_are_removed(self):
        """The logs earlier versions left beside each deliverable go at the
        next export into that folder -- the exporter's own only: a log naming
        no deliverable there, or holding text the exporter never wrote, stays.
        Added: 2026-10-13"""
        stamp = "2026-10-01 10:00:00,123 - INFO - "
        files = {
            "hero.fbx": "",
            "hero.log": stamp + "Executing Task #1/1\n",
            "hero_v002.glb": "",
            ".hero_v002.log": "",  # empty: the 2026-10-09 wrong-logger bug
            "prop.usd": "",
            "prop.log": "╔══╗\n",  # a box first (ERROR level)
            "notes.log": stamp + "no deliverable of this name\n",
            "rig.fbx": "",
            "rig.log": "the artist's own notes\n",
        }
        for name, text in files.items():
            with open(os.path.join(self.out, name), "w", encoding="utf-8") as fh:
                fh.write(text)
        self._export("hero")
        left = sorted(f for f in os.listdir(self.out) if f.endswith(".log"))
        self.assertEqual(left, ["notes.log", "rig.log"])

    def test_a_log_that_cannot_open_never_stops_the_export(self):
        from unittest import mock

        from pythontk.core_utils.logging_mixin import RunLog

        self.exporter.export_path = os.path.join(self.out, "hero.fbx")
        for error in (
            PermissionError("denied"),  # an unwritable cache
            UnicodeEncodeError("utf-8", "\ud800", 0, 1, "surrogate"),  # the header
        ):
            with self.subTest(error=type(error).__name__):
                with mock.patch.object(RunLog, "attach", side_effect=error):
                    with self.assertLogs(self.exporter.logger, "WARNING") as log:
                        self.exporter._setup_file_logging()
                self.assertIn("could not be opened", log.output[0])
                self.assertIsNone(getattr(self.exporter, "file_handler", None))
                self.exporter._close_file_logging(True)  # nothing open: a no-op


class TestProgress(unittest.TestCase):
    def test_one_stream_counts_pipeline_entries_then_phases(self):
        exporter = _Exporter()
        seen = []
        exporter._progress_begin(
            lambda c, t, m: seen.append((c, t, m)), {"a": 1, "b": 2}, phases=2
        )
        exporter.task_manager.progress_callback(1, 2, "task a")
        exporter._progress_step("write")
        exporter._progress_step("glb")
        exporter._progress_finish("done")
        exporter._progress_end()
        self.assertEqual(
            seen,
            [(1, 4, "task a"), (1, 4, "write"), (2, 4, "glb"), (4, 4, "done")],
        )
        self.assertIsNone(exporter.task_manager.progress_callback)

    def test_a_cancel_is_honoured_only_before_the_write(self):
        import pythontk as ptk

        exporter = _Exporter()
        exporter._progress_begin(lambda c, t, m: False, {}, phases=1)
        with self.assertRaises(ptk.OperationCancelled):
            exporter._progress_step("write")
        exporter._progress_cancellable = False
        exporter._progress_note("finishing")  # ignored, not raised


class TestCheckFailure(unittest.TestCase):
    """A failed check is decided where it fails: override it, override it and
    every later one, or stop (``decide_check_failure``; added 2026-10-04)."""

    def test_headless_asks_on_the_console_for_this_one_check(self):
        import pythontk as ptk

        exporter = _Exporter()
        asked = []
        exporter.confirm = lambda question: asked.append(question) or True
        answer = exporter.decide_check_failure(
            "check_path_length", ["too long: C:/a"], ["check_b"]
        )
        self.assertEqual(answer, ptk.TaskFactory.CHECK_OVERRIDE)
        self.assertIn("Check failed: Path Length.", asked[0])
        self.assertIn("too long: C:/a", asked[0])
        self.assertIn("1 check(s) still to run.", asked[0])
        exporter.confirm = lambda question: False
        self.assertEqual(
            exporter.decide_check_failure("check_a", [], []),
            ptk.TaskFactory.CHECK_ABORT,
        )

    def test_a_check_reads_as_its_panel_row(self):
        exporter = _Exporter()
        exporter.task_manager.check_definitions = {
            "check_a": {"setText": "Check For A"},
            "check_b": {"set_row_label": "Max B"},
        }
        self.assertEqual(exporter.check_label("check_a"), "Check For A")
        self.assertEqual(exporter.check_label("check_b"), "Max B")
        self.assertEqual(exporter.check_label("check_no_row"), "No Row")

    def test_a_preset_picked_says_what_its_retired_rows_no_longer_do(self):
        """REGRESSION (2026-10-19): a released preset asking for a check whose
        row retired loaded with the check gone and nothing said. Both panels
        call this when a preset is picked."""
        exporter = _Exporter()
        exporter.task_manager.task_definitions = {
            "snap_keys_to_frame": {"widget_type": "QCheckBox", "setText": "Snap"}
        }
        stored = {"snap_keys_to_frame": False, "check_floating_point_keys": True}
        with self.assertLogs(exporter.logger, level="WARNING") as caught:
            exporter.note_retired_preset_rows("Engine", stored)
        self.assertIn("Preset 'Engine'", caught.output[0])
        self.assertIn("Floating Point Keys", caught.output[0])
        with self.assertNoLogs(exporter.logger, level="DEBUG"):
            exporter.note_retired_preset_rows("Engine", None)
            exporter.note_retired_preset_rows("", stored)

    def test_saved_panel_state_says_once_what_its_retired_rows_no_longer_do(self):
        """REGRESSION (2026-10-19): the panel's own saved state (not a preset)
        kept a retired check row's value where no widget restores it, so a
        user whose Snap Keys To Frame was saved off lost the check its row had
        run, with nothing said. Both panels call this on init; the retired
        keys go once said, so it is said once."""
        exporter = _Exporter()
        exporter.task_manager.task_definitions = {
            "snap_keys_to_frame": {
                "widget_type": "QCheckBox",
                "setText": "Snap Keys To Frame",
                "setChecked": True,
            },
            "conform_shape_names": {
                "widget_type": "QCheckBox",
                "setText": "Fix Mangled Names",
                "setChecked": True,
            },
        }
        store = _SettingsStore(
            {
                "snap_keys_to_frame/toggled": False,
                "check_floating_point_keys/toggled": True,
                # Its fix never saved a value: the row starts at its default (on).
                "check_mangled_names/toggled": False,
                "baked_reflections/currentIndexChanged": "Quarter",
                "cmb004/currentIndexChanged": 1,
            }
        )
        with self.assertLogs(exporter.logger, level="INFO") as caught:
            exporter.note_retired_panel_state(store)
        warned = [r.getMessage() for r in caught.records if r.levelname == "WARNING"]
        said = "\n".join(caught.output)
        self.assertTrue(
            any("Floating Point Keys (Snap Keys To Frame)" in m for m in warned), said
        )
        self.assertIn("Mangled Names (Fix Mangled Names)", said)
        self.assertIn("Baked Reflections to Quarter", said)
        self.assertEqual(
            sorted(store.data),
            ["cmb004/currentIndexChanged", "snap_keys_to_frame/toggled"],
            "the retired rows' keys go; a live row's stay",
        )
        self.assertTrue(store.synced, "the removal is flushed, so it holds")
        with self.assertNoLogs(exporter.logger, level="DEBUG"):
            exporter.note_retired_panel_state(store)

    def test_a_retyped_rows_saved_value_moves_to_the_key_its_widget_reads(self):
        """REGRESSION (2026-11-26): Check Hierarchy vs Existing FBX became a
        combo, and the panel's saved state keys a value by its widget's signal
        (``<objectName>/toggled`` for the checkbox, ``/currentIndexChanged``
        for the combo), so a user whose check was on opened at OFF: the strict
        check silently off on the first export after the upgrade. The value
        moves once, ``True`` to Strict's position and ``False`` to OFF's."""
        from pythontk.core_utils.engines.scene_export.export_profile import (
            ExportProfile,
        )

        options = list(ExportProfile.HIERARCHY_CHECK_OPTIONS.values())
        row = "check_hierarchy_vs_existing_fbx"
        for saved, level in ((True, "strict"), (False, None)):
            with self.subTest(saved=saved):
                store = _SettingsStore(
                    {f"{row}/toggled": saved, "cmb004/currentIndexChanged": 1}
                )
                _Exporter().note_retired_panel_state(store)
                self.assertEqual(
                    sorted(store.data),
                    sorted(["cmb004/currentIndexChanged", f"{row}/currentIndexChanged"]),
                )
                self.assertEqual(options[store.data[f"{row}/currentIndexChanged"]], level)
                self.assertTrue(store.synced, "the move is flushed, so it holds")
        # A value the combo already saved stands; the old key just goes.
        store = _SettingsStore(
            {f"{row}/toggled": True, f"{row}/currentIndexChanged": 2}
        )
        _Exporter().note_retired_panel_state(store)
        self.assertEqual(store.data, {f"{row}/currentIndexChanged": 2})

    def test_a_saved_regex_field_folds_into_the_saved_output_filename_once(self):
        """REGRESSION (2026-10-19): both panels read the retired RegEx field as
        ``settings.value("txt002")``, but the switchboard saves it under
        ``txt002/textChanged``, so a saved rule never migrated; and folded
        into the widget, the field's own restore would have overwritten it.
        The fold now lands where the Output Filename restores from."""
        exporter = _Exporter()
        store = _SettingsStore(
            {
                "txt001/textChanged": "WIP_*",
                "txt002/textChanged": "test_|prod_",
                "cmb004/currentIndexChanged": 1,
            }
        )
        saved = []

        def save(pattern):  # the panel's ui.state.save(txt001, pattern)
            saved.append(pattern)
            store.setValue("txt001/textChanged", pattern)

        with self.assertLogs(exporter.logger, level="INFO") as caught:
            folded = exporter.migrate_legacy_regex(store, "txt001", save)
        self.assertEqual(folded, "WIP_{scene:test_->prod_}")
        self.assertEqual(saved, [folded])
        self.assertIn(folded, caught.output[0])
        self.assertEqual(
            sorted(store.data),
            ["cmb004/currentIndexChanged", "txt001/textChanged"],
            "the retired key goes; a live row's stay",
        )
        self.assertTrue(store.synced, "the removal is flushed, so it holds")
        with self.assertNoLogs(exporter.logger, level="DEBUG"):
            self.assertIsNone(exporter.migrate_legacy_regex(store, "txt001", save))
        self.assertEqual(saved, [folded], "once")

    def test_a_regex_whose_fold_was_not_stored_is_kept_for_the_next_open(self):
        """The retired key goes only once the fold is stored: a save that wrote
        nothing (a suppressed store) must not cost the user the rule."""
        exporter = _Exporter()
        store = _SettingsStore({"txt002/textChanged": "_bar.*"})
        self.assertIsNone(
            exporter.migrate_legacy_regex(store, "txt001", lambda pattern: None)
        )
        self.assertEqual(store.data, {"txt002/textChanged": "_bar.*"})

    def test_a_blank_regex_field_just_goes(self):
        exporter = _Exporter()
        store = _SettingsStore({"txt002/textChanged": "  "})
        saved = []
        with self.assertNoLogs(exporter.logger, level="INFO"):
            self.assertIsNone(
                exporter.migrate_legacy_regex(store, "txt001", saved.append)
            )
        self.assertEqual((store.data, saved), ({}, []))

    def test_the_dialog_body_names_the_failure_and_what_is_left(self):
        exporter = _Exporter()
        exporter.task_manager.check_definitions = {
            "check_a": {"setText": "Check <A>"},
            "check_b": {"setText": "Check B\n"},  # a stray break in a label
        }
        exporter._overridden_checks = ["check_b"]
        body = exporter.check_failure_html(
            "check_a",
            ["C:/x & <y>.png"] + [f"m{i}" for i in range(9)],
            ["check_b"] + [f"check_r{i}" for i in range(14)],
        )
        self.assertNotIn(chr(10), body, "a newline becomes a break in the box")
        self.assertIn("Check &lt;A&gt;", body, "labels are escaped")
        self.assertIn("C:/x &amp; &lt;y&gt;.png", body, "messages are escaped")
        self.assertIn("4 more in the log", body)
        self.assertIn("Still to run (15):", body)
        self.assertIn("and 3 more", body)
        self.assertIn("Already overridden this run: Check B", body)
        for button in exporter.CHECK_FAILURE_CHOICES:
            self.assertIn(f"<b>{button}</b>", body, "each button is explained")

    def test_a_failed_checks_message_reads_the_same_in_the_log_and_the_dialog(self):
        """REGRESSION (2026-11-27, demo recording): the dialog printed a
        failed check's links as tag text (``<a href="action://reveal?...">
        BOLT_Shape2</a>``) while the log pane rendered them and dropped the
        ``<UDIM>`` of its paths. A check message is plain text whose only
        markup is log links (``TaskFactory``): the log keeps the link live and
        escapes the text; the dialog, whose box hands a link to the OS, shows
        the link's label; the console prompt reads plain text."""
        import pythontk as ptk

        class _Tasks(ptk.TaskFactory):
            task_definitions, check_definitions = {}, {}

            def check_below_floor(self, value):
                link = self.logger.log_link("BOLT_Shape2", "reveal", node="|g|BOLT")
                return False, [f"Object: {link} -> wood_<UDIM>.png"]

        class _Linked(SceneExporterBase):
            TASK_MANAGER_CLASS = _Tasks

        exporter = _Linked()
        exporter._overridden_checks = []
        link = exporter.logger.log_link("BOLT_Shape2", "reveal", node="|g|BOLT")
        shown, asked = [], []
        exporter.confirm = lambda question: asked.append(question) or False

        def decide(check, messages, remaining):
            shown.append(exporter.check_failure_html(check, messages, remaining))
            return SceneExporterBase.decide_check_failure(
                exporter, check, messages, remaining
            )

        exporter.decide_check_failure = decide
        with self.assertLogs(exporter.logger, "ERROR") as log:
            self.assertFalse(exporter._run_task_pipeline({"check_below_floor": True}))
        logged = [r.getMessage() for r in log.records if "Object:" in r.getMessage()]
        self.assertEqual(logged, [f"Object: {link} -&gt; wood_&lt;UDIM&gt;.png"])
        self.assertIn("Object: BOLT_Shape2 -&gt; wood_&lt;UDIM&gt;.png", shown[0])
        self.assertNotIn("<a ", shown[0], "a message box cannot follow the link")
        self.assertIn("  Object: BOLT_Shape2 -> wood_<UDIM>.png", asked[0])

    def test_the_pipeline_records_each_override_for_the_banner(self):
        import pythontk as ptk

        exporter = _Exporter()
        answers = [ptk.TaskFactory.CHECK_OVERRIDE, ptk.TaskFactory.CHECK_OVERRIDE]
        exporter.decide_check_failure = lambda c, m, r: answers.pop(0)
        exporter._overridden_checks = []
        with self.assertLogs(exporter.logger, "WARNING") as log:
            self.assertTrue(exporter._run_task_pipeline({"check_a": 1, "check_b": 1}))
        self.assertEqual(exporter._overridden_checks, ["check_a", "check_b"])
        self.assertIn("2 failed check(s): check_a, check_b", log.output[-1])
        self.assertIsNone(
            exporter.task_manager.failed_check_handler,
            "the handler is armed for the run only",
        )

    def test_an_override_all_is_recorded_whole_from_the_runner(self):
        """After Override All the runner lets failures through without asking,
        so only its list names every one."""
        import pythontk as ptk

        exporter = _Exporter()
        exporter.decide_check_failure = lambda c, m, r: (
            ptk.TaskFactory.CHECK_OVERRIDE_ALL
        )
        exporter._overridden_checks = []
        self.assertTrue(
            exporter._run_task_pipeline({"check_a": 1, "check_b": 1, "check_c": 1})
        )
        self.assertEqual(exporter._overridden_checks, ["check_a", "check_b", "check_c"])

    def test_a_cancel_blocks_the_write_and_names_what_was_kept(self):
        import pythontk as ptk

        exporter = _Exporter()
        exporter.decide_check_failure = lambda c, m, r: ptk.TaskFactory.CHECK_ABORT
        exporter.task_manager.kept_edits = ["repaired names"]
        exporter._overridden_checks = []
        with self.assertLogs(exporter.logger, "WARNING") as log:
            self.assertFalse(exporter._run_task_pipeline({"check_a": 1}))
        self.assertIn("Export blocked by failed checks.", log.output[-1])
        self.assertIn("repaired names", log.output[-1])
        self.assertEqual(exporter._overridden_checks, [])

    def test_the_after_the_run_consent_is_gone(self):
        """``confirm_check_override`` outlived its window (0.14.0): a run asks
        ``decide_check_failure`` as each check fails."""
        self.assertFalse(hasattr(_Exporter(), "confirm_check_override"))


class TestRunConfigFromValues(unittest.TestCase):
    """The export button's contract over a panel's ``{objectName: value}``."""

    def test_the_output_format_is_its_declared_rows_value(self):
        exporter = _Exporter()
        config = exporter.run_config_from_values({"cmb004": "glb"})
        self.assertEqual(config["tasks"]["output_format"], "glb")
        self.assertNotIn(
            "output_format", exporter.run_config_from_values({})["tasks"]
        )

    def test_the_format_row_is_the_saved_cmb004(self):
        """The Output Format's objectName is a saved name every export preset
        stores, so its row keeps the spelling the presets hold."""
        self.assertEqual(
            SceneExporterBase.SETTINGS_DEFINITIONS["output_format"]["object_name"],
            "cmb004",
        )


class TestExportWithValues(unittest.TestCase):
    """A headless run with a panel's values: what a hand-off (an engine
    app's send) runs the Scene Exporter with, a few rows changed."""

    def _exporter(self):
        exporter = _Exporter()
        tm = exporter.task_manager
        tm.task_definitions = {
            "export_data_node": {"widget_type": "QCheckBox", "setText": "Export Data", "setChecked": True},
            "set_workspace": {"widget_type": "QCheckBox", "setChecked": True},
            "bake_range": {"widget_type": "ComboBox", "add": {"Off": None, "Scene": "scene", "Keys": "keys"}, "setCurrentIndex": 1},
            "mode": {"widget_type": "ComboBox", "add": lambda: {"Visible": "visible", "All": "all"}},
            "ignore_groups": {"widget_type": "QLineEdit", "setPlaceholderText": "names"},
        }
        tm.check_definitions = {
            "check_floor": {"widget_type": "SpinBox", "object_name": "floor_depth", "setValue": 0.5, "value_method": "value"},
            "check_paths": {"widget_type": "QCheckBox", "setChecked": False},
        }
        exporter._definition_tables_cache = None
        return exporter

    def test_a_run_takes_the_values_with_its_overrides_and_format(self):
        exporter = self._exporter()
        seen = {}

        def perform_export(**kwargs):
            seen.update(kwargs)
            exporter.export_path = os.path.join(kwargs["export_dir"], "crate.fbx")
            return True

        exporter.perform_export = perform_export
        values = {"export_data_node": True, "set_workspace": True, "bake_range": "scene"}
        path = exporter.export_with_values("C:/out", ["crate"], values, "crate", overrides={"set_workspace": False})
        self.assertEqual(path, os.path.join("C:/out", "crate.fbx"))
        tasks = seen["tasks"]
        self.assertEqual(tasks["output_format"], "fbx")
        self.assertTrue(tasks["export_data_node"])
        self.assertNotIn("set_workspace", tasks, "an override switched it off")
        self.assertEqual(seen["objects"], ["crate"])
        self.assertFalse(seen["export_visible"], "the given objects are the scope")

    def test_a_failed_run_returns_nothing_and_an_unknown_row_refuses(self):
        exporter = self._exporter()
        exporter.perform_export = lambda **kwargs: False
        self.assertIsNone(exporter.export_with_values("C:/out", ["crate"], {}))
        with self.assertRaisesRegex(KeyError, "no_such_row"):
            exporter.export_with_values("C:/out", ["crate"], {}, overrides={"no_such_row": True})


class TestSceneExportHandoff(unittest.TestCase):
    """A hand-off whose payload is the Scene Exporter's deliverable (an engine
    app's send): the host configures its exporter, the run is
    written once."""

    def _bridge(self, path):
        from pythontk.core_utils.engines.scene_export.scene_exporter import SceneExportHandoff

        seen = {}

        class _Exporter2(_Exporter):
            ROW_DEFAULT = staticmethod(lambda spec: (True, spec.get("setChecked", False)))

            def export_with_values(self, export_dir, objects, values, output_name=None, overrides=None, output_format="fbx"):
                seen.update(export_dir=export_dir, objects=objects, values=values, name=output_name, overrides=overrides)
                return path

        class _Bridge(SceneExportHandoff):
            SCENE_EXPORTER = _Exporter2
            SCENE_EXPORT_OVERRIDES = {"set_workspace": False}
            logger = None

            def _scratch_dir(self, request, name):
                return "C:/scratch/" + name

            def _default_asset_name(self, objects):
                return "crate"

        bridge = _Bridge()
        bridge._seen_exporter = _Exporter2
        return bridge, seen

    def test_the_payload_is_the_exporters_file(self):
        bridge, seen = self._bridge("C:/scratch/export/crate.fbx")
        original = bridge._seen_exporter.definition_tables

        def tables(self):
            return ({"export_data_node": {"widget_type": "QCheckBox", "setChecked": True}}, {})

        bridge._seen_exporter.definition_tables = tables
        self.addCleanup(setattr, bridge._seen_exporter, "definition_tables", original)
        payload = bridge.produce_scene_export(["crate"], object())
        self.assertEqual(payload.primary, "C:/scratch/export/crate.fbx")
        self.assertEqual(payload.extras["default_asset_name"], "crate")
        self.assertEqual(seen["values"], {"export_data_node": True}, "the panel's rest values")
        self.assertEqual(seen["overrides"], {"set_workspace": False})
        self.assertEqual(seen["export_dir"], "C:/scratch/export")
        # Kept for the send's check-failure dialog (its words and buttons).
        self.assertIsInstance(bridge.exporter, bridge._seen_exporter)

    def test_a_stopped_export_delivers_nothing(self):
        bridge, _seen = self._bridge(None)
        self.assertIsNone(bridge.produce_scene_export(["crate"], object()))

    def test_a_dotted_target_names_the_reader(self):
        """A host names its reader by target, imported on use (uitk's
        ``WidgetSpec.default`` is one): naming it costs nothing at import."""
        exporter = _Exporter()
        exporter.ROW_DEFAULT = f"{__name__}:_rest_value"
        exporter.task_manager.task_definitions = {"export_data_node": {"setChecked": True}}
        exporter._definition_tables_cache = None
        self.assertEqual(exporter.panel_defaults(), {"export_data_node": "rest:True"})

    def test_an_exporter_must_be_configured(self):
        with self.assertRaises(NotImplementedError):
            _Exporter().panel_defaults()


class TestRootExport(unittest.TestCase):
    def test_the_root_serves_the_class(self):
        import pythontk as ptk

        self.assertIs(ptk.SceneExporterBase, SceneExporterBase)



class _Snapshot:
    def __init__(self, records):
        self._records = records

    def record(self, key, default=None):
        return self._records.get(key, default)


class TestUsdMaterials(unittest.TestCase):
    """The ``materials`` record a USD write ships, written into its layer."""

    PNG = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d4944415478da63fccfc0f01f0005050202b8bcf3ed0000000049454e44ae426082"
    )

    def setUp(self):
        from pythontk.file_utils.usd.layers import UsdLayers

        if not UsdLayers.available():
            self.skipTest("pxr is not importable (pythontk[usd])")
        import shutil

        self.out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_tests", "shell_usd_materials")
        shutil.rmtree(self.out, ignore_errors=True)
        self.addCleanup(shutil.rmtree, self.out, True)
        os.makedirs(os.path.join(self.out, "src"))
        os.makedirs(os.path.join(self.out, "deliver"))
        self.albedo = os.path.join(self.out, "src", "albedo.png")
        with open(self.albedo, "wb") as fh:
            fh.write(self.PNG)

    def test_the_record_is_written_over_the_hosts_material_its_maps_beside(self):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        path = os.path.join(self.out, "deliver", "scene.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.Xform.Define(stage, "/scene")
        mesh = UsdGeom.Mesh.Define(stage, "/scene/body")
        host = UsdShade.Material.Define(stage, "/scene/mtl/painted")
        shader = UsdShade.Shader.Define(stage, "/scene/mtl/painted/Principled_BSDF")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 0, 0))
        host.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(host)
        stage.GetRootLayer().Save()

        record = {
            "version": 2,
            "asset": {"version": "2.0"},
            "images": [{"uri": "albedo.png"}, {"uri": "lost.png"}],
            "textures": [{"source": 0}, {"source": 1}],
            "materials": [
                {"name": "painted", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.4}},
                {"name": "unused", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}},
            ],
        }
        exporter = _Exporter()
        exporter.task_manager._scene_snapshot = _Snapshot({"materials": record})
        # The scene's own file for the map (its statement's sources), no folder searched.
        written = exporter._state_usd_materials(
            path, ("st",), lambda: ([{"sources": {"albedo.png": self.albedo}}], [], "")
        )

        self.assertEqual(written, {"painted": "/scene/mtl/painted"})
        self.assertTrue(os.path.isfile(os.path.join(self.out, "deliver", "textures", "albedo.png")))
        stage = Usd.Stage.Open(path)
        bound, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/scene/body")).ComputeBoundMaterial()
        self.assertEqual(str(bound.GetPath()), "/scene/mtl/painted")
        source = bound.ComputeSurfaceSource()[0].GetInput("diffuseColor").GetConnectedSource()[0]
        self.assertEqual(UsdShade.Shader(source).GetInput("file").Get().path, "./textures/albedo.png")
        self.assertFalse(stage.GetPrimAtPath("/scene/mtl/unused"))  # no material the layer holds: none defined
        self.assertEqual(record["images"][0]["uri"], "albedo.png")  # the run's record is left as it was

    def test_a_map_whose_name_holds_a_percent_sign_is_named_as_the_file_is(self):
        """The record names a file as it is; the document handed to the USD
        writer is glTF, whose ``uri`` a reader percent-decodes: the name is
        encoded there, so the layer names the file that was copied."""
        from pxr import Usd, UsdGeom, UsdShade

        name = "bark%20side.png"  # the file's own name, percent sign and all
        literal = os.path.join(self.out, "src", name)
        with open(literal, "wb") as fh:
            fh.write(self.PNG)
        path = os.path.join(self.out, "deliver", "scene.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.Xform.Define(stage, "/scene")
        UsdShade.Material.Define(stage, "/scene/mtl/painted")
        stage.GetRootLayer().Save()
        record = {
            "version": 2,
            "asset": {"version": "2.0"},
            "images": [{"uri": name}],
            "textures": [{"source": 0}],
            "materials": [{"name": "painted", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        }
        exporter = _Exporter()
        exporter.task_manager._scene_snapshot = _Snapshot({"materials": record})

        written = exporter._state_usd_materials(path, ("st",), lambda: ([{"sources": {name: literal}}], [], ""))

        self.assertEqual(written, {"painted": "/scene/mtl/painted"})
        self.assertTrue(os.path.isfile(os.path.join(self.out, "deliver", "textures", name)))
        stage = Usd.Stage.Open(path)  # held: a prim outlives no stage
        material = UsdShade.Material(stage.GetPrimAtPath("/scene/mtl/painted"))
        source = material.ComputeSurfaceSource()[0].GetInput("diffuseColor").GetConnectedSource()[0]
        self.assertEqual(UsdShade.Shader(source).GetInput("file").Get().path, "./textures/" + name)

    def test_a_write_that_left_no_layer_or_fails_is_no_failed_export(self):
        exporter = _Exporter()
        exporter.task_manager._scene_snapshot = _Snapshot(
            {"materials": {"materials": [{"name": "m"}], "images": []}}
        )
        no_inputs = lambda: ([], [], "")  # noqa: E731
        self.assertEqual(exporter._state_usd_materials("no_such_layer.usd", ("st",), no_inputs), {})
        broken = os.path.join(self.out, "deliver", "broken.usda")
        with open(broken, "w", encoding="utf-8") as fh:
            fh.write("#usda 1.0\n(\n  not usd at all")
        with self.assertLogs(exporter.logger, level="WARNING"):
            self.assertEqual(exporter._state_usd_materials(broken, ("st",), no_inputs), {})

    def _layer(self):
        from pxr import Usd, UsdGeom, UsdShade

        path = os.path.join(self.out, "deliver", "scene.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.Xform.Define(stage, "/scene")
        UsdShade.Material.Define(stage, "/scene/mtl/painted")
        stage.GetRootLayer().Save()
        return path

    def _exporter(self):
        exporter = _Exporter()
        exporter.task_manager._scene_snapshot = _Snapshot(
            {
                "materials": {
                    "asset": {"version": "2.0"},
                    "images": [{"uri": "albedo.png"}],
                    "textures": [{"source": 0}],
                    "materials": [{"name": "painted", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
                }
            }
        )
        return exporter

    def test_a_map_that_cannot_be_copied_keeps_the_copy_beside_and_the_write_goes_on(self):
        """A re-export over a read-only map (a checked-out texture) is no failed export."""
        import stat

        path = self._layer()
        kept = os.path.join(self.out, "deliver", "textures", "albedo.png")
        os.makedirs(os.path.dirname(kept))
        with open(kept, "wb") as fh:
            fh.write(b"older")
        os.chmod(kept, stat.S_IREAD)
        self.addCleanup(os.chmod, kept, stat.S_IWRITE | stat.S_IREAD)
        exporter = self._exporter()
        with self.assertLogs(exporter.logger, level="WARNING") as logs:
            written = exporter._state_usd_materials(
                path, ("st",), lambda: ([{"sources": {"albedo.png": self.albedo}}], [], "")
            )
        self.assertEqual(written, {"painted": "/scene/mtl/painted"})
        self.assertTrue(any("albedo.png" in line for line in logs.output))

    def test_a_name_two_statements_give_two_files_takes_neither(self):
        """The scene's own file is found by the rule the delivery's memo holds
        (``MaterialFamilies.source_paths``): two files of one name are never
        a guess. Added: 2026-12-09"""
        other = os.path.join(self.out, "src", "other", "albedo.png")
        os.makedirs(os.path.dirname(other))
        with open(other, "wb") as fh:
            fh.write(self.PNG + b"other")
        path = self._layer()
        exporter = self._exporter()
        statements = [{"sources": {"albedo.png": self.albedo}}, {"sources": {"Albedo.png": other}}]
        with mock.patch.dict(ptk.MaterialFamilies._sources, clear=True):
            exporter._state_usd_materials(path, ("st",), lambda: (statements, [], ""))
        self.assertFalse(os.path.isfile(os.path.join(self.out, "deliver", "textures", "albedo.png")))

    def test_inputs_that_cannot_be_read_are_no_failed_export(self):
        path = self._layer()

        def read_inputs():
            raise RuntimeError("the scene could not be read")

        exporter = self._exporter()
        with self.assertLogs(exporter.logger, level="WARNING"):
            self.assertEqual(exporter._state_usd_materials(path, ("st",), read_inputs), {})


class TestDeliver(unittest.TestCase):
    """The one step every finished FBX and GLB reaches the output folder by."""

    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="ptk_deliver_")
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)

    def _deliver(self, name, plain):
        exporter = _Exporter()
        exporter.task_manager.run = ptk.ExportRun(plain=plain)
        staged = os.path.join(self.out, "stage", name)
        os.makedirs(os.path.dirname(staged))
        with open(staged, "wb") as fh:
            fh.write(b"file")
        with mock.patch.object(ptk.MeshConvert, "drop_records", return_value=["lods"]) as drop:
            placed = exporter._deliver(staged, os.path.join(self.out, name))
        self.assertEqual(placed, os.path.join(self.out, name))
        self.assertTrue(os.path.isfile(placed))
        return [call.args for call in drop.call_args_list], staged

    def test_a_run_with_the_data_node_off_delivers_a_file_holding_no_record(self):
        calls, staged = self._deliver("a.glb", plain=True)
        self.assertEqual(calls, [(staged,)])

    def test_a_file_the_node_cannot_be_taken_out_of_is_kept_and_not_delivered(self):
        """The drop raised past the stage's own hold, so the finished file
        went with the stage, the run's only copy. 2026-12-07"""
        exporter = _Exporter()
        exporter.task_manager.run = ptk.ExportRun(plain=True)
        staged = os.path.join(self.out, "staged.glb")
        with open(staged, "wb") as fh:
            fh.write(b"glTF, cut short")
        delivered = os.path.join(self.out, "a.glb")
        with self.assertLogs(exporter.logger, level="WARNING") as logs:
            self.assertEqual(exporter._deliver(staged, delivered), staged)
        self.assertFalse(os.path.exists(delivered))
        self.assertTrue(any(staged in line for line in logs.output), logs.output)

    def test_any_other_run_delivers_the_file_as_written(self):
        self.assertEqual(self._deliver("a.fbx", plain=False)[0], [])

    def test_a_usd_package_was_written_plain_already(self):
        self.assertEqual(self._deliver("a.usdz", plain=True)[0], [])


class TestUsdRecords(unittest.TestCase):
    """The records a USD delivery states on its one ``data_export`` prim: what
    a reader applies from the carriers an FBX ships as nodes of their own."""

    def _exporter(self):
        from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase

        class _Bound(_Exporter):
            STORE = SceneStoreBase

        return _Bound()

    def test_a_write_that_ships_no_carrier_states_no_node(self):
        self.assertIsNone(self._exporter()._usd_records([]))

    def test_each_channel_is_the_scenes_own_else_the_first_modules(self):
        carriers = [
            ("|data_export", True, {"audio": '{"a": 1}', "handoff": '{"own": true}', "lods": ""}),
            ("|KIT:data_export", True, {"audio": '{"a": 2}', "lightmaps": '{"m": 1}'}),
            ("|room|data_export", True, {"lightmaps": '{"m": 2}', "shadows": '{"s": 1}'}),
        ]
        self.assertEqual(
            self._exporter()._usd_records(carriers),
            {
                "audio": '{"a": 1}',
                "handoff": '{"own": true}',
                "lightmaps": '{"m": 1}',
                "shadows": '{"s": 1}',
            },
        )

    def test_a_modules_note_never_describes_the_file(self):
        carriers = [("|KIT:data_export", True, {"handoff": '{"module": true}', "audio": '{"a": 2}'})]
        self.assertEqual(self._exporter()._usd_records(carriers), {"audio": '{"a": 2}'})

    def test_a_carrier_under_a_parent_is_a_modules_by_its_place(self):
        """A host that names every carrier alike (no namespaces) tells the
        scene's own by where it stands."""
        carriers = [
            ("data_export", False, {"audio": '{"a": 2}'}),
            ("data_export", True, {"audio": '{"a": 1}'}),
        ]
        self.assertEqual(self._exporter()._usd_records(carriers), {"audio": '{"a": 1}'})

    def test_a_channel_that_is_a_number_is_left_and_said_once(self):
        exporter = self._exporter()
        carriers = [("data_export", True, {"audio": "{}", "weight_a": 0.5, "track": 2})]
        with self.assertLogs(exporter.logger, level="WARNING") as logs:
            records = exporter._usd_records(carriers)
        self.assertEqual(records, {"audio": "{}"})
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertIn("2 numeric channel(s) of 'data_export'", logs.output[0])

    def test_what_a_usd_states_less_than_the_fbx_is_said(self):
        """Measured 2026-12-05 on a delivered course: its USD named 30 shots
        with no range (an FBX's takes are their timing; a USD holds one
        timeline). It is said at the export, and in the note's ``left_out``,
        so a reader holding the file alone is told (2026-12-06, review). The
        render effects are whole in the record, and the probe is drawn as the
        FBX's is (2026-12-07), so nothing of them is said."""
        exporter = self._exporter()
        note = HandoffRecord.block("fbx", ["animation"], left_out=["lods: kept"])
        carriers = [
            (
                "data_export",
                True,
                {
                    HandoffRecord.KEY: json.dumps(note),
                    "animation": '{"version": 3, "fps": 30.0, "shots": [{"clip": "A"}, {"clip": "B"}]}',
                    "lightmaps": '{"version": 4, "probe": {"map": "room_Probe.exr"}}',
                    "render_effects": '{"version": 3, "tracks": [], "materials": '
                    '[{"material": "led"}], "curves": [{"clip": "A", "target": "led", '
                    '"channel": "emission", "keys": [[0.0, 0.0, "linear"]]}]}',
                    "audio": "{}",
                },
            )
        ]
        with self.assertLogs(exporter.logger, level="WARNING") as logs:
            records = exporter._usd_records(carriers)
        # carried as they are
        self.assertEqual(
            sorted(records),
            sorted(["animation", "audio", "lightmaps", "render_effects", HandoffRecord.KEY]),
        )
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertIn("2 shot(s)", logs.output[0])
        self.assertIn("no take of its name", logs.output[0])
        left_out = json.loads(records[HandoffRecord.KEY])["left_out"]
        self.assertEqual(left_out[0], "lods: kept")
        self.assertEqual([line.split(":")[0] for line in left_out[1:]], ["animation"])
        for line, said in zip(left_out[1:], logs.output):
            self.assertIn(line, said)

    def test_a_nodes_curves_alone_are_no_omission(self):
        """A node's render-effect curves ride its proxy, a child of the node,
        in the layer: nothing is said of them. Added: 2026-12-06 (review)"""
        exporter = self._exporter()
        effects = '{"version": 2, "tracks": [{"node": "Door"}]}'
        with self.assertNoLogs(exporter.logger, level="WARNING"):
            exporter._usd_records([("data_export", True, {"render_effects": effects})])

    def test_each_shot_states_the_range_of_the_take_an_fbx_would_hold(self):
        """A USD holds one timeline and no takes, so its animation record
        states each shot's range, in seconds, from the takes an FBX of the
        scene splits (``FbxUtils.declared_takes``, frames); nothing is said
        when every shot has one (the user's call, 2026-12-05)."""
        exporter = self._exporter()
        carriers = [
            (
                "data_export",
                True,
                {"animation": '{"version": 3, "shots": [{"clip": "A"}, {"clip": "B"}], "fps": 30.0}'},
            )
        ]
        takes = [{"name": "A", "start": 0, "end": 30}, {"name": "B", "start": 30, "end": 75}]
        with self.assertNoLogs(exporter.logger, level="WARNING"):
            records = exporter._usd_records(carriers, takes)
        self.assertEqual(
            json.loads(records["animation"])["shots"],
            [{"clip": "A", "start": 0.0, "end": 1.0}, {"clip": "B", "start": 1.0, "end": 2.5}],
        )

    def test_a_shot_no_take_names_states_no_range_and_is_said(self):
        exporter = self._exporter()
        carriers = [
            (
                "data_export",
                True,
                {"animation": '{"version": 3, "shots": [{"clip": "A"}, {"clip": "B"}], "fps": 30.0}'},
            )
        ]
        with self.assertLogs(exporter.logger, level="WARNING") as logs:
            records = exporter._usd_records(carriers, [{"name": "A", "start": 0, "end": 30}])
        self.assertEqual(json.loads(records["animation"])["shots"][1], {"clip": "B"})
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertIn("1 shot(s)", logs.output[0])
        self.assertIn("no take of its name", logs.output[0])

    def test_a_record_with_no_rate_states_no_range_and_says_why(self):
        exporter = self._exporter()
        text = '{"version": 3, "shots": [{"clip": "A"}]}'
        with self.assertLogs(exporter.logger, level="WARNING") as logs:
            records = exporter._usd_records(
                [("data_export", True, {"animation": text})], [{"name": "A", "start": 0, "end": 30}]
            )
        self.assertEqual(json.loads(records["animation"])["shots"], [{"clip": "A"}])
        self.assertIn("states no rate", logs.output[0])

    def test_a_record_of_another_version_is_carried_as_it_is(self):
        """Ranges join the shape this release declares; a record of another
        version is no record a reader reads, so nothing is added to it."""
        exporter = self._exporter()
        text = '{"version": 2, "shots": [{"clip": "A"}], "fps": 30.0}'
        with self.assertLogs(exporter.logger, level="WARNING") as logs:
            records = exporter._usd_records(
                [("data_export", True, {"animation": text})], [{"name": "A", "start": 0, "end": 30}]
            )
        self.assertEqual(records["animation"], text)
        # Said for what it is: its take is declared, its version is the cause.
        self.assertIn("version 2", logs.output[0])
        self.assertNotIn("no take of its name", logs.output[0])

    def test_a_record_that_states_only_its_rate_is_carried_and_says_nothing(self):
        exporter = self._exporter()
        with self.assertNoLogs(exporter.logger, level="WARNING"):
            records = exporter._usd_records(
                [("data_export", True, {"animation": '{"version": 3, "fps": 24.0}'})],
                [{"name": "A", "start": 0, "end": 30}],
            )
        self.assertEqual(json.loads(records["animation"]), {"version": 3, "fps": 24.0})

    def test_the_fbxs_own_record_gains_no_range(self):
        """The ranges are a USD's alone: the carrier's text, which an FBX and a
        GLB ship, is left as it was."""
        exporter = self._exporter()
        text = '{"version": 3, "shots": [{"clip": "A"}], "fps": 30.0}'
        values = {"animation": text}
        exporter._usd_records([("data_export", True, values)], [{"name": "A", "start": 0, "end": 30}])
        self.assertEqual(values, {"animation": text})

    def test_records_a_usd_states_in_full_say_nothing(self):
        exporter = self._exporter()
        carriers = [
            (
                "data_export",
                True,
                {
                    "animation": '{"version": 3, "frame_rate": 30, "shots": []}',
                    "lightmaps": '{"version": 4, "objects": {}}',
                    "audio": "not json",
                },
            )
        ]
        with self.assertNoLogs(exporter.logger, level="WARNING"):
            exporter._usd_records(carriers)


if __name__ == "__main__":
    unittest.main(verbosity=2)

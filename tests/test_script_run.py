#!/usr/bin/python
# coding=utf-8
"""
Unit tests for pythontk script_run (run_script_to_artifact / run_script_in_place / ScriptRunResult).

Uses ``sys.executable`` as the "app" so no DCC is required: the scripts under test
are plain Python that create (or fail to create) the expected artifact.

Run with:
    python -m pytest test_script_run.py -v
    python test_script_run.py
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from conftest import find_mayapy
from pythontk.core_utils.app_launcher import AppLauncher
from pythontk.core_utils.cancel_scope import CancelScope, OperationCancelled
from pythontk.core_utils.handoff.app_handoff import AppSpec
from pythontk.core_utils.handoff.script_run import (
    ProgressRelay,
    ScriptRunner,
    ScriptRunResult,
)


class ScriptRunBase(unittest.TestCase):
    # Test-owned prefix so kept-on-failure scripts can be swept from the real
    # temp dir in tearDown without touching anyone else's script_run_* files.
    SCRIPT_PREFIX = "sr_test_script"

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="sr_test_")
        self.artifact = os.path.join(self.dir, "out.bin")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)
        pattern = os.path.join(tempfile.gettempdir(), f"{self.SCRIPT_PREFIX}_*")
        for leftover in glob.glob(pattern):
            try:
                os.remove(leftover)
            except OSError:
                pass

    def run_script(self, script, **kwargs):
        kwargs.setdefault("artifact", self.artifact)
        kwargs.setdefault("script_prefix", self.SCRIPT_PREFIX)
        return ScriptRunner.run_script_to_artifact(sys.executable, script, **kwargs)


class TestSuccess(ScriptRunBase):
    def test_returns_result_with_artifact(self):
        script = (
            "import sys\n"
            "print('converting...')\n"
            f"open({self.artifact!r}, 'wb').write(b'payload')\n"
        )
        result = self.run_script(script)
        self.assertIsInstance(result, ScriptRunResult)
        self.assertEqual(result.artifact, self.artifact)
        self.assertTrue(os.path.isfile(result.artifact))
        self.assertEqual(result.returncode, 0)
        self.assertIn("converting...", result.output)
        self.assertGreaterEqual(result.duration, 0.0)

    def test_a_warning_on_the_other_stream_is_a_line_of_its_own(self):
        """stderr began on stdout's last line where that was not ended, so a loss said
        there was lost. Added: 2026-12-23"""
        result = self.run_script(
            f"import sys\nopen({self.artifact!r}, 'wb').write(b'x')\n"
            "sys.stdout.write('half way')\nsys.stderr.write('::WARNING:: left out: a')\n"
        )
        self.assertEqual(result.warnings, ["left out: a"])

    def test_script_file_removed_on_success(self):
        script = f"open({self.artifact!r}, 'wb').write(b'x')\n"
        result = self.run_script(script)
        self.assertFalse(
            os.path.exists(result.script_path),
            "the rendered temp script must be cleaned up after a successful run",
        )

    def test_nonzero_exit_with_artifact_still_succeeds(self):
        # Success is judged by the artifact, not the exit code (DCC standalone
        # teardown is a known crasher — the artifact is the ground truth).
        script = (
            f"import os, sys\nopen({self.artifact!r}, 'wb').write(b'x')\nsys.exit(9)\n"
        )
        result = self.run_script(script)
        self.assertEqual(result.returncode, 9)
        self.assertTrue(os.path.isfile(result.artifact))

    def test_a_truncated_save_fails(self):
        """The exit code is advisory, so "the artifact exists" must mean "the save
        finished": a save template writes a sibling and renames it last
        (``ScriptRunDeliverer``'s ``__OUT_PART__``). An app that dies part way
        through its save then leaves no artifact, and the run fails; one that
        dies in teardown after the rename still succeeds. The runner's rule is
        unchanged: the contract is the template's. Added: 2026-12-09"""
        part = os.path.join(self.dir, "out.part.bin")
        dies_mid_save = (
            "import os\n"
            f"open({part!r}, 'wb').write(b'x' * 20)\n"
            "os._exit(3)\n"
            f"os.replace({part!r}, {self.artifact!r})\n"
        )
        with self.assertRaises(RuntimeError) as ctx:
            self.run_script(dies_mid_save)
        self.assertEqual(ctx.exception.returncode, 3)
        self.assertFalse(os.path.exists(self.artifact))
        dies_after = (
            "import os\n"
            f"open({part!r}, 'wb').write(b'x' * 20)\n"
            f"os.replace({part!r}, {self.artifact!r})\n"
            "os._exit(3)\n"
        )
        self.assertEqual(self.run_script(dies_after).returncode, 3)

    def test_a_part_is_cleared_before_a_run_and_after_a_failed_one(self):
        """Every script that writes an artifact writes it through its part
        (:meth:`ScriptRunner.part_path`, the one rule ``ScriptRunDeliverer``'s
        ``__OUT_PART__`` and the conversions' share) and renames it last. The
        part a run that died left is cleared before the next run, and a
        failed run leaves none beside the artifact. Added: 2026-12-09"""
        part = ScriptRunner.part_path(self.artifact)
        self.assertEqual(part, os.path.join(self.dir, "out.part.bin"))
        with open(part, "wb") as fh:
            fh.write(b"a dead run's")
        dies_mid_write = (
            "import os\n"
            f"assert not os.path.exists({part!r}), 'a dead run part kept'\n"
            f"open({part!r}, 'wb').write(b'x' * 20)\n"
            "os._exit(3)\n"
        )
        with self.assertRaises(RuntimeError) as ctx:
            self.run_script(dies_mid_write)
        self.assertEqual(ctx.exception.returncode, 3, ctx.exception.output)
        self.assertFalse(os.path.exists(part), "a failed run left its part")
        self.assertFalse(os.path.exists(self.artifact))

    def test_launch_args_shape_the_argv(self):
        # The default runs a Python interpreter off its env; a custom mapper must win.
        script = f"open({self.artifact!r}, 'wb').write(b'x')\n"
        seen = {}

        def mapper(script_path):
            seen["path"] = script_path
            return [script_path]

        self.run_script(script, launch_args=mapper)
        self.assertTrue(seen["path"].endswith(".py"))

    def test_a_stale_artifact_is_cleared_before_the_run(self):
        with open(self.artifact, "wb") as fh:
            fh.write(b"stale")
        script = (
            f"import os; assert not os.path.exists({self.artifact!r}), 'stale kept'\n"
            f"open({self.artifact!r}, 'wb').write(b'fresh')\n"
        )
        self.assertIsNotNone(self.run_script(script))


class TestWarnings(unittest.TestCase):
    """What a child warned of reaches whoever ran it. Added: 2026-12-15 (a
    conversion named the meshes it had to leave frozen in a log nobody opens)."""

    def test_the_lines_marked_as_warnings_are_the_results(self):
        output = "::INFO:: all well\n  ::WARNING:: left out: a (why)\r\nWARNING: a library's own\n::WARNING:: b"
        result = ScriptRunResult("out.fbx", 0, output, 1.0, "s.py")
        self.assertEqual(result.warnings, ["left out: a (why)", "b"])

    def test_logging_writes_the_mark(self):
        import logging

        record = logging.LogRecord("n", logging.WARNING, __file__, 1, "left %s", ("a",), None)
        line = logging.Formatter("::%(levelname)s:: %(message)s").format(record)
        self.assertEqual(ScriptRunResult("", 0, line, 0.0, "").warnings, ["left a"])


class TestWorkingDirectory(ScriptRunBase):
    """A child given no ``cwd`` inherited the caller's, so what a DCC drops
    in its working directory (``mayaDiskCache_*``) landed wherever the caller
    happened to be. It runs in a scratch folder of the run's own store now,
    removed with it; an explicit ``cwd`` still wins."""

    def _cwd_script(self):
        return f"import os\nopen({self.artifact!r}, 'w').write(os.getcwd())\n"

    def _child_cwd(self):
        with open(self.artifact) as fh:
            return os.path.normcase(os.path.realpath(fh.read()))

    def test_no_cwd_runs_the_child_in_a_scratch_folder_removed_with_the_run(self):
        from pythontk import TempArtifacts

        self.run_script(self._cwd_script())
        child = self._child_cwd()
        self.assertTrue(TempArtifacts.contains(child), child)
        self.assertNotEqual(child, os.path.normcase(os.path.realpath(os.getcwd())))
        self.assertFalse(os.path.exists(child), "the scratch cwd outlived the run")

    def test_an_explicit_cwd_wins(self):
        self.run_script(self._cwd_script(), cwd=self.dir)
        self.assertEqual(
            self._child_cwd(), os.path.normcase(os.path.realpath(self.dir))
        )


class TestFailure(ScriptRunBase):
    def test_missing_artifact_raises_with_output_tail(self):
        script = "print('MARKER-42'); raise SystemExit(1)\n"
        with self.assertRaises(RuntimeError) as ctx:
            self.run_script(script)
        self.assertIn("MARKER-42", str(ctx.exception))

    def test_empty_artifact_is_a_failure(self):
        script = f"open({self.artifact!r}, 'wb').close()\n"
        with self.assertRaises(RuntimeError):
            self.run_script(script)

    def test_traceback_from_stderr_is_captured(self):
        script = "raise ValueError('kaboom-77')\n"
        with self.assertRaises(RuntimeError) as ctx:
            self.run_script(script)
        self.assertIn("kaboom-77", str(ctx.exception))

    def test_script_file_kept_on_failure(self):
        script = "raise SystemExit(1)\n"
        kept = None
        try:
            self.run_script(script)
        except RuntimeError as e:
            kept = getattr(e, "script_path", None)
        self.assertIsNotNone(kept, "the failure must carry the kept script path")
        self.assertTrue(os.path.exists(kept), "the script must survive for debugging")
        os.remove(kept)

    def test_stale_preexisting_artifact_does_not_fake_success(self):
        # A leftover artifact from a prior run must not mask a failed script:
        # the artifact check is the success criterion, so it must be judged
        # against THIS run's output only.
        with open(self.artifact, "wb") as f:
            f.write(b"stale bytes from a previous run")
        script = "raise SystemExit(1)\n"
        with self.assertRaises(RuntimeError) as ctx:
            self.run_script(script)
        os.remove(getattr(ctx.exception, "script_path"))

    def test_timeout_kills_and_raises(self):
        script = "import time; time.sleep(60)\n"
        with self.assertRaises(subprocess.TimeoutExpired) as ctx:
            self.run_script(script, timeout=3)
        # Same debuggability contract as the RuntimeError path: the timeout
        # carries the kept script's location.
        kept = getattr(ctx.exception, "script_path", None)
        self.assertIsNotNone(kept, "TimeoutExpired must carry the kept script path")
        self.assertTrue(os.path.exists(kept))


class TestStreaming(ScriptRunBase):
    """``on_output``: a long headless run reports while it works and can be stopped.

    A blocking run used to be silent until the child exited, so a UI waiting on a
    minutes-long DCC conversion could show nothing, and the only way out was the
    timeout -- which killed a production conversion that was still working.
    """

    def _scripts_left(self):
        pattern = os.path.join(tempfile.gettempdir(), f"{self.SCRIPT_PREFIX}_*")
        return glob.glob(pattern)

    def test_lines_arrive_while_the_child_is_still_running(self):
        script = (
            "import time\n"
            "print('first', flush=True)\n"
            "time.sleep(0.6)\n"
            "print('second', flush=True)\n"
            f"open({self.artifact!r}, 'wb').write(b'x')\n"
        )
        seen = []
        result = self.run_script(script, on_output=seen.append)
        self.assertEqual(
            [line for line in seen if line is not None][:2], ["first", "second"]
        )
        # Quiet polls BETWEEN the two lines prove the first was delivered before
        # the child finished, not collected at exit.
        between = seen[seen.index("first") : seen.index("second")]
        self.assertIn(None, between)
        self.assertIn("second", result.output)

    def test_returning_false_kills_the_child_and_leaves_nothing(self):
        script = (
            "import time\n"
            "print('ready', flush=True)\n"
            "time.sleep(60)\n"
            f"open({self.artifact!r}, 'wb').write(b'x')\n"
        )
        started = time.monotonic()
        with self.assertRaises(OperationCancelled):
            self.run_script(script, on_output=lambda line: line != "ready")
        self.assertLess(time.monotonic() - started, 30, "the child was not killed")
        self.assertFalse(os.path.exists(self.artifact))
        self.assertEqual(self._scripts_left(), [])

    def test_a_cancelled_ambient_scope_stops_the_child(self):
        script = "import time\nprint('ready', flush=True)\ntime.sleep(60)\n"
        scope = CancelScope("test run")

        def on_output(line):
            if line == "ready":
                scope.cancel("test")

        with scope:
            with self.assertRaises(OperationCancelled):
                self.run_script(script, on_output=on_output)

    def test_the_timeout_still_applies_while_streaming(self):
        script = "import time\nwhile True:\n    print('tick', flush=True)\n    time.sleep(0.05)\n"
        with self.assertRaises(subprocess.TimeoutExpired) as ctx:
            self.run_script(script, timeout=2, on_output=lambda line: True)
        kept = getattr(ctx.exception, "script_path", None)
        self.assertTrue(kept and os.path.exists(kept))
        os.remove(kept)

    def test_a_failed_streamed_run_still_embeds_its_output(self):
        script = "print('MARKER-99', flush=True)\nraise SystemExit(1)\n"
        with self.assertRaises(RuntimeError) as ctx:
            self.run_script(script, on_output=lambda line: True)
        self.assertIn("MARKER-99", str(ctx.exception))
        os.remove(getattr(ctx.exception, "script_path"))

    def test_output_file_and_on_output_are_exclusive(self):
        with self.assertRaises(ValueError):
            AppLauncher.run(
                sys.executable,
                args=["-c", "pass"],
                output_file=os.path.join(self.dir, "log.txt"),
                on_output=lambda line: True,
            )

    def test_a_relay_turns_markers_into_bar_positions(self):
        script = (
            "print('::progress:: 1/2 half', flush=True)\n"
            "print('::progress:: 2/2 done', flush=True)\n"
            f"open({self.artifact!r}, 'wb').write(b'x')\n"
        )
        reports = []
        relay = ProgressRelay(
            lambda current, total, text: reports.append((current, text))
        )
        self.run_script(script, on_output=relay.reader(0, "Child"))
        self.assertIn((50, "Child: half"), reports)
        self.assertIn((100, "Child: done"), reports)


class TestNonAsciiScriptDir(unittest.TestCase):
    """The temp script lives under %TEMP%, which holds the user's name.

    mayapy.exe decodes its command line in the ANSI code page: measured on Maya
    2025, an accented letter arrived as a lone surrogate ("é" as "\\udce9") and
    each letter outside the code page as "?", so ``mayapy <script>`` for a user so
    named failed with "can't open file" and the run produced nothing. The
    script's path must reach the interpreter some other way.
    """

    WORD = "Zoë ★"  # a letter cp1252 holds, and a symbol it cannot
    PROBE = (
        "import json, os, sys\n"
        "with open(OUT, 'w', encoding='utf-8') as fh:\n"
        "    json.dump({'argv': sys.argv, 'file': __file__, 'name': __name__,\n"
        "               'path0': sys.path[0],\n"
        "               'var': os.environ.get('PYTHONTK_ARGV')}, fh)\n"
    )

    def setUp(self):
        here = os.path.dirname(os.path.abspath(__file__))
        self.dir = os.path.join(here, "temp_tests", f"sr {self.WORD} {os.getpid()}")
        os.makedirs(self.dir)
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.artifact = os.path.join(self.dir, "out.json")
        # The temp root -- where the runner writes its script.
        patcher = mock.patch.dict(os.environ, {"PYTHONTK_TEMP_ROOT": self.dir})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, exe):
        script = f"OUT = {self.artifact!r}\n" + self.PROBE
        result = ScriptRunner.run_script_to_artifact(
            exe, script, artifact=self.artifact, timeout=300
        )
        with open(self.artifact, encoding="utf-8") as fh:
            return result, json.load(fh)

    def test_no_path_reaches_the_command_line(self):
        seen = {}

        def fake_run(app, args=None, env=None, **kwargs):
            seen.update(args=list(args), env=env)
            with open(self.artifact, "w") as fh:
                fh.write("x")
            return subprocess.CompletedProcess(args, 0, "", "")

        with mock.patch.object(AppLauncher, "run", side_effect=fake_run):
            result = ScriptRunner.run_script_to_artifact(
                "mayapy", "pass", artifact=self.artifact
            )
        # Under the folder named WORD -- spelled 8.3 where the volume keeps
        # short names (the root is ANSI-safe), so ask for its long form.
        self.assertIn(self.WORD, os.path.realpath(result.script_path))
        self.assertTrue(all(arg.isascii() for arg in seen["args"]), seen["args"])
        carried = json.loads(seen["env"][AppLauncher.PYTHON_ARGV_VAR])
        self.assertEqual(carried, [result.script_path])

    def test_the_script_runs_as_python_script_py_would(self):
        result, seen = self._run(sys.executable)
        self.assertEqual(seen["argv"], [result.script_path])
        self.assertEqual(seen["file"], result.script_path)
        self.assertEqual(seen["name"], "__main__")
        self.assertEqual(seen["path0"], os.path.dirname(result.script_path))
        # Consumed before the script runs: nothing it spawns inherits it.
        self.assertIsNone(seen["var"])

    @unittest.skipUnless(find_mayapy(), "mayapy.exe not installed")
    def test_mayapy_runs_a_script_under_a_non_ascii_temp(self):
        """The measured failure itself, through a real mayapy."""
        result, seen = self._run(find_mayapy())
        self.assertEqual(seen["file"], result.script_path)
        self.assertEqual(seen["argv"], [result.script_path])

    @unittest.skipUnless(find_mayapy(), "mayapy.exe not installed")
    def test_maya_saves_a_scene_under_a_temp_its_code_page_cannot_hold(self):
        """Maya itself opens and saves through the ANSI code page. With TEMP under
        a Cyrillic name (cp1252 cannot hold it) it read TEMP as "???", put its own
        temp files in the CURRENT directory, and ``cmds.file`` save said "An
        invalid path was specified". The child gets its TEMP, and the template the
        path it saves to, in 8.3 form."""
        import glob

        import pythontk
        from pythontk.core_utils.handoff.script_template import ScriptTemplate

        if (AppLauncher._short_name(self.dir) or "") == self.dir:
            self.skipTest("no 8.3 short names on this volume")
        artifact = os.path.join(self.dir, "cube.ma")
        report = os.path.join(self.dir, "report.json")
        root = os.path.dirname(os.path.dirname(os.path.abspath(pythontk.__file__)))
        script = (
            "import json, os, sys\n"
            "import maya.standalone\n"
            "maya.standalone.initialize(name='python')\n"
            "import maya.cmds as cmds\n"
            "cmds.polyCube(name='A5Cube')\n"
            f"cmds.file(rename=r'{ScriptTemplate.child_path(artifact)}')\n"
            "cmds.file(save=True, type='mayaAscii', force=True)\n"
            f"json.dump(cmds.internalVar(userTmpDir=True), open({report!r}, 'w'))\n"
            # Not os._exit: it runs Maya's faulting DLL detach, which files a
            # crash dump and an untitled[Recovered-...].ma into the child's TEMP.
            f"sys.path.insert(0, {root!r})\n"
            "from pythontk.core_utils.process_exit import ProcessExit\n"
            "ProcessExit.hard_exit(0)\n"
        )
        env = dict(os.environ, TEMP=self.dir, TMP=self.dir, MAYA_SKIP_USERSETUP_PY="1")
        ScriptRunner.run_script_to_artifact(
            find_mayapy(), script, artifact=artifact, env=env, timeout=600
        )
        with open(artifact, encoding="utf-8", errors="replace") as fh:
            self.assertIn("A5Cube", fh.read())
        with open(report, encoding="utf-8") as fh:
            maya_temp = json.load(fh)
        self.assertTrue(os.path.samefile(maya_temp, self.dir), ascii(maya_temp))
        # The child's TEMP holds no crash-save: no recovered scene, no crash log.
        crashed = glob.glob(os.path.join(self.dir, "*[[]Recovered-*"))
        crashed += glob.glob(os.path.join(self.dir, "MayaCrashLog*"))
        self.assertEqual(crashed, [])


class TestProgressRelay(unittest.TestCase):
    def test_marker_round_trip(self):
        line = ProgressRelay.line(3, 7, "Baking animation")
        self.assertEqual(line, "::progress:: 3/7 Baking animation")
        self.assertEqual(ProgressRelay.parse(line), (3, 7, "Baking animation"))

    def test_ordinary_output_is_not_a_marker(self):
        self.assertIsNone(ProgressRelay.parse("Warning: something"))
        self.assertIsNone(ProgressRelay.parse(None))
        self.assertIsNone(ProgressRelay.parse("::progress:: x/y text"))
        # A host that prefixes its console lines still delivers the marker.
        self.assertEqual(ProgressRelay.parse("# ::progress:: 1/2"), (1, 2, ""))

    def test_stages_share_one_bar_and_it_never_moves_back(self):
        calls = []
        relay = ProgressRelay(lambda c, t, m: calls.append((c, t, m)), stages=2)
        relay.reader(1, "Blender")("::progress:: 1/2 Importing")
        self.assertEqual(calls[-1], (75, 100, "Blender: Importing"))
        relay.report(0, 1, 1, "late")
        self.assertEqual(calls[-1][0], 75)
        self.assertEqual(relay.value, 75)

    def test_quiet_output_becomes_throttled_keep_alive_ticks(self):
        calls = []
        relay = ProgressRelay(lambda c, t, m: calls.append(c), throttle=60)
        reader = relay.reader(0)
        reader(None)
        reader("plain output")
        reader(None)
        self.assertEqual(calls, [None])

    def test_a_false_receiver_cancels(self):
        relay = ProgressRelay(lambda c, t, m: False)
        self.assertFalse(relay.report(0, 1, 2, "x"))
        self.assertFalse(relay.reader(0)("::progress:: 1/2 x"))

    def test_no_receiver_always_continues(self):
        relay = ProgressRelay()
        self.assertTrue(relay.report(0, 1, 2))
        self.assertTrue(relay.tick())


class TestLoggedWarnings(unittest.TestCase):
    """What a child warned of, for whoever asked for the run."""

    def said(self, output):
        return ScriptRunResult(artifact="a", returncode=0, output=output, duration=0.0, script_path="s").warnings

    def test_the_toolkits_own_logger_is_heard(self):
        """As its handler writes it, not as this test spells it."""
        import io
        import logging

        import pythontk as ptk

        class Engine(ptk.LoggingMixin):
            pass

        stream = io.StringIO()
        handler = next(h for h in Engine.logger.handlers if isinstance(h, logging.StreamHandler))
        handler.setStream(stream)
        Engine.logger.setLevel("INFO")
        Engine.logger.info("Read 3 objects")
        Engine.logger.warning("a bevel was applied")
        Engine.logger.error("a texture is missing")
        self.assertIn("Read 3 objects", stream.getvalue())
        self.assertEqual(self.said(stream.getvalue()), ["a bevel was applied", "a texture is missing"])

    def test_a_marked_line_and_a_loggers_are_one_list_in_order(self):
        output = "::WARNING:: first\n[WARNING] pkg.mod.Class: second\nWarning: Blender's own\n::INFO:: no\n[WARNING] pkg.mod.Class: second\n"
        self.assertEqual(self.said(output), ["first", "second"])


class TestFailureSummary(ScriptRunBase):
    """A failed run names its cause in ONE line (``summary``) beside the full
    tail its message keeps for the log.

    REGRESSION (2026-10-09): a KTX2 .glb pulled into Maya put the whole 1 200
    character output tail -- traceback, temp paths, the importer's refusal three
    times over -- into the panel's message box.
    """

    BLENDER_OUTPUT = (
        "::progress:: 0/5 Opening the scene\n"
        "Error: Extension KHR_texture_basisu is not available on this addon version\n"
        "Blender 5.1.2\n"
        "Traceback (most recent call last):\n"
        '  File "x.py", line 3, in <module>\n'
        "RuntimeError: Extension KHR_texture_basisu is not available on this addon version\n"
        "Blender quit\n"
    )

    def test_the_traceback_line_is_the_summary(self):
        self.assertEqual(
            ScriptRunner.failure_summary(self.BLENDER_OUTPUT),
            "Extension KHR_texture_basisu is not available on this addon version",
        )

    def test_an_app_report_line_stands_in_without_a_traceback(self):
        self.assertEqual(
            ScriptRunner.failure_summary("# Error: no such node\nmayapy exit\n"),
            "no such node",
        )
        self.assertIsNone(ScriptRunner.failure_summary("nothing went wrong\n"))

    def test_a_long_line_is_clipped_for_a_message_box(self):
        summary = ScriptRunner.failure_summary("ValueError: " + "x" * 2000)
        self.assertLessEqual(len(summary), 300)
        self.assertTrue(summary.endswith("..."))

    def test_a_failed_run_carries_it(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.run_script("print('noise'); raise ValueError('summary-17')\n")
        self.assertEqual(ctx.exception.summary, "summary-17")
        self.assertIn("noise", str(ctx.exception))  # the log keeps the tail

    def test_a_readable_failure_is_one_line_and_the_log_has_the_rest(self):
        log = mock.Mock()
        with self.assertRaises(RuntimeError) as ctx:
            with ScriptRunner.readable_failure("Maya could not convert a.ma", log):
                self.run_script("print('noise'); raise OSError(28, 'No space left')\n")
        error = ctx.exception
        self.assertEqual(
            str(error), "Maya could not convert a.ma: [Errno 28] No space left"
        )
        self.assertIn("noise", log.warning.call_args.args[0])
        self.assertIn("noise", error.output)
        self.assertTrue(os.path.isfile(error.script_path))
        self.assertEqual(error.summary, "[Errno 28] No space left")

    def test_a_readable_failure_without_an_error_line_points_at_the_log(self):
        with self.assertRaises(RuntimeError) as ctx:
            with ScriptRunner.readable_failure("lead", mock.Mock()):
                self.run_script("import sys; sys.exit(7)\n")
        self.assertEqual(str(ctx.exception), "lead: exit code 7; its output is in the log")

    def test_an_error_that_is_not_the_runners_passes_as_raised(self):
        raised = RuntimeError("not the runner's")
        with self.assertRaises(RuntimeError) as ctx:
            with ScriptRunner.readable_failure("lead", mock.Mock()):
                raise raised
        self.assertIs(ctx.exception, raised)


class TestInPlace(unittest.TestCase):
    """A script that edits the file it is given (``run_script_in_place``): the file
    stands before the run, so the run is judged by its having changed, and by the exit
    code. Added: 2026-12-23 (two bridges to an app that saves over its file each wrote it)."""

    APP = AppSpec(name="Editor", app_names=(), not_found_msg="Editor not found. Install it.")

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="sr_place_")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.target = os.path.join(self.dir, "mesh.fbx")
        with open(self.target, "wb") as fh:
            fh.write(b"as exported")

    def script(self, text):
        path = os.path.join(self.dir, "edit.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def run_in_place(self, text, exe=sys.executable, **kwargs):
        kwargs.setdefault("launch_args", lambda script: [script])
        return ScriptRunner.run_script_in_place(
            exe, self.script(text), target=self.target, app=self.APP, **kwargs
        )

    def failure(self, text="pass\n", **kwargs):
        with self.assertRaises(RuntimeError) as caught:
            self.run_in_place(text, **kwargs)
        return caught.exception

    def timed_out(self, hides, **kwargs):
        """What a run that never ended says, and whether it was asked to hide."""
        asked = []

        def run(exe, args=None, timeout=None, hidden=False, **_):
            asked.append(hidden)
            raise subprocess.TimeoutExpired(exe, timeout)

        with mock.patch.object(AppLauncher, "run", staticmethod(run)), mock.patch.object(
            AppLauncher, "can_hide", staticmethod(lambda: hides)
        ):
            error = self.failure(timeout=5, show_with="tick Show", **kwargs)
        return str(error), asked

    def test_an_edited_file_is_the_result(self):
        result = self.run_in_place(f"print('packed')\nopen({self.target!r}, 'ab').write(b' and edited')\n")
        self.assertEqual((result.artifact, result.returncode), (self.target, 0))
        self.assertIn("packed", result.output)
        self.assertTrue(os.path.isfile(result.script_path), "the script is the caller's: kept")

    def test_a_file_left_as_it_was_is_a_failure(self):
        """An app that ends well without its save would hand back the caller's own export."""
        error = self.failure("print('no save')\n", known={0: "It prints no diagnostics.", 1: "not this one"})
        self.assertIn("never wrote", str(error))
        self.assertIn(self.target, str(error))
        self.assertIn(error.script_path, str(error))
        self.assertIn("It prints no diagnostics.", str(error))
        self.assertNotIn("not this one", str(error))
        self.assertNotIn("no longer", str(error))
        self.assertEqual((error.returncode, error.output.strip()), (0, "no save"))

    def test_a_script_replaced_during_the_run_is_said(self):
        error = self.failure("open(__file__, 'w').write('another run wrote this')\n")
        self.assertIn("no longer matches", str(error))

    def test_an_exit_code_is_a_failure_though_the_file_changed(self):
        """The file stood before the run, so a save cut short looks like an edit."""
        error = self.failure(
            f"import sys\nopen({self.target!r}, 'wb').write(b'half')\nprint('Error: disk full')\nsys.exit(3)\n",
            known={3: "It ran out of room.", 0: "not this one"},
        )
        self.assertIn("0x00000003", str(error))
        self.assertIn("It ran out of room.", str(error))
        self.assertIn("disk full", str(error))
        self.assertNotIn("not this one", str(error))
        self.assertEqual((error.returncode, error.summary), (3, "disk full"))

    def test_a_crash_code_reads_as_windows_prints_it(self):
        crashed = subprocess.CompletedProcess(args=["x"], returncode=-1073741571, stdout="", stderr=None)
        with mock.patch.object(AppLauncher, "run", staticmethod(lambda *a, **k: crashed)):
            error = self.failure(known={0xC00000FD: "It ran out of stack."})
        self.assertIn("0xC00000FD", str(error))
        self.assertIn("It ran out of stack.", str(error))
        self.assertIn("printed nothing", str(error))

    def test_a_file_the_app_removed_is_a_failure(self):
        known = {None: "Raise its limit.", 0: "It stopped before its save."}
        error = self.failure(f"import os\nos.remove({self.target!r})\n", known=known)
        self.assertIn("is gone", str(error))
        self.assertNotIn("Raise its limit.", str(error), "it ended: no timeout's advice")
        self.assertNotIn("before its save", str(error), "nor what is known of a file left as it was")
        self.assertEqual(error.returncode, 0)

    def test_a_timeout_names_what_may_have_waited_unseen(self):
        """Only where it was hidden: on a platform that cannot hide, it showed."""
        known = {None: "Raise its limit for a dense mesh."}
        for hidden, hides, unseen in ((True, True, True), (False, True, False), (True, False, False)):
            message, asked = self.timed_out(hides, hidden=hidden, known=known)
            self.assertEqual(asked, [hidden])
            self.assertIn("did not exit within 5s", message)
            self.assertIn("Raise its limit", message)
            self.assertEqual("tick Show" in message, unseen, (hidden, hides))
            self.assertEqual("hidden" in message, unseen, (hidden, hides))

    def test_a_readable_failure_says_what_went_wrong_though_the_app_did_not(self):
        """An app that prints nothing leaves the message's first line: a timeout read
        "exit code None; its output is in the log". Added: 2026-12-23"""

        def ended(exe, timeout=None, **_):
            raise subprocess.TimeoutExpired(exe, timeout)

        def idle(exe, **_):
            return subprocess.CompletedProcess(args=[exe], returncode=0, stdout="", stderr="")

        for run, reason in (
            (ended, "Editor did not exit within 5s -- killed."),
            (idle, f"Editor exited cleanly but never wrote {self.target}."),
        ):
            with mock.patch.object(AppLauncher, "run", staticmethod(run)), self.assertRaises(RuntimeError) as ctx:
                with ScriptRunner.readable_failure("Nothing packed", mock.Mock()):
                    self.run_in_place("pass\n", timeout=5, known={0: "A second line."})
            self.assertEqual((str(ctx.exception), ctx.exception.summary), (f"Nothing packed: {reason}", reason))

    def test_what_it_says_on_its_two_streams_is_read_line_by_line(self):
        """The last line of one, unended, ran into the first of the other. Added: 2026-12-23"""
        error = self.failure("import sys\nsys.stdout.write('half way')\nsys.stderr.write('Error: disk full')\nsys.exit(3)\n")
        self.assertEqual((error.output.split("\n"), error.summary), (["half way", "Error: disk full"], "disk full"))

    def test_a_cancel_is_said_and_passes_as_raised(self):
        def run(exe, args=None, **_):
            CancelScope.check()  # the checkpoint a hidden run polls
            raise AssertionError("the run never reached its checkpoint")

        scope = CancelScope("Editor")
        scope.cancel("escape")
        with mock.patch.object(AppLauncher, "run", staticmethod(run)), scope.activate():
            with self.assertLogs("pythontk.core_utils.handoff.script_run", "WARNING") as logs:
                with self.assertRaises(OperationCancelled):
                    self.run_in_place("pass\n")
        self.assertIn("canceled", logs.output[0])

    def test_no_app_is_said_as_the_app_says_it(self):
        self.assertEqual(str(self.failure(exe=None)), "Editor not found. Install it.")
        self.assertIn("not runnable", str(self.failure(exe=os.path.join(self.dir, "gone.exe"))))


class TestRootExport(unittest.TestCase):
    def test_registered_on_package_root(self):
        import pythontk as ptk

        self.assertTrue(hasattr(ptk, "ScriptRunner"))
        self.assertTrue(callable(ptk.ScriptRunner.run_script_to_artifact))
        self.assertTrue(hasattr(ptk, "ScriptRunResult"))
        self.assertIs(ptk.ProgressRelay, ProgressRelay)

    def test_the_in_place_judge_is_a_moved_name(self):
        """``REWRITTEN`` was the judge of an in-place round trip, which has a
        runner of its own again. Added: 2026-12-04"""
        import pythontk
        from pythontk.core_utils.handoff import script_run

        self.assertFalse(hasattr(script_run, "REWRITTEN"))
        self.assertEqual(
            pythontk.MOVED_NAMES["REWRITTEN"],
            (
                "pythontk.ScriptRunner.run_script_in_place (a file the run edits and saves over)",
                "0.29.0",
            ),
        )


    def test_the_created_judge_is_a_moved_name(self):
        """``CREATED`` named the one judge the runner has left (a run is judged
        by the file it creates), so nothing reads it: the row names the runner.
        Added: 2026-12-04"""
        import pythontk
        from pythontk.core_utils.handoff import script_run

        self.assertFalse(hasattr(script_run, "CREATED"))
        self.assertEqual(
            pythontk.MOVED_NAMES["CREATED"],
            (
                "pythontk.ScriptRunner.run_script_to_artifact (a file the run creates)",
                "0.29.0",
            ),
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)

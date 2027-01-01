# !/usr/bin/python
# coding=utf-8
"""Run a script in an external app, block until it exits, and collect an artifact.

The synchronous counterpart of :class:`pythontk.ScriptLaunchDeliverer` (which renders
a script and launches a *detached* app). Here the caller needs the result: write the
script, run the app attached via :meth:`pythontk.AppLauncher.run`, and judge success
by the **artifact** — the exit code is advisory only, because DCC standalone
interpreters (mayapy et al.) are known to crash in teardown *after* the real work
succeeded. Where the script edits the very file it was given, that file having changed
is the evidence, and the exit code counts too. Qt-free and DCC-free; the app-specific
knowledge (which exe, which template) stays with the caller.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from pythontk.core_utils.app_launcher import AppLauncher
from pythontk.core_utils.cancel_scope import CancelScope, OperationCancelled
from pythontk.core_utils.handoff.remote_app import RemoteApp
from pythontk.core_utils.logging_mixin.logger_ext import LoggerExt

if TYPE_CHECKING:
    from pythontk.core_utils.handoff.app_handoff import AppSpec

logger = logging.getLogger(__name__)

# Output tail size embedded in failure messages — enough for a DCC traceback,
# small enough to keep exceptions readable.
_TAIL_CHARS = 4000

# The final line of a Python traceback (``RuntimeError: ...``) and an app's own
# report line (Blender / Maya print ``Error: ...``; Maya's Script Editor ``# Error:``).
_EXCEPTION_LINE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception)(?::\s*(.*))?$")
_REPORT_LINE = re.compile(r"^#?\s*Error:\s*(.+)$")
# A summary is read in a message box: one line, never a wall of it.
_SUMMARY_CHARS = 300


class _ScriptRunnerInternal(object):
    """Internal helpers for ScriptRunner."""

    @staticmethod
    def _tail(text: str) -> str:
        return text[-_TAIL_CHARS:] if len(text) > _TAIL_CHARS else text

    @staticmethod
    def _clear(*paths: str) -> None:
        """Remove each of *paths* that exists; one that cannot go is left."""
        for path in paths:
            try:
                os.remove(path)
            except OSError:
                pass

    @staticmethod
    def _output(proc: "subprocess.CompletedProcess[str]") -> str:
        """What the child said on its two streams, neither starting on the other's last
        line: the output is read a line at a time."""
        return "\n".join(filter(None, (proc.stdout, proc.stderr)))

    @staticmethod
    def _stamp(path: str) -> Optional[Tuple[float, int]]:
        """What a save moves of *path*: when it was written, and its size; ``None``
        where there is no such file."""
        try:
            stat = os.stat(path)
        except OSError:
            return None
        return stat.st_mtime, stat.st_size

    @staticmethod
    def _launch(app_exe, script_path: str, args: Sequence[str], artifact: str, **options) -> "subprocess.CompletedProcess[str]":
        """The app run on its *args* to its end: here, or where *app_exe* says it is
        (:class:`~pythontk.RemoteApp`)."""
        if isinstance(app_exe, RemoteApp):
            theirs = {key: options[key] for key in ("timeout", "env", "on_output") if key in options}
            return app_exe.run_script(script_path, args, artifact=artifact, **theirs)
        return AppLauncher.run(app_exe, args=args, **options)

    @staticmethod
    def _failed(
        message: str, script_path: str, output: str = "", returncode: Optional[int] = None
    ) -> RuntimeError:
        """The error of a run that failed: *message*, for the log, and what a caller
        reads of it (``summary`` is one line, for a person)."""
        error = RuntimeError(message)
        error.script_path = script_path
        error.output = output
        error.returncode = returncode
        error.summary = ScriptRunner.failure_summary(output)
        return error


class ScriptRunner(_ScriptRunnerInternal):
    """Run a script in an external app, block, and collect its artifact.

    The synchronous counterpart to :class:`~pythontk.ScriptLaunchDeliverer`,
    which renders a script and launches a *detached* app: here the caller
    needs the result, so the app is waited on and its output returned.
    """

    @staticmethod
    def failure_summary(output: str) -> Optional[str]:
        """The child's own last word on why it failed, as one line -- or ``None``.

        The final line of the last Python traceback in *output* (its message, the
        exception class dropped when it has one), else the last ``Error:`` report
        line an app printed, clipped to a message box's length. What a person
        is shown in place of the whole output tail the failure message carries
        (:attr:`RuntimeError.summary` on a failed
        :meth:`ScriptRunner.run_script_to_artifact`).

        Parameters:
            output: The child's combined stdout and stderr.

        Returns:
            One line of at most 300 characters, or ``None`` when *output*
            holds no error line.

        Example:
            failure_summary("...\\nRuntimeError: no importer\\n") --> 'no importer'
        """
        found = None
        for line in reversed((output or "").splitlines()):
            line = line.strip()
            match = _EXCEPTION_LINE.match(line)
            if match:
                found = (match.group(1) or line).strip() or line
                break
            if found is None:
                match = _REPORT_LINE.match(line)
                if match:
                    found = match.group(1).strip()
        if found and len(found) > _SUMMARY_CHARS:
            found = found[: _SUMMARY_CHARS - 3].rstrip() + "..."
        return found

    @staticmethod
    @contextlib.contextmanager
    def readable_failure(lead: str, log: logging.Logger) -> Iterator[None]:
        """Around a run whose error a person is shown: a failed one raises
        ``"<lead>: <reason>"``, one line, its full message going to *log*.

        The message :meth:`run_script_to_artifact` raises carries the child's
        output tail: right for a log, and thousands of characters of traceback
        in the message box a panel shows it in.

        Parameters:
            lead: What could not be done, e.g. ``"Maya could not convert a.ma"``.
            log: Where the full message goes, as a warning.

        Raises:
            RuntimeError: The one line, from the runner's error, whose
                ``script_path``, ``output``, ``returncode`` and ``summary`` it
                carries. Any error that is not the runner's passes as raised.
        """
        try:
            yield
        except RuntimeError as error:
            if not hasattr(error, "output"):
                raise
            log.warning(str(error))
            reason = error.summary or (
                f"exit code {error.returncode}; its output is in the log"
            )
            concise = RuntimeError(f"{lead}: {reason}")
            for name in ("script_path", "output", "returncode", "summary"):
                setattr(concise, name, getattr(error, name))
            raise concise from error

    @staticmethod
    def part_path(artifact: str) -> str:
        """Where a script writes *artifact* before it renames it there, its
        last step: a sibling with the SAME extension (an exporter, a save,
        branches on it), ``out.fbx`` -> ``out.part.fbx``.

        A run is judged by its artifact (the exit code is advisory), so the
        artifact must exist only once it is whole: an app that dies part way
        through writing it leaves this file and no artifact, and the run fails.
        Every template that writes an artifact is handed this path
        (``__OUT_PART__``; ``ScriptRunDeliverer``'s save templates, the bridges'
        conversions); :meth:`run_script_to_artifact` clears it before a run and
        after a failed one.

        Example:
            part_path("C:/cache/out.fbx") --> 'C:/cache/out.part.fbx'
        """
        root, suffix = os.path.splitext(str(artifact))
        return f"{root}.part{suffix}"

    @staticmethod
    def run_script_to_artifact(
        app_exe: Union[str, RemoteApp],
        script_text: str,
        *,
        artifact: str,
        launch_args: Optional[Callable[[str], Sequence[str]]] = None,
        timeout: Optional[float] = 600,
        script_suffix: str = ".py",
        script_prefix: str = "script_run",
        cwd: Optional[str] = None,
        env: Optional[dict] = None,
        on_output: Optional[Callable[[Optional[str]], Optional[bool]]] = None,
    ) -> ScriptRunResult:
        """Run *script_text* in *app_exe*, wait, and return the verified *artifact*.

        Parameters:
            app_exe: Executable to run (name or path; resolved by ``AppLauncher``), or an
                application on another machine (:class:`~pythontk.RemoteApp`), which says
                what of this one the script reads: it runs there, and what it made comes
                home before the artifact is judged.
            script_text: The (already rendered) script body to execute.
            artifact: Path the script is expected to produce. A stale one is cleared
                first, and success is "exists, non-empty" -- so a script writes it
                through its part (:meth:`part_path`) and renames that last, and an
                app that dies part way leaves no artifact; the part is cleared
                before the run and after a failed one.
            launch_args: Maps the written script's path to the app's argv (e.g.
                ``["--background", "--python", script_path]`` for Blender). Default: the
                app is a Python interpreter (``mayapy``) and runs the script as
                ``python script.py`` would, but with the path carried in the child's
                environment (:meth:`pythontk.AppLauncher.python_args_via_env`), never on
                its command line: mayapy decodes that in the ANSI code page, and the
                script lives under %TEMP%, which holds the user's name.
            timeout: Max seconds before the child is killed (``subprocess.TimeoutExpired``
                propagates with ``script_path`` attached, script kept). ``None`` = no limit.
            script_suffix / script_prefix: Naming for the temp script file.
            cwd / env: Forwarded to the child process. Either way the child's env also
                carries the script path in :attr:`pythontk.AppLauncher.PYTHON_ARGV_VAR`,
                for an app whose *launch_args* must not name it. With no *cwd* the
                child runs in a scratch folder of the run's own temp store, removed
                with the script on success (kept with it on failure), never the
                caller's working directory, where a DCC's droppings
                (``mayaDiskCache_*``) would land: name *artifact* and any path the
                script reads absolutely.
            on_output: Stream the child's output while it runs instead of only
                collecting it at exit (:meth:`pythontk.AppLauncher.run`): called with
                each line as it arrives and with ``None`` on quiet ticks; return
                ``False`` to stop the run. :meth:`ProgressRelay.reader` builds one that
                turns a template's ``::progress::`` markers into a progress bar. A
                stopped run removes its script and any partial artifact -- the
                caller asked for it to end, so nothing is kept for debugging.

        Returns:
            ScriptRunResult: on success (the temp script is removed).

        Raises:
            RuntimeError: when the artifact is missing or empty -- the message embeds
                the exit code and output tail, and the exception carries
                ``script_path`` (the script is kept for debugging), ``output``,
                ``returncode`` and ``summary`` (the child's own error line,
                :meth:`failure_summary`; ``None`` when it printed none).
            FileNotFoundError / subprocess.TimeoutExpired: from the launch itself.
            pythontk.OperationCancelled: when *on_output* returned ``False`` (or an
                ambient :class:`pythontk.CancelScope` was canceled).
        """
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        # A leftover artifact from a prior run would fake success -- the existence
        # check below must judge THIS run's output only.
        if os.path.exists(artifact):
            os.remove(artifact)
        # A part a run that died left: the script must start clean (part_path).
        part = ScriptRunner.part_path(artifact)
        _ScriptRunnerInternal._clear(part)

        tmp = TempArtifacts(script_prefix, policy="scoped")
        script_path = tmp.path(extension=script_suffix)
        if cwd is None:
            cwd = tmp.dir_path()
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(script_text)

        shim_args, env = AppLauncher.python_args_via_env([script_path], env)
        if isinstance(app_exe, RemoteApp):  # its path there is no user's %TEMP%: an interpreter is handed it as it is
            shim_args = [script_path]
        args = list(launch_args(script_path)) if launch_args else shim_args
        start = time.time()
        # hide_window: the child's output is captured — a console window (which
        # Windows would otherwise pop for a console-subsystem exe like mayapy when
        # the parent is a GUI app) serves nothing.
        try:
            proc = _ScriptRunnerInternal._launch(
                app_exe,
                script_path,
                args,
                artifact,
                cwd=cwd,
                timeout=timeout,
                env=env,
                hide_window=True,
                on_output=on_output,
            )
        except subprocess.TimeoutExpired as error:
            # Same debuggability contract as the missing-artifact RuntimeError: the
            # script is kept, and the exception says where. A part is no artifact.
            _ScriptRunnerInternal._clear(part)
            error.script_path = script_path
            raise
        except OperationCancelled:
            tmp.cleanup()
            _ScriptRunnerInternal._clear(artifact, part)
            raise
        duration = time.time() - start
        output = _ScriptRunnerInternal._output(proc)

        if not (os.path.isfile(artifact) and os.path.getsize(artifact) > 0):
            _ScriptRunnerInternal._clear(part)  # what a death mid-write left
            # The script is kept: scoped cleanup is skipped on failure.
            raise _ScriptRunnerInternal._failed(
                f"{os.path.basename(str(app_exe))} did not produce the expected "
                f"artifact {artifact} (exit code {proc.returncode}, {duration:.1f}s). "
                f"Script kept at {script_path}. Output tail:\n{_ScriptRunnerInternal._tail(output)}",
                script_path,
                output,
                proc.returncode,
            )

        if proc.returncode != 0:
            logger.warning(
                f"Artifact produced but exit code was {proc.returncode} "
                "(tolerated: DCC teardown crashes are known)."
            )
        tmp.cleanup()
        return ScriptRunResult(
            artifact=artifact,
            returncode=proc.returncode,
            output=output,
            duration=duration,
            script_path=script_path,
        )

    @staticmethod
    def run_script_in_place(
        app_exe: Optional[str],
        script_path: str,
        *,
        target: str,
        app: "AppSpec",
        launch_args: Callable[[str], Sequence[str]],
        timeout: Optional[float] = 600,
        hidden: bool = False,
        show_with: str = "",
        known: Optional[Mapping[Optional[int], str]] = None,
        log: logging.Logger = logger,
    ) -> ScriptRunResult:
        """Run a script that edits *target* where it stands, wait, and verify that it did.

        For an app that opens the file it is handed, edits it and saves over it. The file
        stands before the run, so its being there says nothing: it must have changed (an
        app that ends well short of its save would hand the caller back its own export),
        and the exit code must be 0 (a save cut short has changed it too). *target* and
        the script are the caller's: neither is cleared, before or after.

        Parameters:
            app_exe: Executable to run; ``None`` (not found) is refused in the words of *app*.
            script_path: The script on disk, compared after the run with what it held
                before: an app may read its script again while it runs, and another run
                writing the same file is then why it never saved.
            target: The file the script edits.
            app: The app, by its name and its not-found message.
            launch_args: Maps the script's path to the app's argv. The path is spelled for an
                app that reads its command line in the ANSI code page
                (:meth:`pythontk.AppLauncher.ansi_safe_path`).
            timeout: Max seconds before the app is killed. ``None`` = no limit.
            hidden: Run an app that has no headless mode where no one sees it
                (:meth:`pythontk.AppLauncher.run`), an active
                :class:`pythontk.CancelScope` ending it.
            show_with: How a person shows the window, said when a hidden run times out: a
                dialog it opened waited unseen.
            known: What is known of how a run of this app ends badly, by exit code: said
                with a failure of that code. ``0`` is a run that left *target* as it was,
                ``None`` one that timed out.
            log: Where the run is said, and at debug level its script and output.

        Returns:
            ScriptRunResult: *target* is its ``artifact``.

        Raises:
            RuntimeError: The app is missing, timed out, exited with a code, or left
                *target* as it was. From a run that started, it carries ``script_path``,
                ``output``, ``returncode`` (``None``: timed out) and ``summary``, as
                :meth:`run_script_to_artifact`'s does; with no error line in the output, the
                summary is the message's first line.
            pythontk.OperationCancelled: The ambient scope was canceled; said, and passed on.
        """
        if not app_exe:
            raise RuntimeError(app.not_found_message)
        internal, known = _ScriptRunnerInternal, known or {}
        script_path, target = os.path.normpath(script_path), os.path.normpath(target)
        script = Path(script_path).read_text(encoding="utf-8")
        before = internal._stamp(target)
        if before is None:
            log.warning(f"{target} does not exist before {app.name} runs.")
        hides = hidden and AppLauncher.can_hide()
        log.info(
            f"Running {app.name}{' hidden' if hides else ''} with script "
            f"{LoggerExt._log_link(script_path, 'open', path=script_path)}"
            f"{' -- hold Esc to cancel' if hides and CancelScope.current() else ''}"
        )
        log.debug(f"Script:\n{script}")

        def failed(why: str, hint: Optional[str], output: str = "", code: Optional[int] = None) -> RuntimeError:
            said = [why, hint, f"Script: {script_path}"]
            if output.strip():
                said.append(f"Output tail:\n{internal._tail(output).rstrip()}")
            elif code:
                said.append(f"{app.name} printed nothing: run the script in it by hand to see the line that fails.")
            error = internal._failed("\n".join(filter(None, said)), script_path, output, code)
            error.summary = error.summary or why.splitlines()[0]
            return error

        start = time.time()
        try:
            proc = AppLauncher.run(
                app_exe,
                args=list(launch_args(AppLauncher.ansi_safe_path(script_path))),
                timeout=timeout,
                hidden=hidden,
            )
        except OperationCancelled:
            log.warning(f"{app.name} canceled: the run was ended before it saved, so nothing changed.")
            raise
        except subprocess.TimeoutExpired as error:
            see = f" ({show_with})" if show_with else ""
            unseen = f" It ran hidden: a dialog it may have opened waited unseen{see}." if hides else ""
            raise failed(f"{app.name} did not exit within {timeout}s -- killed.{unseen}", known.get(None)) from error
        except FileNotFoundError as error:
            raise RuntimeError(f"{app.name} executable not runnable: {error}") from error

        output = internal._output(proc)
        code = proc.returncode & 0xFFFFFFFF  # as Windows prints a crash
        log.debug(f"{app.name} return code: {proc.returncode}\n{output}")
        after = internal._stamp(target)
        if code:
            raise failed(f"{app.name} exited with code 0x{code:08X} ({app_exe}).", known.get(code), output, code)
        if after is None:
            raise failed(f"{app.name} exited cleanly, but {target} is gone.", None, output, code)
        if after == before:
            why = f"{app.name} exited cleanly but never wrote {target}."
            try:
                now = Path(script_path).read_text(encoding="utf-8")
            except OSError as error:
                why += f"\nThe script is no longer readable: {error}"
            else:
                if now != script:
                    why += (
                        "\nThe script on disk no longer matches what was handed to it: another "
                        "process replaced it during the run. Run one at a time."
                    )
            raise failed(why, known.get(0), output, code)
        return ScriptRunResult(target, proc.returncode, output, time.time() - start, script_path)


@dataclass
class ScriptRunResult:
    """What a successful run returns (:meth:`ScriptRunner.run_script_to_artifact`,
    :meth:`ScriptRunner.run_script_in_place`).

    *artifact* is the file the run made, or the one it edited; *output* is the combined
    stdout+stderr text (DCC warnings are diagnostic gold); *returncode* is advisory where
    the artifact is the judge (see module docstring), and 0 of a run in place;
    *script_path* is where the script was: one the runner rendered is removed by now, one
    a caller handed over is still there.
    """

    artifact: str
    returncode: int
    output: str
    duration: float
    script_path: str

    #: What a line of the child's that its caller should repeat opens with, printed by a
    #: script that holds no logger of this toolkit's.
    WARNING = "::WARNING::"
    #: The levels of a logger's line that its caller should repeat.
    LOSSES = ("WARNING", "ERROR", "CRITICAL")

    @property
    def warnings(self) -> List[str]:
        """What the child warned of, for whoever asked for the run: the text of each line
        opening with :attr:`WARNING` and of each a logger of this toolkit's wrote
        (``LoggerExt.LINE``), each once. A success says nothing else of its output, so a
        loss only the child saw is lost again without it."""
        said = []
        for line in map(str.strip, self.output.splitlines()):
            logged = LoggerExt.LINE.match(line)
            if line.startswith(self.WARNING):
                said.append(line[len(self.WARNING) :].strip())
            elif logged and logged[1] in self.LOSSES:
                said.append(logged[2])
        return list(dict.fromkeys(said))


class ProgressRelay:
    """One progress callback fed by staged work: child-script markers and in-process steps.

    A blocking multi-stage run (convert in one app, bake in another, finish here) has
    several producers of progress and one bar. Each stage owns an equal slice of
    ``[0, total]`` and reports ``step`` of ``steps`` inside it, either in-process
    (:meth:`report`) or from a child script printing marker lines (:meth:`line`), read
    back through :meth:`reader` -- the ``on_output`` for
    :meth:`ScriptRunner.run_script_to_artifact`.

    *progress* has the ecosystem's ``progress(current, total, message) -> bool`` shape,
    the one uitk's ``Switchboard.progress_adapter`` adapts a footer bar to; ``current``
    is ``None`` on a keep-alive tick, which only pumps the receiver. A callback that
    returns ``False`` cancels: :meth:`report`, :meth:`tick` and the reader return
    ``False``, and the runner stops the child.

    The marker is one plain line, so a template that imports nothing can print it::

        print("::progress:: 3/7 Baking animation", flush=True)

    Parameters:
        progress: The receiver, or ``None`` (every report then just continues).
        stages: How many stages share the bar.
        total: The bar's maximum.
        throttle: Minimum seconds between keep-alive ticks. Markers always pass.
    """

    PREFIX = "::progress::"

    def __init__(
        self,
        progress: Optional[Callable[..., Optional[bool]]] = None,
        stages: int = 1,
        total: int = 100,
        throttle: float = 0.1,
    ):
        self.progress = progress
        self.stages = max(1, int(stages))
        self.total = int(total)
        self.throttle = float(throttle)
        self._value = 0
        self._last_emit = None

    @classmethod
    def line(cls, step: int, steps: int, text: str = "") -> str:
        """The marker line a child prints for *step* of *steps*."""
        return f"{cls.PREFIX} {int(step)}/{int(steps)} {text}".rstrip()

    @classmethod
    def parse(cls, line: Optional[str]) -> Optional[Tuple[int, int, str]]:
        """``(step, steps, text)`` from a marker anywhere in *line*, else ``None``."""
        index = line.find(cls.PREFIX) if line else -1
        if index < 0:
            return None
        head, _, text = line[index + len(cls.PREFIX) :].strip().partition(" ")
        step, _, steps = head.partition("/")
        try:
            return int(step), int(steps), text.strip()
        except ValueError:
            return None

    @property
    def value(self) -> int:
        """The bar position last reported."""
        return self._value

    def report(
        self, stage: int, step: float, steps: float, text: Optional[str] = None
    ) -> bool:
        """Report *step* of *steps* inside *stage* (0-based); ``False`` = cancel."""
        stage = min(max(int(stage), 0), self.stages - 1)
        fraction = min(max(float(step) / steps, 0.0), 1.0) if steps else 0.0
        value = int(round((stage + fraction) * self.total / self.stages))
        # Monotonic: a stage re-reporting an earlier step never moves the bar back.
        self._value = max(self._value, value)
        return self._emit(self._value, text)

    def tick(self) -> bool:
        """Keep the receiver alive between reports (throttled); ``False`` = cancel."""
        now = time.monotonic()
        if self._last_emit is not None and now - self._last_emit < self.throttle:
            return True
        return self._emit(None, None)

    def reader(self, stage: int, label: str = "") -> Callable[[Optional[str]], bool]:
        """An ``on_output`` for :meth:`ScriptRunner.run_script_to_artifact` scoped to
        *stage*: markers report (their text prefixed with *label*), every other line
        and every quiet poll ticks."""

        def on_output(line: Optional[str]) -> bool:
            marker = self.parse(line)
            if marker is None:
                return self.tick()
            step, steps, text = marker
            message = ": ".join(part for part in (label, text) if part) or None
            return self.report(stage, step, steps, message)

        return on_output

    def _emit(self, value: Optional[int], text: Optional[str]) -> bool:
        self._last_emit = time.monotonic()
        if self.progress is None:
            return True
        return self.progress(value, self.total, text) is not False


__all__ = ["ScriptRunner", "ScriptRunResult", "ProgressRelay"]

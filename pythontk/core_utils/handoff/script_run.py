# !/usr/bin/python
# coding=utf-8
"""Run a script in an external app, block until it exits, and collect an artifact.

The synchronous counterpart of :class:`pythontk.ScriptLaunchDeliverer` (which renders
a script and launches a *detached* app). Here the caller needs the result: write the
script, run the app attached via :meth:`pythontk.AppLauncher.run`, and judge success
by the **artifact** — the exit code is advisory only, because DCC standalone
interpreters (mayapy et al.) are known to crash in teardown *after* the real work
succeeded. Qt-free and DCC-free; the app-specific knowledge (which exe, which
template) stays with the caller.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

from pythontk.core_utils.app_launcher import AppLauncher
from pythontk.core_utils.cancel_scope import OperationCancelled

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
        app_exe: str,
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
            app_exe: Executable to run (name or path; resolved by ``AppLauncher``).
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
        args = list(launch_args(script_path)) if launch_args else shim_args
        start = time.time()
        # hide_window: the child's output is captured — a console window (which
        # Windows would otherwise pop for a console-subsystem exe like mayapy when
        # the parent is a GUI app) serves nothing.
        try:
            proc = AppLauncher.run(
                app_exe,
                args=args,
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
        output = (proc.stdout or "") + (proc.stderr or "")

        if not (os.path.isfile(artifact) and os.path.getsize(artifact) > 0):
            _ScriptRunnerInternal._clear(part)  # what a death mid-write left
            error = RuntimeError(
                f"{os.path.basename(str(app_exe))} did not produce the expected "
                f"artifact {artifact} (exit code {proc.returncode}, {duration:.1f}s). "
                f"Script kept at {script_path}. Output tail:\n{_ScriptRunnerInternal._tail(output)}"
            )
            error.script_path = (
                script_path  # kept — scoped cleanup is skipped on failure
            )
            error.output = output
            error.returncode = proc.returncode
            # One line for a person; the message above is for the log.
            error.summary = ScriptRunner.failure_summary(output)
            raise error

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


@dataclass
class ScriptRunResult:
    """What a successful :func:`run_script_to_artifact` returns.

    *output* is the combined stdout+stderr text (DCC warnings are diagnostic gold);
    *returncode* is advisory (see module docstring); *script_path* is where the
    rendered script was written (already removed on success, kept on failure).
    """

    artifact: str
    returncode: int
    output: str
    duration: float
    script_path: str

    #: What a line of the child's that its caller should repeat opens with.
    #: ``logging`` writes it, given the format ``"::%(levelname)s:: %(message)s"``.
    WARNING = "::WARNING::"
    @property
    def warnings(self) -> List[str]:
        """What the child warned of, for whoever asked for the run: the text of
        each line opening with :attr:`WARNING`. A success says nothing else of
        its output, so a loss only the child saw is lost again without it."""
        lines = (line.strip() for line in self.output.splitlines())
        return [line[len(self.WARNING) :].strip() for line in lines if line.startswith(self.WARNING)]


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

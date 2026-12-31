# !/usr/bin/python
# coding=utf-8
"""The :class:`AppLauncher` facade: the three launch shapes, over its job mixins.

``launch`` (detached: it outlives this process, unless hidden), ``run``
(blocking, with a timeout, optional line streaming, and optionally hidden) and
``spawn`` (a helper that runs beside this process and dies with it), plus
``write_batch_script``.
Install discovery, the process environment, desktop sessions and windows, the
process table, hidden runs and the performance cores are private mixins in
sibling modules; every member resolves on this class, and
every cross-call is spelled ``AppLauncher.<name>`` so patching the facade
reaches it.
"""

import os
import subprocess
import platform
import logging

from pythontk.core_utils.app_launcher._cores import _CoresMixin
from pythontk.core_utils.app_launcher._desktop import _DesktopMixin
from pythontk.core_utils.app_launcher._discovery import _DiscoveryMixin
from pythontk.core_utils.app_launcher._environment import _EnvironmentMixin
from pythontk.core_utils.app_launcher._hidden import _HiddenMixin
from pythontk.core_utils.app_launcher._processes import _ProcessesMixin
from pythontk.core_utils.app_launcher._shortcuts import _ShortcutsMixin

logger = logging.getLogger(__name__)


class _AppLauncherInternal(object):
    """Internal helpers for AppLauncher: the launch internals, and a file read
    the discovery and environment mixins share."""

    #: Seconds to keep draining a child's pipe after the child itself has exited.
    #: A grandchild that inherited the handle can hold the pipe open forever, so
    #: end-of-file alone is not a safe exit condition.
    _EXIT_DRAIN_GRACE = 2.0

    @staticmethod
    def _read_lines(path):
        """A text file's lines without line ends; empty when it is unreadable."""
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read().splitlines()
        except OSError:
            return []

    #: Words that make a flag's value a secret (or personal) the log must not hold.
    _SECRET_WORDS = ("password", "passwd", "secret", "token", "serial", "apikey", "api-key", "api_key", "username")

    @classmethod
    def _loggable(cls, cmd) -> list:
        """*cmd* as a log may show it: the value after a flag that names a secret
        (``-password x``, ``--token=x``; :attr:`_SECRET_WORDS`) masked as ``***``.
        A launcher passing a license on the command line (an engine's batch mode)
        would otherwise leave it in every DEBUG log."""
        def secret(flag: str) -> bool:
            name = flag.lstrip("-").lower()
            return flag.startswith("-") and any(word in name for word in cls._SECRET_WORDS)

        shown, mask_next = [], False
        for part in cmd:
            text = str(part)
            if mask_next:
                shown.append("***")
                mask_next = False
            elif "=" in text and secret(text.split("=", 1)[0]):
                shown.append(text.split("=", 1)[0] + "=***")
            else:
                shown.append(text)
                mask_next = secret(text)
        return shown

    @staticmethod
    def _command(executable_path, args) -> list:
        """``[executable, *args]``; *args* may be one string or a sequence."""
        cmd = [executable_path]
        if args:
            if isinstance(args, str):
                cmd.append(args)
            elif isinstance(args, (list, tuple)):
                cmd.extend(args)
        return cmd

    @staticmethod
    def _kill(proc) -> None:
        """Kill *proc* and reap it; a process already gone is not an error."""
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            logger.warning(f"Process {proc.pid} did not exit after kill.")

    @staticmethod
    def _run_child(cmd, timeout=None, **kwargs):
        """``subprocess.run``, which keeps its child to itself, over one that has the
        performance cores by :meth:`share_cores` where it has no window. It takes no pipe."""
        with subprocess.Popen(cmd, **kwargs) as process:
            try:
                if kwargs.get("creationflags"):
                    AppLauncher.share_cores(process.pid)
                process.wait(timeout)
            except BaseException:  # the timeout, and as much a Ctrl+C
                process.kill()
                raise
            return subprocess.CompletedProcess(process.args, process.returncode)

    @staticmethod
    def _run_captured(cmd, run, timeout=None, **kwargs):
        """*run* (:meth:`_run_child`, or :meth:`_run_hidden`) with the child's output
        captured as text, through files, not pipes: the same result and
        ``TimeoutExpired``.

        A helper the app started inherits its output pipes and can hold them
        open long after the app exits, and a run that captures through pipes
        reads each to end of file: it returned when the helper let go, or at
        the timeout, and a timeout waited the same way after its kill. With a
        file for each stream the run waits on the child alone, and the files
        hold what it wrote. The helper is left running: a plain run owns the
        app, not what the app starts (a hidden run ends the tree,
        :meth:`_run_hidden`).
        """
        import io
        import tempfile

        def text(stream, given):
            """*given* where the run itself returned the text, else what *stream*
            holds: decoded as a text-mode pipe would be, a byte the child wrote in
            an encoding of its own (mayapy: cp1252) replaced, never fatal."""
            if given is not None:
                return given
            stream.seek(0)
            return io.TextIOWrapper(io.BytesIO(stream.read()), errors="replace").read()

        # Self-deleting: a helper still holding one keeps it only until it exits.
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            try:
                done = run(cmd, stdout=out, stderr=err, timeout=timeout, **kwargs)
            except subprocess.TimeoutExpired as error:
                error.stdout, error.stderr = text(out, error.stdout), text(err, error.stderr)
                raise
            done.stdout, done.stderr = text(out, done.stdout), text(err, done.stderr)
            return done

    @staticmethod
    def _cancelled(cmd):
        """The :class:`~pythontk.OperationCancelled` a run raises once its caller
        stops it (``on_output`` returned ``False``, or the ambient
        :class:`~pythontk.CancelScope` was canceled), carrying that scope."""
        from pythontk.core_utils.cancel_scope import CancelScope, OperationCancelled

        scope = CancelScope.current()
        return OperationCancelled(
            f"'{os.path.basename(cmd[0])}' cancelled by the caller",
            scope=scope,
            reason=scope.reason if scope is not None else None,
        )

    @staticmethod
    def _run_streaming(
        cmd, cwd, timeout, env, creationflags, on_output, poll_interval, popen
    ):
        """The :meth:`AppLauncher.run` body when *on_output* is given (see there);
        *popen* is the ``Popen`` class the child starts with."""
        import queue
        import time

        from pythontk.core_utils.cancel_scope import CancelScope
        from pythontk.core_utils.process_stream import OutputStream, ProcessReader

        # Merged into ONE pipe so lines keep their relative order: a traceback on
        # stderr must land after the progress line that preceded it.
        proc = popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            shell=False,
            creationflags=creationflags,
        )
        if creationflags:
            AppLauncher.share_cores(proc.pid)
        stream = OutputStream()
        lines: "queue.Queue[str]" = queue.Queue()
        unsubscribe = stream.subscribe(lambda _source, line: lines.put(line))
        reader = ProcessReader(proc.stdout, stream, "stdout")
        reader.start()
        output = []
        deadline = None if timeout is None else time.monotonic() + timeout
        exited_at = None
        try:
            while True:
                try:
                    line = lines.get(timeout=poll_interval)
                    output.append(line)
                except queue.Empty:
                    line = None
                    if proc.poll() is not None:
                        exited_at = exited_at or time.monotonic()
                        if not reader.is_alive() or (
                            time.monotonic() - exited_at
                            > _AppLauncherInternal._EXIT_DRAIN_GRACE
                        ):
                            break
                if on_output(line) is False or not CancelScope.proceed():
                    raise _AppLauncherInternal._cancelled(cmd)
                if deadline is not None and time.monotonic() > deadline:
                    raise subprocess.TimeoutExpired(
                        cmd, timeout, output="\n".join(output)
                    )
        except BaseException:
            # A cancel, the timeout, and as much an error in on_output or a
            # Ctrl+C: the child must not run on with no one reading it.
            _AppLauncherInternal._kill(proc)
            raise
        finally:
            unsubscribe()
            stream.close()
        text = "\n".join(output)
        return subprocess.CompletedProcess(
            cmd, proc.wait(), stdout=text + "\n" if output else "", stderr=""
        )


class AppLauncher(
    _AppLauncherInternal,
    _DiscoveryMixin,
    _EnvironmentMixin,
    _DesktopMixin,
    _ProcessesMixin,
    _HiddenMixin,
    _CoresMixin,
    _ShortcutsMixin,
):
    """
    A utility class for launching applications on Windows and Linux.
    """

    @staticmethod
    def launch(
        app_identifier,
        args=None,
        cwd=None,
        detached=True,
        env=None,
        log=None,
        hidden=False,
    ):
        """
        Launches an application.

        :param app_identifier: The name or path of the application (e.g., 'notepad', 'firefox', 'C:/Apps/MyTool.exe').
        :param args: A list of arguments to pass to the application.
        :param cwd: The working directory for the application.
        :param detached: If True, launches as a separate process (application keeps running if script ends).
                    Launched from inside a :class:`TestSandbox`, it gets the host's environment, not the
                    sandbox's: the run's temp root goes when the run does (:meth:`TestSandbox.host_environ`).
        :param env: Optional mapping of environment variables for the child process.
                    If None, the child inherits the current process's environment.
        :param log: A file the child's output (stdout and stderr) is appended to -- a
                    detached worker's only record of what it did. None: it inherits
                    this process's.
        :param hidden: Windows only -- start a GUI the caller drives through its own
                    channel (a file queue, a port) on the private desktop a
                    hidden :meth:`run` uses: it runs as usual, but its windows can
                    take neither the user's focus nor their input, and they open
                    and save where they always do. :meth:`get_window_titles` finds
                    them. It gets no Qt platform that draws nowhere
                    (:meth:`window_environ`). It ends with this process, however that ends, whatever
                    *detached* says: an app no one can see could never be closed
                    once its launcher is gone. Elsewhere a no-op (:meth:`can_hide`).
        :return: The subprocess.Popen object or None if launch failed.
        """
        system = platform.system().lower()
        executable_path = AppLauncher.find_app(app_identifier)

        if not executable_path:
            logger.warning(f"Application '{app_identifier}' not found.")
            return None

        cmd = AppLauncher._command(executable_path, args)

        try:
            logger.debug(f"Launching: {AppLauncher._loggable(cmd)} (Detached: {detached}, Hidden: {hidden})")

            kwargs = {"cwd": cwd, "shell": False}

            if detached:
                # An app that keeps running after this process must not keep a
                # test sandbox's temp root: the next run's sweep reclaims a root
                # whose owner has exited, files the app is still using included.
                from pythontk.core_utils.test_sandbox import TestSandbox

                env = TestSandbox.host_environ(env) or env
            if hidden and AppLauncher.can_hide():
                env = AppLauncher.window_environ(env)

            if env is not None:
                kwargs["env"] = env

            if detached:
                if system == "windows":
                    # DETACHED_PROCESS to allow the script to exit while app keeps running
                    kwargs["creationflags"] = (
                        subprocess.DETACHED_PROCESS
                        | subprocess.CREATE_NEW_PROCESS_GROUP
                    )
                else:
                    # Linux/Unix
                    kwargs["start_new_session"] = True

            popen = AppLauncher._popen(hidden)
            if log is None:
                return popen(cmd, **kwargs)
            os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
            with open(log, "a", encoding="utf-8") as handle:  # the child keeps its own
                process = popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    **kwargs,
                )
            AppLauncher.share_cores(process.pid)  # a worker, which runs unseen
            return process

        except Exception as e:
            logger.error(f"Failed to launch '{app_identifier}': {e}")
            return None

    @staticmethod
    def run(
        app_identifier,
        args=None,
        cwd=None,
        timeout=None,
        output_file=None,
        env=None,
        hide_window=False,
        on_output=None,
        poll_interval=0.1,
        hidden=False,
    ):
        """Execute an application synchronously and return its result.

        Unlike :meth:`launch` (fire-and-forget), this method blocks until the
        process finishes and honors a *timeout*. It waits on the app itself: a
        helper the app started that outlives it does not hold the run, however
        the output is taken. The child's stdin is empty
        (``DEVNULL``): its output is captured, so it cannot prompt anyone, and
        inheriting this process's stdin fails the start where that is a dead
        handle (a GUI process whose console went).

        :param app_identifier: Name or path of the application.
        :param args: Arguments to pass (str, list, or tuple).
        :param cwd: Working directory for the process.
        :param timeout: Maximum seconds to wait before raising
                        ``subprocess.TimeoutExpired``.  *None* = no limit.
        :param output_file: If given, stdout+stderr are redirected to this file
                        (combined) instead of captured in memory — use for
                        long-running tools whose logs are large (the returned
                        ``stdout``/``stderr`` are then ``None``). Otherwise output
                        is captured and returned as decoded text.
        :param env: Optional environment mapping for the child (else inherits).
        :param hide_window: Windows only — suppress the console window Windows
                        would otherwise pop for a console-subsystem child when
                        the parent is a GUI app (e.g. mayapy run from a DCC).
                        No effect on the captured/redirected output.
        :param on_output: Stream the output instead of collecting it at exit:
                        called on THIS thread with each line of the child's
                        merged stdout+stderr as it arrives (newline stripped),
                        and with ``None`` whenever *poll_interval* seconds pass
                        without one, so a caller driving a UI keeps it alive
                        through a long silent step. Return ``False`` to stop the
                        run: the child is killed and
                        :class:`pythontk.OperationCancelled` raised. An ambient
                        :class:`pythontk.CancelScope` is polled at the same
                        points. The returned ``stdout`` still carries the whole
                        output; ``stderr`` is ``""`` (merged). A child only
                        streams what it flushes: a Python child that prints
                        progress should pass ``flush=True``. Not combinable with
                        *output_file*.
        :param poll_interval: Seconds between idle ``on_output(None)`` calls.
        :param hidden: Windows only -- run a GUI app that has no headless mode
                        (RizomUV, Marmoset Toolbag) where no one sees it: on a
                        private desktop with the user's own monitors, so the
                        windows it opens and saves stay where they always are.
                        It gets no Qt platform that draws nowhere
                        (:meth:`window_environ`).
                        Nothing it starts outlives the run: its exit, the
                        timeout, an error or an interrupt -- or this process
                        ending, however -- ends the whole tree. Elsewhere a
                        no-op (:meth:`can_hide`): a virtual display would move
                        the app's window on its next normal launch. A dialog
                        the app opens waits unseen, so a hidden run polls the
                        ambient :class:`pythontk.CancelScope` as it waits (an
                        Esc hold under a ``@Cancelable`` slot): a cancel ends
                        the tree at once rather than at the timeout.
        :return: A ``subprocess.CompletedProcess`` with *returncode* and, unless
                 *output_file* is set, *stdout*/*stderr* (decoded text).
        :raises FileNotFoundError: If the application cannot be found.
        :raises subprocess.TimeoutExpired: If *timeout* is exceeded.
        :raises pythontk.OperationCancelled: When *on_output* returns ``False``,
                 or the ambient :class:`pythontk.CancelScope` is canceled during
                 a streamed or hidden run.
        """
        if on_output is not None and output_file:
            raise ValueError("on_output and output_file are mutually exclusive.")
        executable_path = AppLauncher.find_app(app_identifier)
        if not executable_path:
            raise FileNotFoundError(f"Application '{app_identifier}' not found.")

        cmd = AppLauncher._command(executable_path, args)

        creationflags = (
            subprocess.CREATE_NO_WINDOW if hide_window and os.name == "nt" else 0
        )
        logger.debug(f"Running (blocking{', hidden' if hidden else ''}): {AppLauncher._loggable(cmd)}")
        popen = AppLauncher._popen(hidden)
        if hidden and AppLauncher.can_hide():
            env = AppLauncher.window_environ(env)
        if on_output is not None:
            return AppLauncher._run_streaming(
                cmd, cwd, timeout, env, creationflags, on_output, poll_interval, popen
            )
        hidden_run = popen is not subprocess.Popen
        run = AppLauncher._run_hidden if hidden_run else AppLauncher._run_child
        if output_file:
            with open(output_file, "w", encoding="utf-8", errors="replace") as fh:
                return run(
                    cmd,
                    cwd=cwd,
                    stdin=subprocess.DEVNULL,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=timeout,
                    shell=False,
                    env=env,
                    creationflags=creationflags,
                )
        # errors="replace": the child writes in ITS encoding (mayapy: cp1252), which
        # need not be ours (Blender decodes UTF-8). A strict decode died in the
        # reader thread and returned no output at all -- tracebacks included.
        captured = dict(
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            text=True,
            errors="replace",
            timeout=timeout,
            shell=False,
            env=env,
            creationflags=creationflags,
        )
        return AppLauncher._run_captured(cmd, run, **captured)

    @staticmethod
    def spawn(
        app_identifier,
        args=None,
        cwd=None,
        env=None,
        hide_window=True,
        bind_lifetime=True,
    ):
        """Start a helper process that runs beside this one and dies with it.

        The third shape beside :meth:`launch` (detached -- it outlives this
        process by design) and :meth:`run` (blocks until the child exits): the
        child keeps running while the caller reads its output, and it must not
        outlive the caller. A tunnel, a watcher, a local service a feature
        fronts -- anything that, orphaned by a crashed host, would go on
        serving (or exposing) something nobody is looking after any more.

        Parameters:
            app_identifier: Name or path of the executable.
            args: Arguments (a string, list or tuple).
            cwd: Working directory for the child.
            env: Environment mapping for the child; ``None`` inherits.
            hide_window: Windows -- no console window for a console child of a
                GUI host (a DCC).
            bind_lifetime: Tie the child to this process, so it is killed
                however this process ends, crash included (Windows: a
                kill-on-close Job Object; POSIX: the child leads its own
                process group and a ``sh`` watcher kills that group within
                about a second of this process going away). The caller's own
                stop and ``atexit`` still cover a normal exit.

        Returns:
            The ``subprocess.Popen``, with ``bound_to_parent`` set to whether
            the lifetime binding took. Its ``stdout`` is a BINARY pipe carrying
            stdout and stderr merged in order: pair it with
            :class:`pythontk.ProcessReader` and :class:`pythontk.OutputStream`,
            and keep it drained -- a child writing into a full pipe blocks.

        Raises:
            FileNotFoundError: The application cannot be found.
        """
        executable_path = AppLauncher.find_app(app_identifier)
        if not executable_path:
            raise FileNotFoundError(f"Application '{app_identifier}' not found.")
        cmd = AppLauncher._command(executable_path, args)
        creationflags = (
            subprocess.CREATE_NO_WINDOW if hide_window and os.name == "nt" else 0
        )
        logger.debug(f"Spawning: {AppLauncher._loggable(cmd)}")
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            shell=False,
            creationflags=creationflags,
            # POSIX: its own process group, so the lifetime watcher can take
            # down whatever the child starts too.
            start_new_session=bool(bind_lifetime) and os.name != "nt",
        )
        proc.bound_to_parent = bool(bind_lifetime) and AppLauncher._bind_lifetime(
            proc.pid
        )
        if creationflags:  # last: a job that holds others takes no process that is in one
            AppLauncher.share_cores(proc.pid)
        return proc

    @staticmethod
    def write_batch_script(path, lines, shell=None):
        """Write a script for a shell to run: the ONE place its bytes are decided.

        Two shells, two byte contracts, and a hand-written file got both wrong:

        * ``"cmd"`` (a ``.bat``): cmd reads the file in the console **OEM**
          codepage, so a UTF-8 file turns a non-ASCII path into mojibake. Lines
          end in exact CRLF -- ``"\\r\\n".join`` through a text-mode handle
          doubles every CR on Windows. No ``errors="replace"``: a path cmd
          cannot spell raises ``UnicodeEncodeError`` rather than being rewritten
          to ``?`` and sending output (or a completion marker) to a wrong file.
        * ``"bash"``: UTF-8, LF, a ``#!/usr/bin/env bash`` shebang unless the
          first line already is one, and the executable bit.

        The caller writes the lines in the chosen shell's own syntax; line ends
        inside an entry are normalized, so a pre-joined block is fine.

        Parameters:
            path: Destination file (overwritten).
            lines: The script's lines without line ends, or one pre-joined
                block as a single string.
            shell: ``"cmd"`` or ``"bash"``; ``None`` picks the platform's own
                (``cmd`` on Windows, ``bash`` elsewhere).

        Returns:
            *path*.

        Raises:
            ValueError: An unknown *shell*.
            UnicodeEncodeError: A cmd script holds text the OEM codepage lacks.
        """
        shell = shell or ("cmd" if os.name == "nt" else "bash")
        if shell not in ("cmd", "bash"):
            raise ValueError(f"Unknown shell {shell!r}: expected 'cmd' or 'bash'.")
        if isinstance(lines, str):  # one block, not one character per line
            lines = [lines]
        split = [
            part
            for line in lines
            for part in str(line).replace("\r\n", "\n").replace("\r", "\n").split("\n")
        ]
        if shell == "cmd":
            # The OEM codec exists only on Windows; elsewhere a .bat is written
            # for another machine to run, and UTF-8 is the only honest default.
            encoding = "oem" if os.name == "nt" else "utf-8"
            data = ("\r\n".join(split) + "\r\n").encode(encoding)
        else:
            if not (split and split[0].startswith("#!")):
                split.insert(0, "#!/usr/bin/env bash")
            data = ("\n".join(split) + "\n").encode("utf-8")
        with open(path, "wb") as fh:
            fh.write(data)
        if shell == "bash" and os.name != "nt":
            os.chmod(path, os.stat(path).st_mode | 0o111)
        return path

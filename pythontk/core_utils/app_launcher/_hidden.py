# !/usr/bin/python
# coding=utf-8
"""Hidden runs: an app with no headless mode, run where no one sees it, and never left behind.

For a GUI app a script drives (RizomUV ``-cfi``, Marmoset Toolbag ``-run``):
:meth:`AppLauncher.run` with ``hidden=True``; for one the caller drives through a
channel of its own while it runs (a file queue, a port):
:meth:`AppLauncher.launch` with ``hidden=True``. Windows only. The child is created
on a private desktop of this window station -- the user's own monitors, so the
app opens, and saves, its windows exactly where it always does (measured: a Qt
window's saved geometry byte-identical after a hidden run; RizomUV's frame and
Toolbag's window prefs unchanged, its bakes pixel-identical), while nothing
reaches the user's desktop. It is created inside a kill-on-close job of its own,
from its first instruction (``PROC_THREAD_ATTRIBUTE_JOB_LIST``; suspended, then
assigned, before Windows 10 1607), so nothing it starts escapes: the app's exit,
a timeout, an error, an interrupt or a cancel ends the whole tree, and so does
this process ending, however it ends (the job's one handle is this process's) --
a hidden launch included, ``detached`` or not: an app that outlived this process
on a desktop no one can see could never be closed.
A dialog the app opens there can't be answered, so the run is cancellable while
it waits: the ambient :class:`~pythontk.CancelScope` is polled at every step.

Not elsewhere (``hidden`` is a no-op there, as ``hide_window`` is;
:meth:`AppLauncher.can_hide` says which): a virtual X
display is not the user's -- measured, Qt refuses to restore a geometry saved
on a screen more than 25% wider or narrower, the app falls back to its defaults
and saves them, and its next normal launch opens small in a corner.

Its windows are where ``EnumWindows`` (the caller's desktop) never looks, so
:meth:`AppLauncher.get_window_titles` reads the private desktop too.

:meth:`AppLauncher.hide_all` holds a whole block to this, whatever starts the
program: for code that presses a tool's real buttons with no person there.

One job of :class:`AppLauncher`, composed in ``_app_launcher.py``.
"""

import logging
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from typing import Iterator, List, Optional

logger = logging.getLogger(__name__)

#: The private desktop every hidden child of this process starts on.
_DESKTOP_NAME = "pythontk-hidden"

_lock = threading.Lock()
#: The desktop's handle, held for this process's life: a desktop lasts while a
#: handle to it is open, and every hidden child must find it there.
_desktop_handle = None

if os.name == "nt":
    import ctypes
    from ctypes import wintypes as _wt

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.OpenDesktopW.restype = _wt.HANDLE
    _user32.OpenDesktopW.argtypes = (_wt.LPCWSTR, _wt.DWORD, _wt.BOOL, _wt.DWORD)
    _user32.CreateDesktopW.restype = _wt.HANDLE
    _user32.CreateDesktopW.argtypes = (
        _wt.LPCWSTR,
        _wt.LPCWSTR,
        ctypes.c_void_p,
        _wt.DWORD,
        _wt.DWORD,
        ctypes.c_void_p,
    )
    # Private, as ``_processes`` keeps its own: these argtypes reach no one else.
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.InitializeProcThreadAttributeList.argtypes = (
        ctypes.c_void_p,
        _wt.DWORD,
        _wt.DWORD,
        ctypes.POINTER(ctypes.c_size_t),
    )
    _kernel32.UpdateProcThreadAttribute.argtypes = (
        ctypes.c_void_p,
        _wt.DWORD,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    _kernel32.DeleteProcThreadAttributeList.argtypes = (ctypes.c_void_p,)
    _kernel32.CreateProcessW.argtypes = (
        _wt.LPCWSTR,
        _wt.LPWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        _wt.BOOL,
        _wt.DWORD,
        ctypes.c_void_p,
        _wt.LPCWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    _kernel32.AssignProcessToJobObject.argtypes = (_wt.HANDLE, _wt.HANDLE)
    _kernel32.TerminateProcess.argtypes = (_wt.HANDLE, _wt.UINT)
    _kernel32.GetExitCodeProcess.argtypes = (_wt.HANDLE, _wt.LPDWORD)
    _kernel32.WaitForSingleObject.argtypes = (_wt.HANDLE, _wt.DWORD)
    _kernel32.ResumeThread.argtypes = (_wt.HANDLE,)
    _kernel32.CloseHandle.argtypes = (_wt.HANDLE,)
    _kernel32.OpenProcess.restype = _wt.HANDLE
    _kernel32.OpenProcess.argtypes = (_wt.DWORD, _wt.BOOL, _wt.DWORD)
    _kernel32.IsProcessInJob.argtypes = (_wt.HANDLE, _wt.HANDLE, _wt.LPBOOL)
    _user32.EnumDesktopWindows.argtypes = (_wt.HANDLE, ctypes.c_void_p, _wt.LPARAM)
    _user32.GetThreadDesktop.restype = _wt.HANDLE
    _user32.GetThreadDesktop.argtypes = (_wt.DWORD,)
    _user32.GetUserObjectInformationW.argtypes = (
        _wt.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        _wt.DWORD,
        ctypes.c_void_p,
    )

    #: What a hidden program does on the desktop: windows, menus and hooks, read and
    #: written. Every right (``GENERIC_ALL``) holds the input journals and the switch
    #: to it too, which Windows leaves out of the ones a logon with no screen (SSH)
    #: gives: there a hidden program could not start one of its own.
    _DESKTOP_ACCESS = 0x0001 | 0x0002 | 0x0004 | 0x0008 | 0x0040 | 0x0080
    _JOB_LIST = 0x2000D  # PROC_THREAD_ATTRIBUTE_JOB_LIST
    _HANDLE_LIST = 0x20002  # PROC_THREAD_ATTRIBUTE_HANDLE_LIST
    _STARTF_USESTDHANDLES = 0x100
    _CREATE_SUSPENDED = 0x4
    _CREATE_UNICODE_ENVIRONMENT = 0x400
    _EXTENDED_STARTUPINFO_PRESENT = 0x80000
    _STILL_ACTIVE = 259  # what GetExitCodeProcess says of a process still running

    class _StartupInfo(ctypes.Structure):
        _fields_ = [
            ("cb", _wt.DWORD),
            ("lpReserved", _wt.LPWSTR),
            ("lpDesktop", _wt.LPWSTR),
            ("lpTitle", _wt.LPWSTR),
            ("dwX", _wt.DWORD),
            ("dwY", _wt.DWORD),
            ("dwXSize", _wt.DWORD),
            ("dwYSize", _wt.DWORD),
            ("dwXCountChars", _wt.DWORD),
            ("dwYCountChars", _wt.DWORD),
            ("dwFillAttribute", _wt.DWORD),
            ("dwFlags", _wt.DWORD),
            ("wShowWindow", _wt.WORD),
            ("cbReserved2", _wt.WORD),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", _wt.HANDLE),
            ("hStdOutput", _wt.HANDLE),
            ("hStdError", _wt.HANDLE),
        ]

    class _StartupInfoEx(ctypes.Structure):
        _fields_ = [("StartupInfo", _StartupInfo), ("lpAttributeList", ctypes.c_void_p)]

    class _ProcessInformation(ctypes.Structure):
        _fields_ = [
            ("hProcess", _wt.HANDLE),
            ("hThread", _wt.HANDLE),
            ("dwProcessId", _wt.DWORD),
            ("dwThreadId", _wt.DWORD),
        ]

    def _desktop() -> str:
        """The private desktop's name, opened (or created) on first use."""
        global _desktop_handle
        with _lock:
            if _desktop_handle is None:
                handle = _user32.OpenDesktopW(
                    _DESKTOP_NAME, 0, False, _DESKTOP_ACCESS
                ) or _user32.CreateDesktopW(
                    _DESKTOP_NAME, None, None, 0, _DESKTOP_ACCESS, None
                )
                if not handle:
                    raise ctypes.WinError(ctypes.get_last_error())
                _desktop_handle = handle
        return _DESKTOP_NAME

    def _attributes(job, inherit):
        """``(attribute list, what it points at)`` that create a process INSIDE
        *job* and let it inherit only *inherit* -- its own std handles, never
        another pipe of this process, whose reader would then wait on an app no
        one can see for its end of file. ``(None, None)`` where Windows has no
        job-list attribute (before 10 1607)."""
        count = 2 if inherit else 1
        size = ctypes.c_size_t()
        _kernel32.InitializeProcThreadAttributeList(None, count, 0, ctypes.byref(size))
        buffer = ctypes.create_string_buffer(size.value)
        if not _kernel32.InitializeProcThreadAttributeList(
            buffer, count, 0, ctypes.byref(size)
        ):
            return None, None
        holder = _wt.HANDLE(job)
        handles = (_wt.HANDLE * len(inherit))(*inherit) if inherit else None
        ok = _kernel32.UpdateProcThreadAttribute(
            buffer, 0, _JOB_LIST, ctypes.byref(holder), ctypes.sizeof(holder), None, None
        )
        if ok and handles is not None:
            ok = _kernel32.UpdateProcThreadAttribute(
                buffer, 0, _HANDLE_LIST, handles, ctypes.sizeof(handles), None, None
            )
        if not ok:
            _kernel32.DeleteProcThreadAttributeList(buffer)
            return None, None
        return buffer, (holder, handles)

    class _HiddenPopen(subprocess.Popen):
        """``subprocess.Popen`` whose child starts on the private desktop, inside a
        job of its own. Pipes, ``communicate`` and the exit code are Popen's own.

        The job -- the child and everything it started -- ends once the child is
        seen to exit (``poll``, ``wait``), on ``kill`` / ``terminate``, on leaving
        a ``with`` block, and with this process.

        The child has exited once it has an exit code. Windows signals the process
        itself, which is what ``Popen`` waits for, only when the last of it is torn
        down: a whole Maya that had ended, its code set, was held there by one
        kernel thread for 1 to 230 s more (measured), with nothing left to run.
        """

        _job = None

        #: Seconds :meth:`wait` sleeps on the process between looks at its code.
        _EXIT_LOOK = 0.25
        #: Seconds :meth:`wait` gives a process with an exit code to be gone, so what it
        #: held (its working folder) is let go on every end but a held one.
        _EXIT_GRACE = 2.0

        def _execute_child(
            self,
            args,
            executable,
            preexec_fn,
            close_fds,
            pass_fds,
            cwd,
            env,
            startupinfo,
            creationflags,
            shell,
            p2cread,
            p2cwrite,
            c2pread,
            c2pwrite,
            errread,
            errwrite,
            *_posix_only,  # their count differs between Python versions
        ):
            from pythontk.core_utils.app_launcher._app_launcher import AppLauncher

            if shell:
                raise ValueError("A hidden run starts the app itself, not a shell.")
            if not isinstance(args, str):
                given = [args] if isinstance(args, os.PathLike) else args
                args = subprocess.list2cmdline(given)
            executable = None if executable is None else os.fsdecode(executable)
            info = _StartupInfoEx()
            si = info.StartupInfo
            if startupinfo is not None:
                si.dwFlags, si.wShowWindow = startupinfo.dwFlags, startupinfo.wShowWindow
            use_std = -1 not in (p2cread, c2pwrite, errwrite)
            if use_std:
                si.dwFlags |= _STARTF_USESTDHANDLES
                si.hStdInput, si.hStdOutput, si.hStdError = (
                    int(p2cread),
                    int(c2pwrite),
                    int(errwrite),
                )
            block = None
            if env is not None:
                creationflags |= _CREATE_UNICODE_ENVIRONMENT
                # Sorted, case-insensitively, as CreateProcess documents the block.
                pairs = sorted(env.items(), key=lambda item: item[0].upper())
                text = "".join(f"{k}={v}\0" for k, v in pairs) + "\0"
                # Sized in UTF-16 units (an emoji is two), plus the closing NUL
                # an empty block still needs.
                units = len(text.encode("utf-16-le", "surrogatepass")) // 2
                block = ctypes.create_unicode_buffer(text, units + 1)
            pi = _ProcessInformation()
            job = attributes = None
            try:  # the child's ends of the pipes close whatever happens
                si.lpDesktop = _desktop()
                job = AppLauncher._new_job()
                inherit = (
                    sorted({int(h) for h in (p2cread, c2pwrite, errwrite)})
                    if use_std
                    else []
                )
                attributes, _kept = _attributes(job, inherit)
                if attributes is not None:
                    creationflags |= _EXTENDED_STARTUPINFO_PRESENT
                    info.lpAttributeList = ctypes.cast(attributes, ctypes.c_void_p)
                    si.cb = ctypes.sizeof(info)
                else:
                    creationflags |= _CREATE_SUSPENDED
                    si.cb = ctypes.sizeof(si)
                ok = _kernel32.CreateProcessW(
                    executable,
                    ctypes.create_unicode_buffer(args),
                    None,
                    None,
                    bool(use_std),
                    creationflags,
                    block,
                    None if cwd is None else os.fspath(cwd),
                    ctypes.byref(info),
                    ctypes.byref(pi),
                )
                if not ok:
                    raise ctypes.WinError(ctypes.get_last_error())
                if attributes is None:  # created suspended: join the job, then run
                    if not _kernel32.AssignProcessToJobObject(job, pi.hProcess):
                        error = ctypes.get_last_error()
                        _kernel32.TerminateProcess(pi.hProcess, 1)  # never run one we cannot end
                        raise ctypes.WinError(error)
                    _kernel32.ResumeThread(pi.hThread)
            except BaseException:
                # The job's last handle among them: whatever is in it ends too.
                for handle in (pi.hThread, pi.hProcess, job):
                    if handle:
                        _kernel32.CloseHandle(handle)
                raise
            finally:
                if attributes is not None:
                    _kernel32.DeleteProcThreadAttributeList(attributes)
                self._close_pipe_fds(p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite)
            _kernel32.CloseHandle(pi.hThread)
            self._job = job
            self._child_created = True
            self._handle = subprocess.Handle(pi.hProcess)
            self.pid = pi.dwProcessId
            AppLauncher.share_cores(self.pid)
            _HiddenMixin._record(self)

        def _end_tree(self) -> None:
            from pythontk.core_utils.app_launcher._app_launcher import AppLauncher

            with _lock:
                job, self._job = self._job, None
            if job:
                AppLauncher._end_job(job)

        def holds(self, pid: int) -> bool:
            """Whether process *pid* is in this child's job: it, or one it started."""
            process = self._job and _kernel32.OpenProcess(0x1000, False, pid)  # to query
            if not process:
                return False
            inside = _wt.BOOL()
            _kernel32.IsProcessInJob(process, self._job, ctypes.byref(inside))
            _kernel32.CloseHandle(process)
            return bool(inside)

        def poll(self):
            code = super().poll()
            if code is None:
                found = _wt.DWORD(_STILL_ACTIVE)
                _kernel32.GetExitCodeProcess(int(self._handle), ctypes.byref(found))
                if found.value != _STILL_ACTIVE:
                    code = self.returncode = found.value
            if code is not None:
                self._end_tree()
            return code

        def wait(self, timeout=None):
            deadline = None if timeout is None else time.monotonic() + timeout
            while self.poll() is None:
                step = self._EXIT_LOOK
                if deadline is not None:
                    step = min(step, deadline - time.monotonic())
                    if step <= 0:
                        raise subprocess.TimeoutExpired(self.args, timeout)
                try:
                    super().wait(step)  # wakes at once on the usual, signaled exit
                except subprocess.TimeoutExpired:
                    pass
            _kernel32.WaitForSingleObject(int(self._handle), int(self._EXIT_GRACE * 1000))
            return self.returncode

        def kill(self):
            """End the child and everything it started."""
            self._end_tree()
            super().kill()

        terminate = kill

        def __exit__(self, *exc_info):
            try:
                return super().__exit__(*exc_info)
            finally:
                self._end_tree()

    class _Unseen(_HiddenPopen):
        """``subprocess.Popen`` while a :meth:`_HiddenMixin.hide_all` block stands. One
        class for them all: code that binds the name inside a block keeps it, and once
        none stands it starts a program as the plain class does."""

        def __init__(self, args, *rest, **kwargs):
            _HiddenMixin._refuse_opener(kwargs.get("executable") or args)
            super().__init__(args, *rest, **kwargs)

        def _execute_child(self, *args):
            stands = _HiddenMixin.hides_all()
            (super() if stands else super(_HiddenPopen, self))._execute_child(*args)

else:

    class _Unseen(subprocess.Popen):
        """The same where a program is hidden by giving it no display to open on."""

        def __init__(self, args, *rest, env=None, **kwargs):
            if _HiddenMixin.hides_all():
                _HiddenMixin._refuse_opener(kwargs.get("executable") or args)
                env = dict(os.environ if env is None else env)
                for name in ("DISPLAY", "WAYLAND_DISPLAY"):
                    env.pop(name, None)
            super().__init__(args, *rest, env=env, **kwargs)
            _HiddenMixin._record(self)


class _HiddenMixin:
    """Hidden runs; a private part of :class:`AppLauncher`."""

    @staticmethod
    def can_hide() -> bool:
        """Whether ``run(hidden=True)`` hides the app on this platform.

        Windows only: a virtual display elsewhere would move the app's window on
        its next normal launch, so there ``hidden`` is a no-op. A caller that
        tells its user what a run did (a timed-out hidden run may have hidden a
        dialog) asks this rather than spelling the platform rule again.

        Returns:
            True on Windows.
        """
        return os.name == "nt"

    @staticmethod
    def on_hidden_desktop() -> bool:
        """Whether this thread's windows open on the private desktop, where no
        one sees them: a process a hidden run or launch started. False elsewhere
        than Windows, and wherever it cannot be told."""
        if os.name != "nt":
            return False
        name = ctypes.create_unicode_buffer(256)
        here = _user32.GetThreadDesktop(_kernel32.GetCurrentThreadId())
        read = here and _user32.GetUserObjectInformationW(
            here, 2, name, ctypes.sizeof(name), None  # UOI_NAME
        )
        return bool(read) and name.value == _DESKTOP_NAME

    #: Programs that only pass a path on to the file manager the desktop runs:
    #: started hidden, they still open its window in front of the user.
    _OPENERS = ("explorer", "xdg-open", "gio", "dbus-send")

    @staticmethod
    def _refuse_opener(args) -> None:
        """Raise ``OSError`` when *args*, a command or its program, starts one of
        :attr:`_OPENERS` while a :meth:`hide_all` block stands."""
        if isinstance(args, (str, bytes)):
            first = os.fsdecode(args).split()[:1]
        else:
            first = [args] if isinstance(args, os.PathLike) else list(args)[:1]
        name = os.path.basename(os.fsdecode(first[0])).strip('"').lower() if first else ""
        if _HiddenMixin.hides_all() and name.partition(".exe")[0] in _HiddenMixin._OPENERS:
            raise OSError(f"{name} opens a window of the desktop's own (hide_all)")

    #: What the :meth:`hide_all` block that stands has started, None without one.
    _unseen: Optional[List[subprocess.Popen]] = None

    @staticmethod
    def _record(process) -> None:
        """Count *process* as started by the block that stands, if one does: one
        launched ``hidden=True`` is its own too."""
        if _HiddenMixin._unseen is not None:
            _HiddenMixin._unseen.append(process)

    @staticmethod
    def hides_all() -> bool:
        """Whether a :meth:`hide_all` block stands: what starts a program on the
        user's desktop by another road than ``subprocess`` (an administrator's
        consent prompt) asks this first, and refuses."""
        return _HiddenMixin._unseen is not None

    @staticmethod
    def started_unseen(pid: int) -> bool:
        """Whether *pid* is a program the :meth:`hide_all` block that stands started
        and that still runs, or one such a program started. Any other is the user's."""
        from pythontk.core_utils.app_launcher._app_launcher import AppLauncher

        # One seen to exit is left out: its pid may be anyone's since.
        for process in _HiddenMixin._unseen or ():
            if process.returncode is None:
                if pid == process.pid:
                    return True
                if os.name == "nt":
                    if process.holds(pid):
                        return True
                elif pid in AppLauncher.process_tree(process.pid):
                    return True
        return False

    @staticmethod
    @contextmanager
    def hide_all() -> Iterator[None]:
        """Every program this process starts in the block opens where no one sees it.

        ``subprocess.Popen`` itself is stood in for, so a launch that never asked
        to be hidden, here or in a library, is held to it too. On Windows the
        program opens on the private desktop and ends with this process, as under
        ``launch(hidden=True)``, and one started through a shell raises
        ``ValueError``; on Linux it is given no display to open on. A file
        manager raises ``OSError``: the desktop's own would open the window. So do
        ``os.system`` and ``os.spawn*``, which go by another road, and a shortcut on
        the user's desktop or in their start menu.
        :meth:`AppLauncher.close_process` closes only what the block started.

        Not held to it: ``multiprocessing``, ``os.posix_spawn`` and a class made from
        ``Popen`` before the block.

        Raises:
            OSError: This platform cannot hide a program (macOS), or Windows
                refused the private desktop. Nothing is started unseen then, so
                the block does not run.
        """
        if os.name == "nt":
            _desktop()
        elif not sys.platform.startswith("linux"):
            raise OSError(f"a program cannot be hidden on {sys.platform}")

        def refused(*args, **kwargs):
            raise OSError("a program started without subprocess would show (hide_all)")

        standing, popen = _HiddenMixin._unseen, subprocess.Popen
        roads = {n: getattr(os, n) for n in dir(os) if n in ("system", "startfile") or n[:5] == "spawn"}
        _HiddenMixin._unseen = [] if standing is None else standing
        subprocess.Popen = _Unseen
        for name in roads:
            setattr(os, name, refused)
        try:
            yield
        finally:
            subprocess.Popen, _HiddenMixin._unseen = popen, standing
            for name, road in roads.items():
                setattr(os, name, road)

    @staticmethod
    def _enum_hidden_windows(callback) -> None:
        """Call *callback* (a ``WNDENUMPROC``) for each top-level window on the
        private desktop, once a hidden child of this process has opened it."""
        if os.name == "nt" and _desktop_handle:
            _user32.EnumDesktopWindows(_desktop_handle, callback, 0)

    @staticmethod
    def _popen(hidden: bool):
        """The ``Popen`` class a run starts its child with."""
        from pythontk.core_utils.app_launcher._app_launcher import AppLauncher

        if not hidden:
            return subprocess.Popen
        if not AppLauncher.can_hide():
            logger.debug("No hidden run on this platform: the app shows as usual.")
            return subprocess.Popen
        return _HiddenPopen

    #: Seconds between looks at whether a hidden run's app has exited.
    _HIDDEN_EXIT_POLL = 0.25

    @staticmethod
    def _run_hidden(cmd, timeout=None, **kwargs):
        """``subprocess.run`` over the hidden ``Popen`` (the stdlib's takes no
        class): the same result and ``TimeoutExpired``, and the child's tree
        ended on every way out. It takes no pipe: its output goes to a file
        (:meth:`_run_captured`), which nothing has to close first.

        It waits in short steps, and each is a checkpoint of the ambient
        :class:`~pythontk.CancelScope`: an app waiting on a dialog no one can
        see would otherwise hold its caller for the whole timeout, so a cancel
        (an Esc hold under a ``@Cancelable`` slot) ends the tree and raises
        :class:`~pythontk.OperationCancelled`. An app already gone is not
        canceled: its run completed.
        """
        from pythontk.core_utils.app_launcher._app_launcher import AppLauncher
        from pythontk.core_utils.cancel_scope import CancelScope

        deadline = None if timeout is None else time.monotonic() + timeout
        with _HiddenPopen(cmd, **kwargs) as process:
            try:
                while True:
                    step = AppLauncher._HIDDEN_EXIT_POLL
                    if deadline is not None:
                        step = max(0.0, min(step, deadline - time.monotonic()))
                    try:
                        process.wait(timeout=step)
                        break
                    except subprocess.TimeoutExpired:
                        if process.poll() is None and not CancelScope.proceed():
                            raise AppLauncher._cancelled(process.args) from None
                        if deadline is not None and time.monotonic() >= deadline:
                            raise subprocess.TimeoutExpired(
                                process.args, timeout
                            ) from None
            except BaseException:
                process.kill()
                raise
            return subprocess.CompletedProcess(process.args, process.poll())

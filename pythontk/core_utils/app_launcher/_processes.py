# !/usr/bin/python
# coding=utf-8
"""Running processes: find by name, close, walk a tree, raise, bind a lifetime.

The OS-process half of :class:`AppLauncher` (``get_running_processes``,
``close_process``, ``process_tree``, ``raised_priority``) and the lifetime binding
:meth:`AppLauncher.spawn` puts every helper child under: a kill-on-close Job
Object on Windows (``_new_job``, the recipe a hidden run's own job uses too),
a ``sh`` watcher in its own session on POSIX. Linux reads ``/proc`` and Windows
its own snapshot directly: no ``psutil``, and no ``tasklist``, which can hang.

One job of :class:`AppLauncher`, composed in ``_app_launcher.py``. A cross-call
goes through the facade (imported on use: that module imports this one for its
base), so a caller's ``patch.object(AppLauncher, ...)`` reaches it.
"""

import contextlib
import os
import platform
import subprocess
import sys
import logging
import threading

logger = logging.getLogger(__name__)

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", ctypes.c_ulonglong * 6),  # IO_COUNTERS
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _ProcessEntry(ctypes.Structure):  # PROCESSENTRY32W
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    # A private handle on kernel32, so the argtypes declared here cannot
    # leak into another caller's use of the shared `ctypes.windll.kernel32`.
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.SetInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.POINTER(_ExtendedLimits),
        wintypes.DWORD,
    )
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel32.GetPriorityClass.restype = wintypes.DWORD
    _kernel32.GetPriorityClass.argtypes = (wintypes.HANDLE,)
    _kernel32.SetPriorityClass.restype = wintypes.BOOL
    _kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    for _step in (_kernel32.Process32FirstW, _kernel32.Process32NextW):
        _step.restype = wintypes.BOOL
        _step.argtypes = (wintypes.HANDLE, ctypes.POINTER(_ProcessEntry))


class _ProcessesMixin:
    """Process table and child lifetime; a private part of :class:`AppLauncher`."""

    #: The kill-on-close Job Object every :meth:`AppLauncher.spawn` child joins
    #: on Windows. Created on first use and deliberately never closed: its
    #: handle closes when THIS process ends -- a crash or a kill included -- and
    #: closing the last handle to such a job terminates everything in it. That
    #: is the whole mechanism; there is no watchdog or reaper to keep running.
    _lifetime_job = None
    _lifetime_lock = threading.Lock()

    @staticmethod
    def _windows_entries():
        """``(pid, image name)`` of every running process (Windows).

        Raises:
            OSError: Windows refused the snapshot.
        """
        snapshot = _kernel32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
        if snapshot in (None, wintypes.HANDLE(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            entry = _ProcessEntry(dwSize=ctypes.sizeof(_ProcessEntry))
            entries = []
            more = _kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
            while more:
                entries.append((entry.th32ProcessID, entry.szExeFile))
                more = _kernel32.Process32NextW(snapshot, ctypes.byref(entry))
            return entries
        finally:
            _kernel32.CloseHandle(snapshot)

    @staticmethod
    def _proc_entries(with_names=True):
        """``(pid, ppid, names)`` for every process in ``/proc`` (Linux).

        *names* holds the executable's basename (``/proc/<pid>/exe``, readable
        for this user's processes), argv[0]'s basename and the kernel's
        ``comm`` -- a script launcher shows as its interpreter in ``exe`` but
        by its own name in argv[0]. Empty without *with_names*.
        """
        try:
            entries = os.listdir("/proc")
        except OSError:
            return
        for entry in entries:
            if not entry.isdigit():
                continue
            base = f"/proc/{entry}"
            try:
                with open(f"{base}/stat", "rb") as f:
                    stat = f.read()
                # "pid (comm) state ppid ..." -- comm may hold spaces or ')'.
                comm = stat[stat.index(b"(") + 1 : stat.rindex(b")")]
                ppid = int(stat[stat.rindex(b")") + 1 :].split()[1])
            except (OSError, ValueError, IndexError):
                continue  # gone since listdir, or not a process
            names = set()
            if with_names:
                names.add(comm.decode(errors="replace"))
                try:
                    names.add(os.path.basename(os.readlink(f"{base}/exe")))
                except OSError:
                    pass
                try:
                    with open(f"{base}/cmdline", "rb") as f:
                        argv0 = f.read().split(b"\0", 1)[0]
                    if argv0:
                        names.add(os.path.basename(argv0.decode(errors="replace")))
                except OSError:
                    pass
            yield int(entry), ppid, names

    #: The POSIX lifetime watcher: while this process ($1) lives, wait; once
    #: the child ($2) is gone, leave; if this process goes first (a crash
    #: included), TERM then KILL the child's target ($3: its process group as
    #: "-PGID" when it leads one, else its PID). POSIX sh -- dash needs the
    #: "--" before a negative group id.
    _LIFETIME_WATCHER = (
        'while kill -0 "$1" 2>/dev/null; do '
        'kill -0 "$2" 2>/dev/null || exit 0; sleep 1; done; '
        'kill -s TERM -- "$3" 2>/dev/null; sleep 3; '
        'kill -s KILL -- "$3" 2>/dev/null; exit 0'
    )

    @staticmethod
    def _watch_lifetime(pid: int) -> bool:
        """Start the POSIX watcher that kills *pid* once this process is gone.

        The watcher runs in its own session, so whatever takes this process
        down (a crash, a kill of its process group) leaves it running to clean
        up; it is ``sh``, not python, since inside a DCC ``sys.executable`` is
        the host binary. A child that leads its own process group (``spawn``
        starts it so on POSIX) is killed with every process it started.
        """
        try:
            target = f"-{pid}" if os.getpgid(pid) == pid else str(pid)
            subprocess.Popen(
                [
                    "/bin/sh",
                    "-c",
                    _ProcessesMixin._LIFETIME_WATCHER,
                    "ptk-lifetime",
                    str(os.getpid()),
                    str(pid),
                    target,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                close_fds=True,
            )
            return True
        except (OSError, ValueError) as e:
            logger.debug(f"lifetime watcher for {pid} not started: {e}")
            return False

    @staticmethod
    def _descendants(pid):
        """Every live descendant PID of *pid* (Linux ``/proc``; empty elsewhere)."""
        children = {}
        for child, ppid, _ in _ProcessesMixin._proc_entries(with_names=False):
            children.setdefault(ppid, []).append(child)
        found, stack = set(), [pid]
        while stack:
            for child in children.get(stack.pop(), ()):
                if child not in found:
                    found.add(child)
                    stack.append(child)
        return found

    @staticmethod
    def _bind_lifetime(pid: int) -> bool:
        """Make process *pid* die with this one; False where that cannot be arranged.

        Windows: a kill-on-close Job Object (see :attr:`_lifetime_job`). POSIX:
        a ``/bin/sh`` watcher in its own session (:meth:`_watch_lifetime`).
        Not ``PR_SET_PDEATHSIG``: it needs a ``preexec_fn`` (unsafe in a
        threaded host) and fires when the spawning THREAD ends, not the process.
        """
        if os.name != "nt":
            return _ProcessesMixin._watch_lifetime(pid)
        set_quota_and_terminate = 0x0100 | 0x0001  # PROCESS_SET_QUOTA | _TERMINATE

        with _ProcessesMixin._lifetime_lock:
            if _ProcessesMixin._lifetime_job is None:
                try:
                    _ProcessesMixin._lifetime_job = _ProcessesMixin._new_job()
                except OSError as e:
                    logger.debug(f"No lifetime job: {e}")
                    return False
            job = _ProcessesMixin._lifetime_job
        process = _kernel32.OpenProcess(set_quota_and_terminate, False, pid)
        if not process:
            return False  # already gone, or not ours to manage
        try:
            if _kernel32.AssignProcessToJobObject(job, process):
                return True
            logger.debug(
                f"AssignProcessToJobObject({pid}) failed: {ctypes.get_last_error()}"
            )
            return False
        finally:
            _kernel32.CloseHandle(process)

    @staticmethod
    def _new_job(flags=0x2000):
        """A new Windows Job Object.

        :param flags: Its limits. ``KILL_ON_JOB_CLOSE``, unless given: it ends every
            process in it once its last handle closes -- however the process holding
            that handle ends.

        Raises:
            OSError: Windows refused it.
        """
        job = _kernel32.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = flags
        extended_limit_information = 9  # JobObjectExtendedLimitInformation
        if not _kernel32.SetInformationJobObject(
            job, extended_limit_information, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            error = ctypes.get_last_error()
            _kernel32.CloseHandle(job)
            raise ctypes.WinError(error)
        return job

    @staticmethod
    def _end_job(job) -> None:
        """End every process in Job Object *job*, and release it."""
        _kernel32.TerminateJobObject(job, 1)
        _kernel32.CloseHandle(job)

    @staticmethod
    def get_running_processes(process_name):
        """
        Returns a list of PIDs of running processes matching the given name.
        Uses the system's process snapshot (Windows), ``/proc`` (Linux) or
        ``pgrep -x`` (other Unix) to avoid external dependencies like psutil.

        The match is on the executable's NAME, never a substring of a command
        line: ``maya`` must not match ``tail maya.log``. A bare name means that
        program in any extension -- ``maya.exe`` on Windows, ``maya.bin`` (Maya's
        Linux GUI binary) on Linux -- and a ``.exe`` suffix is ignored off Windows.

        :param process_name: The name of the process (e.g. 'notepad.exe', 'maya').
        :return: List of integer PIDs.
        """
        from pythontk.core_utils.app_launcher._app_launcher import AppLauncher

        pids = []

        try:
            if os.name == "nt":
                # The list has whole image names: "maya" is "maya.exe".
                wanted = process_name.lower()
                if not wanted.endswith(".exe"):
                    wanted += ".exe"
                pids = [
                    pid
                    for pid, name in AppLauncher._windows_entries()
                    if name.lower() == wanted
                ]

            elif sys.platform.startswith("linux"):
                wanted = process_name
                if wanted.lower().endswith(".exe"):
                    wanted = wanted[:-4]
                for pid, _ppid, names in AppLauncher._proc_entries():
                    if any(
                        n == wanted or os.path.splitext(n)[0] == wanted for n in names
                    ):
                        pids.append(pid)

            else:
                # Other Unix (macOS): exact process-name match.
                cmd = ["pgrep", "-x", process_name]
                output = subprocess.check_output(cmd).decode(errors="ignore")
                for line in output.splitlines():
                    if line.strip().isdigit():
                        pids.append(int(line.strip()))

        except subprocess.CalledProcessError:
            # pgrep returns non-zero if no process found
            pass
        except Exception as e:
            logger.debug(f"Error finding processes: {e}")

        return pids

    @staticmethod
    def close_process(pid, force=False):
        """
        Terminates the process with the given PID.

        On POSIX a process that leads its own process group -- as
        :meth:`launch` (``detached=True``) and :meth:`spawn` start them -- is
        closed with its whole group: a Linux launcher script's child (Maya's
        ``maya.bin`` behind ``bin/maya``) is the application the caller means.

        :param pid: Process ID to terminate.
        :param force: If True, force kill (SIGKILL/TerminateProcess).
        :return: True if successful, False otherwise (a program started outside
            the :meth:`hide_all` block that stands is the user's: never closed).
        """
        import signal

        from pythontk.core_utils.app_launcher._app_launcher import AppLauncher

        if AppLauncher.hides_all() and not AppLauncher.started_unseen(pid):
            logger.warning(f"Process {pid} was not started here: not closed (hide_all)")
            return False
        try:
            if platform.system().lower() == "windows":
                # Use taskkill
                args = ["taskkill", "/PID", str(pid)]
                if force:
                    args.append("/F")
                # Hide output
                subprocess.check_call(
                    args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                return True
            else:
                sig = signal.SIGKILL if force else signal.SIGTERM
                if os.getpgid(pid) == pid:
                    os.killpg(pid, sig)
                else:
                    os.kill(pid, sig)
                return True
        except Exception as e:
            logger.debug(f"Failed to close process {pid}: {e}")
            return False

    @staticmethod
    def process_tree(pid):
        """*pid* and every live descendant: ``{pid, ...}``.

        Linux reads ``/proc``; elsewhere it is ``{pid}``. A Linux launcher is
        often a script that forks the real binary (Maya's ``bin/maya`` runs
        ``maya.bin``), so what the launched PID "owns" -- a window, a listening
        port -- may belong to a child of it.
        """
        from pythontk.core_utils.app_launcher._app_launcher import AppLauncher

        return {pid} | AppLauncher._descendants(pid)

    @staticmethod
    @contextlib.contextmanager
    def raised_priority():
        """Run a block with this process one step above normal priority (Windows).

        For a short job that hands work between its own threads: beside other
        busy programs Windows can leave a normal thread it just woke waiting for
        tens of milliseconds, processors idle or not. A process at any priority
        but normal was put there by someone and keeps it; elsewhere this does
        nothing.
        """
        normal, above = 0x20, 0x8000
        me = _kernel32.GetCurrentProcess() if os.name == "nt" else None
        raised = me is not None and _kernel32.GetPriorityClass(me) == normal
        if raised:
            _kernel32.SetPriorityClass(me, above)
        try:
            yield
        finally:
            if raised and _kernel32.GetPriorityClass(me) == above:
                _kernel32.SetPriorityClass(me, normal)

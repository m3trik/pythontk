# !/usr/bin/python
# coding=utf-8
"""The performance cores, lent to programs without a window while nobody uses the machine.

Windows keeps a program that shows no window on the efficiency cores of a hybrid
processor. With a few hidden runs there they starve beside idle performance cores.
While the machine is free (:meth:`_FastCores.free`), what the launcher started
without a window, and all it starts, runs on the performance cores. At the first
input, or on battery, each process has all cores again, as it was launched, within
:attr:`_FastCores.LOOK` seconds. One given other cores of its own keeps them.
Nothing changes where all cores are of one kind, or off Windows.

Each look asks only what the cores of a process are now, and remembers nothing: two
launchers, one started by the other, agree, and what a killed one lent the other takes
back. With no other there to look, what a killed launcher leaves keeps the cores it has.

One thread looks, only while such a program lives, and makes only ``ctypes`` calls:
the launching process may be an application whose API is its main thread's alone.

Weighed, and measured beside other runs (12 fast and 8 slow processors):

* *A priority below normal as well*: a program that starts in 0.15 s took 5 to 40 s,
  and an engine's compile, whose processes wait on each other, stood still for minutes.
  That nobody is there protects the person, and the way back does.
* *A limit on the job* reaches every process at one call, but it writes over the cores
  a process had of its own, and dropping it gives none back. So each is set alone, and
  again at each look: that engine's compile helper gives itself every core once it runs.
* *Opting out of power throttling* leaves Windows every core to choose from, but a
  child does not inherit it, and an application's helpers are children of children.

One job of :class:`AppLauncher`, composed in ``_app_launcher.py``.
"""

import atexit
import logging
import os
import struct
import threading
from functools import cached_property
from typing import List, Optional, Set, Tuple

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    from pythontk.core_utils.app_launcher._processes import _kernel32

    _MASK = ctypes.POINTER(ctypes.c_size_t)
    _kernel32.GetProcessAffinityMask.argtypes = (wintypes.HANDLE, _MASK, _MASK)
    _kernel32.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
    _kernel32.QueryInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.LPDWORD,
    )

logger = logging.getLogger(__name__)


class _Machine:
    """What the rule reads and sets of this machine: every Windows call is here."""

    @cached_property
    def cores(self) -> Tuple[int, int]:
        """The masks of the performance cores and of all; zeros where all are of one
        kind, off Windows, and past the 64 processors one mask can name."""
        if os.name != "nt":
            return 0, 0
        size, at, masks = wintypes.DWORD(), 0, {}
        _kernel32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))  # 0: a row a core
        rows = ctypes.create_string_buffer(size.value)
        _kernel32.GetLogicalProcessorInformationEx(0, rows, ctypes.byref(size))
        while at < size.value:
            _, length, _, speed, mask, group = struct.unpack_from("<IIBB22xQH", rows, at)
            if group:
                return 0, 0
            masks[speed] = masks.get(speed, 0) | mask
            at += length
        return (masks[max(masks)], sum(masks.values())) if len(masks) > 1 else (0, 0)

    def readings(self) -> Tuple[float, bool, bool]:
        """Seconds since the last key or mouse input, whether it is on power, and
        whether a program fills the screen or presents (which Windows says of the
        private desktop always: the launcher that started what is there looks too)."""
        from pythontk.core_utils.app_launcher._app_launcher import AppLauncher

        here = AppLauncher.current_session_id()
        if here != AppLauncher.active_console_session_id():
            return 0.0, True, False  # a remote logon sees no input of the person's
        last = (wintypes.DWORD * 2)(8)  # LASTINPUTINFO: its size, the tick
        if not ctypes.WinDLL("user32").GetLastInputInfo(last):
            return 0.0, True, False
        idle = (_kernel32.GetTickCount() - last[1]) & 0xFFFFFFFF
        power = (ctypes.c_ubyte * 12)()  # SYSTEM_POWER_STATUS: the line, the battery's flags
        _kernel32.GetSystemPowerStatus(power)
        shown = ctypes.c_int()  # QUERY_USER_NOTIFICATION_STATE; it stays 0 on a failure
        ctypes.WinDLL("shell32").SHQueryUserNotificationState(ctypes.byref(shown))
        return idle / 1000, power[0] == 1 or bool(power[1] & 128), shown.value in (2, 3, 4)

    def hold(self, pid: int) -> Optional[int]:
        """A job of no limits with process *pid* in it, and so all it starts but what
        asks to leave (a browser does), which keeps the cores it was born with; None
        where the process has ended."""
        from pythontk.core_utils.app_launcher._app_launcher import AppLauncher

        job = AppLauncher._new_job(0x0800)  # BREAKAWAY_OK: else Windows refuses its start
        process = _kernel32.OpenProcess(0x0101, False, pid)  # _SET_QUOTA | _TERMINATE
        held = process and _kernel32.AssignProcessToJobObject(job, process)
        if process:
            _kernel32.CloseHandle(process)
        if held:
            return job
        self.release(job)
        return None

    def release(self, job: int) -> None:
        """Let go of *job*; what runs in it runs on."""
        _kernel32.CloseHandle(job)

    def processes(self, job: int) -> Set[int]:
        """The pids of what runs in *job*."""
        room = 256
        while True:
            rows = (ctypes.c_size_t * (1 + room))()  # two counts, then the pids
            read = _kernel32.QueryInformationJobObject(job, 3, rows, ctypes.sizeof(rows), None)
            counts = ctypes.cast(rows, wintypes.LPDWORD)
            if read or counts[0] <= room:
                return set(rows[1 : 1 + counts[1]])
            room = 2 * counts[0]

    def mask(self, pid: int) -> int:
        """The cores process *pid* may run on; 0 where there is no such process."""
        mask, every = ctypes.c_size_t(), ctypes.c_size_t()
        process = _kernel32.OpenProcess(0x1000, False, pid)  # _QUERY_LIMITED_INFORMATION
        if process:
            _kernel32.GetProcessAffinityMask(process, ctypes.byref(mask), ctypes.byref(every))
            _kernel32.CloseHandle(process)
        return mask.value

    def pin(self, pid: int, mask: int) -> None:
        """Have process *pid* run on the cores of *mask*."""
        process = _kernel32.OpenProcess(0x0200, False, pid)  # _SET_INFORMATION
        if process:
            _kernel32.SetProcessAffinityMask(process, mask)
            _kernel32.CloseHandle(process)


class _FastCores:
    """Lends the performance cores, and takes them back.

    Parameters:
        machine: What it reads and sets (:class:`_Machine`).
    """

    #: Seconds without input after which nobody is at the machine.
    AWAY = 300.0
    #: Seconds between two looks at it.
    LOOK = 2.0

    def __init__(self, machine: Optional[_Machine] = None):
        self.machine = machine or _Machine()
        self.jobs: List[int] = []
        self.thread: Optional[threading.Thread] = None
        self.news = threading.Event()
        self._lock = threading.Lock()

    @classmethod
    def free(cls, idle: float, on_power: bool, full_screen: bool) -> bool:
        """Whether nobody uses the machine, by :meth:`_Machine.readings`."""
        return idle >= cls.AWAY and on_power and not full_screen

    def share(self, pid: int) -> None:
        """:meth:`_CoresMixin.share_cores`."""
        if not self.machine.cores[0]:
            return
        with self._lock:
            # One started by a program looked after already is in that one's job.
            job = None if pid in self._processes() else self.machine.hold(pid)
            if job is None:
                return
            self.jobs.append(job)
            if self.thread is None:
                thread = threading.Thread(target=self._watch, name="pythontk-cores", daemon=True)
                thread.start()
                self.thread = thread
                atexit.unregister(self.end)
                atexit.register(self.end)
        self.news.set()

    def _watch(self) -> None:
        while self.look():
            self.news.wait(self.LOOK)
            self.news.clear()

    def look(self) -> bool:
        """Lend or take back, as the machine is now. False once nothing is left to look after."""
        fast, every = self.machine.cores
        with self._lock:
            if self.free(*self.machine.readings()):
                self._move(every, fast)
            else:
                self._move(fast, every)
            if not self.jobs:
                self.thread = None
            return bool(self.jobs)

    def end(self) -> None:
        """Take them back for good: this process ends, and what outlives it has no one to."""
        fast, every = self.machine.cores
        with self._lock:
            for _ in range(3):  # a child made meanwhile is found the next time
                if not self._move(fast, every):
                    break
            for job in self.jobs:
                self.machine.release(job)
            self.jobs.clear()

    def _processes(self) -> Set[int]:
        """What runs in the jobs; one with nothing left in it is let go."""
        running = {job: self.machine.processes(job) for job in self.jobs}
        for job in [job for job, pids in running.items() if not pids]:
            self.jobs.remove(job)
            self.machine.release(job)
        return set().union(*running.values())

    def _move(self, here: int, there: int) -> bool:
        """Have what runs on the cores *here* run on *there*: whether anything did."""
        found = [pid for pid in self._processes() if self.machine.mask(pid) == here]
        for pid in found:
            self.machine.pin(pid, there)
        return bool(found)


class _CoresMixin:
    """The performance cores; a private part of :class:`AppLauncher`."""

    _cores = _FastCores()

    @staticmethod
    def share_cores(pid: Optional[int] = None) -> None:
        """Let a program without a window use the performance cores while nobody uses the machine.

        For it and all it starts from here on, until the last of them has ended: with no
        input for five minutes, on power and nothing over the whole screen, they run on the
        performance cores. At the first input they have every core again, within seconds,
        and so does what is left of them when this process ends.
        Windows keeps such programs on the efficiency cores of a hybrid processor; anywhere
        else this does nothing. What :class:`AppLauncher` starts hidden, windowless or with
        its output in a log has it already: this is for a program started some other way.

        Parameters:
            pid: The program's process, just started (one that has a :meth:`spawn` of its own
                by then can bind no other to it); ``None`` is this one (a headless test
                runner), which asks before it spawns any.

        Raises:
            RuntimeError: This process asks for itself after a :meth:`spawn`.
        """
        from pythontk.core_utils.app_launcher._app_launcher import AppLauncher

        if pid is None and AppLauncher._lifetime_job is not None:
            # Windows would bind no later child to this process: one in this job cannot
            # join the lifetime job, which holds one that is not.
            raise RuntimeError("share_cores() comes before the first spawn()")
        try:
            AppLauncher._cores.share(os.getpid() if pid is None else pid)
        except (OSError, RuntimeError) as error:  # refused, or no thread to be had: it runs all the same
            logger.debug(f"No performance cores for {pid or 'this process'}: {error}")

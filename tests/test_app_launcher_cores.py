# !/usr/bin/python
# coding=utf-8
"""The performance cores are lent to windowless runs while nobody uses the machine (``app_launcher/_cores.py``).

No test here reads whether someone is at this machine: the rule is asked with readings of its own, and
the real processes live in a world of two processors, which a run that is itself looked after leaves alone.
"""
import os
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pythontk as ptk  # noqa: E402
from pythontk.core_utils.app_launcher import _cores  # noqa: E402
from pythontk.core_utils.app_launcher._processes import _ProcessesMixin  # noqa: E402

AppLauncher = ptk.AppLauncher
_PY = getattr(sys, "_base_executable", None) or sys.executable  # never a venv's launcher

FAST, ALL = 0xFFF, 0xFFFFF
AWAY = _cores._FastCores.AWAY


class _Table:
    """A machine that is a table: ``jobs`` (job: its pids) and ``masks`` (pid: the cores it may run on)."""

    cores = (FAST, ALL)

    def __init__(self, *masks):
        self.idle, self.on_power, self.full_screen = 0.0, True, False
        self.masks = dict(enumerate(masks, 10))
        self.jobs, self.closed = {1: set(self.masks)}, []

    def readings(self):
        return self.idle, self.on_power, self.full_screen

    def hold(self, pid):
        self.jobs[pid] = {pid}
        return pid

    def release(self, job):
        self.closed.append(job)

    def processes(self, job):
        return set(self.jobs[job])

    def mask(self, pid):
        return self.masks.get(pid, 0)

    def pin(self, pid, mask):
        self.masks[pid] = mask

    def start(self, parent, mask=0):
        """A child of *parent*, in its job and on its cores, or on those of *mask*."""
        pid = max(self.masks) + 1
        self.masks[pid] = mask or self.masks[parent]
        self.jobs[1].add(pid)
        return pid


def _looked_after(machine):
    cores = _cores._FastCores(machine)
    cores.jobs.extend(machine.jobs)
    return cores


class TestTheRule(unittest.TestCase):
    """When the machine is free, and who is lent what, on a machine that is a table."""

    def test_the_machine_is_free_on_power_with_no_input_and_nothing_over_the_screen(self):
        free = _cores._FastCores.free
        for idle, on_power, full_screen, expected in (
            (AWAY, True, False, True),
            (AWAY - 1, True, False, False),
            (0, True, False, False),
            (AWAY * 9, False, False, False),
            (AWAY * 9, True, True, False),
        ):
            with self.subTest(idle=idle, on_power=on_power, full_screen=full_screen):
                self.assertIs(free(idle, on_power, full_screen), expected)

    def test_at_the_first_input_every_core_is_back_within_seconds(self):
        machine = _Table(ALL)
        cores = _looked_after(machine)
        clock, inputs, seen = [0.0], [0.0, 400.0], []

        def wait(seconds):
            seen.append((clock[0], machine.masks[10]))
            clock[0] += seconds
            machine.idle = clock[0] - max(t for t in inputs if t <= clock[0])
            if clock[0] > 420:
                machine.jobs[1].clear()

        cores.news = mock.Mock(wait=wait)
        cores.thread = threading.current_thread()
        cores._watch()
        lent = [t for t, mask in seen if mask == FAST]
        self.assertGreaterEqual(min(lent), AWAY)
        self.assertLessEqual(min(lent), AWAY + 3)
        self.assertLessEqual(max(lent), 400 + 3)
        self.assertEqual({mask for t, mask in seen if t > 403}, {ALL})
        self.assertIsNone(cores.thread, "the last child ended, and something still looks")
        self.assertEqual((cores.jobs, machine.closed), ([], [1]))

    def test_the_battery_takes_them_back_too(self):
        machine = _Table(ALL)
        cores = _looked_after(machine)
        machine.idle = AWAY
        cores.look()
        self.assertEqual(machine.masks[10], FAST)
        machine.on_power = False
        cores.look()
        self.assertEqual(machine.masks[10], ALL)

    def test_cores_someone_chose_stand(self):
        own = {11: 0x3, 12: 0xF000}
        machine = _Table(ALL, *own.values())
        cores = _looked_after(machine)
        for machine.idle in (AWAY, AWAY + 2, 0, 2):
            cores.look()
            self.assertEqual({pid: machine.masks[pid] for pid in own}, own, f"idle {machine.idle}")
        self.assertEqual(machine.masks[10], ALL)

    def test_what_another_launcher_lent_and_never_took_back_goes_back_too(self):
        """One started here and killed: what it started ran on them for good, taken for someone's choice."""
        machine = _Table(ALL)
        cores = _looked_after(machine)
        left = machine.start(10, FAST)
        for machine.idle in (AWAY, 0):
            cores.look()
        self.assertEqual(machine.masks, {10: ALL, left: ALL})

    def test_a_child_born_while_they_are_lent_goes_back_with_them(self):
        machine = _Table(ALL)
        cores = _looked_after(machine)
        machine.idle = AWAY
        cores.look()
        child = machine.start(10)
        grandchild, chose = machine.start(child), machine.start(child, 0x3)
        self.assertEqual(machine.masks[grandchild], FAST)
        cores.look()
        machine.idle = 0
        cores.look()
        self.assertEqual(machine.masks, {10: ALL, child: ALL, grandchild: ALL, chose: 0x3})

    def test_one_born_as_they_go_back_goes_back_at_the_next_look(self):
        machine = _Table(ALL)
        cores = _looked_after(machine)
        machine.idle = AWAY
        cores.look()
        machine.idle = 0
        cores.look()
        late = machine.start(10, FAST)  # its parent still had them when it was made
        cores.look()
        self.assertEqual(machine.masks[late], ALL)

    def test_one_that_gives_itself_every_core_is_lent_the_fast_ones_again(self):
        """An engine's compile helper did so once it ran, and the compile waited on it for 25 minutes."""
        machine = _Table(ALL)
        cores = _looked_after(machine)
        machine.idle = AWAY
        cores.look()
        for _ in range(2):
            machine.masks[10] = ALL
            cores.look()
            self.assertEqual(machine.masks[10], FAST)
        machine.idle = 0
        cores.look()
        self.assertEqual(machine.masks[10], ALL)

    def test_one_that_ended_between_two_calls_is_passed_over(self):
        machine = _Table(ALL)
        machine.jobs[1].add(99)
        cores = _looked_after(machine)
        for machine.idle in (AWAY, 0, 2):
            cores.look()
        self.assertEqual(machine.masks, {10: ALL})

    def test_where_the_cores_are_all_of_one_kind_nothing_starts(self):
        machine = _Table(ALL)
        machine.cores = (0, 0)
        cores = _cores._FastCores(machine)
        cores.share(20)
        self.assertEqual((cores.jobs, cores.thread), ([], None))
        self.assertNotIn(20, machine.jobs)

    def test_a_child_of_one_looked_after_needs_no_job_of_its_own(self):
        cores = _looked_after(_Table(ALL))
        with mock.patch.object(threading.Thread, "start"):
            cores.share(10)
            self.assertEqual(cores.jobs, [1])
            cores.share(20)
        self.assertEqual(cores.jobs, [1, 20])

    def test_a_program_asks_for_itself_before_it_spawns_any(self):
        """Later, its next child could not be bound to it, and would outlive a crash."""
        with mock.patch.object(AppLauncher, "_cores") as cores:
            with mock.patch.object(_ProcessesMixin, "_lifetime_job", None):
                AppLauncher.share_cores()
            with mock.patch.object(_ProcessesMixin, "_lifetime_job", 1):
                AppLauncher.share_cores(7)
                with self.assertRaises(RuntimeError):
                    AppLauncher.share_cores()
        self.assertEqual([call.args for call in cores.share.call_args_list], [(os.getpid(),), (7,)])

    def test_what_windows_refuses_fails_no_start(self):
        for refused in (mock.patch.object(_Table, "hold", side_effect=OSError), mock.patch.object(threading.Thread, "start", side_effect=RuntimeError)):
            with refused, mock.patch.object(AppLauncher, "_cores", _cores._FastCores(_Table())) as cores:
                AppLauncher.share_cores(20)
                self.assertIsNone(cores.thread)

    def test_a_processs_end_gives_back_what_outlives_it(self):
        machine = _Table(ALL)
        cores = _looked_after(machine)
        machine.idle = AWAY
        cores.look()
        child = machine.start(10)
        cores.end()
        self.assertEqual(machine.masks, {10: ALL, child: ALL})
        self.assertFalse(cores.look(), "it lends again after the end")


@unittest.skipUnless(os.name == "nt", "the rule is Windows'")
class TestThisMachine(unittest.TestCase):
    def test_its_performance_cores_are_some_of_all_or_none_where_all_are_alike(self):
        fast, every = _cores._Machine().cores
        self.assertEqual(fast & every, fast)
        self.assertTrue(fast != every or not fast)

    def test_it_reads_without_an_error(self):
        idle, on_power, full_screen = _cores._Machine().readings()
        self.assertGreaterEqual(idle, 0)
        self.assertEqual({type(on_power), type(full_screen)}, {bool})

    def test_where_the_last_input_cannot_be_read_someone_is_there(self):
        with mock.patch.object(_cores.ctypes, "WinDLL") as dlls:
            dlls.return_value.GetLastInputInfo.return_value = 0
            self.assertEqual(_cores._Machine().readings(), (0.0, True, False))


#: A program that starts itself again twice, the last with an environment of its own: each says its pid
#: once it runs, on two processors (:class:`TestWhatTheLauncherStarts`), and waits.
_TREE = """\
import ctypes, os, subprocess, sys, time
depth, folder = int(sys.argv[1]), sys.argv[2]
kernel32 = ctypes.WinDLL("kernel32")
kernel32.GetCurrentProcess.restype = ctypes.c_void_p
def on_both():
    kernel32.SetProcessAffinityMask(ctypes.c_void_p(kernel32.GetCurrentProcess()), ctypes.c_size_t(0x3))
def path(name):
    return os.path.join(folder, name)
if depth == 2:
    on_both()
if depth:
    env = {"SYSTEMROOT": os.environ["SYSTEMROOT"]} if depth == 1 else None
    subprocess.Popen([sys.executable, __file__, str(depth - 1), folder], env=env)
print("up", flush=True)
open(path(f"{depth}.tmp"), "w").write(str(os.getpid()))
os.rename(path(f"{depth}.tmp"), path(f"{depth}.pid"))
for _ in range(6000):  # minutes, where a test that failed left it
    if os.path.exists(path(f"end{depth}")):
        break
    if not depth and os.path.exists(path("widen")):
        on_both()
        os.rename(path("widen"), path("widened"))
    time.sleep(0.05)
"""


@unittest.skipUnless(os.name == "nt" and (os.cpu_count() or 1) > 1, "Windows, two processors")
class TestWhatTheLauncherStarts(unittest.TestCase):
    """Real processes, of every way a program starts without a window: down to a child's child, which
    runs already when the cores are lent and has an environment of its own."""

    def setUp(self):
        temp = ptk.TempArtifacts("app_launcher_cores", policy="scoped")
        self.addCleanup(temp.cleanup)
        self.folder = temp.dir_path()
        self.script = os.path.join(self.folder, "tree.py")
        with open(self.script, "w", encoding="utf-8") as f:
            f.write(_TREE)

        class TwoProcessors(_cores._Machine):
            """This machine as if it had two processors, one of them fast."""

            cores = (0x1, 0x3)
            idle = 0.0

            def readings(self):
                return self.idle, True, False

        self.machine = TwoProcessors()
        self.cores = _cores._FastCores(self.machine)
        self.cores.LOOK = 0.05
        patch = mock.patch.object(AppLauncher, "_cores", self.cores)
        patch.start()
        self.addCleanup(patch.stop)

    def _until(self, holds, message, seconds=60):
        end = time.monotonic() + seconds
        while not holds():
            self.assertLess(time.monotonic(), end, message)
            time.sleep(0.01)

    def _tree(self, name, start):
        """The folder of the tree that *start* started, given its arguments."""
        folder = os.path.join(self.folder, name)
        os.makedirs(folder)
        start([self.script, "2", folder])
        self.addCleanup(self._stop, folder)
        return folder

    def _stop(self, folder):
        self._end(folder)
        pids = set(self._pids(folder))
        self._until(lambda: not pids & {pid for pid, _ in AppLauncher._windows_entries()}, "it never ended")

    def _end(self, folder, *depths):
        for depth in depths or (0, 1, 2):
            open(os.path.join(folder, f"end{depth}"), "w").close()

    def _pids(self, folder):
        files = [os.path.join(folder, f"{depth}.pid") for depth in (2, 1, 0)]
        self._until(lambda: all(map(os.path.exists, files)), "the tree never stood")
        return [int(open(path).read()) for path in files]

    def _all_on(self, pids, mask, message):
        self._until(lambda: all(self.machine.mask(pid) == mask for pid in pids), message)

    def _run(self, args, **kwargs):
        """``AppLauncher.run`` beside the test, which waits for its end."""
        thread = threading.Thread(target=AppLauncher.run, args=(_PY, args), kwargs=dict(kwargs, timeout=300))
        thread.start()
        self.addCleanup(thread.join)
        return thread

    def _spawn(self, args):
        process = AppLauncher.spawn(_PY, args)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)

    def test_a_childs_child_is_lent_the_cores_and_gives_them_back(self):
        log = os.path.join(self.folder, "worker.log")
        for name, start in (
            ("run", lambda args: self._run(args, hide_window=True)),
            ("run, streamed", lambda args: self._run(args, hide_window=True, on_output=lambda line: None)),
            ("run, hidden", lambda args: self._run(args, hidden=True)),
            ("spawn", self._spawn),
            ("launch, hidden", lambda args: self.addCleanup(AppLauncher.launch(_PY, args, hidden=True).wait)),
            ("launch, to a log", lambda args: self.addCleanup(AppLauncher.launch(_PY, args, log=log).wait)),
        ):
            with self.subTest(name):
                self.machine.idle = 0.0
                folder = self._tree(name, start)
                pids = self._pids(folder)
                self._all_on(pids, 0x3, "moved with someone at the machine")
                self.machine.idle = AWAY
                self._all_on(pids, 0x1, "not lent")
                self.machine.idle = 0.0
                self._all_on(pids, 0x3, "not given back")
                self._end(folder)
                self._until(
                    lambda: self.cores.thread is None and not self.cores.jobs,
                    "the last child ended, and something still looks",
                )

    def test_a_childs_child_that_gives_itself_every_core_is_lent_the_fast_one_again(self):
        folder = self._tree("widens", self._spawn)
        pids = self._pids(folder)
        self._all_on(pids, 0x3, "moved with someone at the machine")
        self.machine.idle = AWAY
        self._all_on(pids, 0x1, "not lent")
        with self.cores._lock:  # none looks while it does so
            open(os.path.join(folder, "widen"), "w").close()
            self._until(lambda: os.path.exists(os.path.join(folder, "widened")), "it never did")
            self.assertEqual(self.machine.mask(pids[2]), 0x3)
        self._all_on(pids, 0x1, "left on every core")

    def test_a_program_that_may_show_a_window_is_left_alone(self):
        AppLauncher.run(_PY, ["-c", "pass"], timeout=120)
        self.assertEqual((self.cores.jobs, self.cores.thread), ([], None))

    def test_one_looked_after_may_start_a_program_that_leaves_its_job(self):
        """A browser does; in a job that lets none go, Windows refuses the start."""
        go = os.path.join(self.folder, "go")
        leave = (
            "import os, subprocess, sys, time\n"
            "while not os.path.exists(sys.argv[1]): time.sleep(0.01)\n"
            "flag = subprocess.CREATE_BREAKAWAY_FROM_JOB\n"
            "print(subprocess.call([sys.executable, '-c', 'pass'], creationflags=flag))"
        )
        for bound in (False, True):
            with self.subTest(bound_to_this_process=bound):
                process = AppLauncher.spawn(_PY, ["-c", leave, go], bind_lifetime=bound)
                self.assertEqual(len(self.cores.jobs), 1)
                open(go, "w").close()
                self.assertEqual(process.communicate(timeout=60)[0].split(), [b"0"])
                os.remove(go)
                self._until(lambda: self.cores.thread is None, "something still looks")

    def test_what_a_run_leaves_behind_is_looked_after_and_left_running(self):
        runs = []
        self.machine.idle = AWAY
        folder = self._tree("left behind", lambda args: runs.append(self._run(args, hide_window=True)))
        pids = self._pids(folder)
        self._all_on(pids, 0x1, "not lent")
        self._end(folder, 2)
        runs[0].join()
        self.assertEqual(self.machine.mask(pids[2]), 0x1)
        self.machine.idle = 0.0
        self._all_on(pids[1:], 0x3, "not given back")


if __name__ == "__main__":
    unittest.main()

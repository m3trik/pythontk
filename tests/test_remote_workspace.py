# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.net_utils.remote_workspace and the runner that puts an application's instance on another machine
(core_utils/operation_catalog/remote_operation_host.py).

The "other machine" is a folder of this one behind a stand-in connection: commands run for real, in this system's own
shell, and files go through the calls the SSH connection's file side has. What only a real host shows (its key, its
password) is ``test_ssh_client.py``'s.
"""

import contextlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pythontk import (
    BatchOperationHost,
    CancelScope,
    Credentials,
    FileUtils,
    Operation,
    OperationCatalog,
    OpRequest,
    RemoteOperationHost,
    RemotePaths,
    RemoteProject,
    RemoteWorkspace,
    UserConfig,
)


class LoopbackFiles:
    """The part of paramiko's ``SFTPClient`` a workspace uses, on this machine's own files."""

    def __init__(self, sent):
        self._sent = sent

    stat, lstat = staticmethod(os.stat), staticmethod(os.lstat)
    mkdir, rmdir, remove = staticmethod(os.mkdir), staticmethod(os.rmdir), staticmethod(os.remove)
    posix_rename, rename, get = staticmethod(os.replace), staticmethod(os.rename), staticmethod(shutil.copyfile)
    put, utime = staticmethod(shutil.copyfile), staticmethod(os.utime)

    def open(self, path, mode):
        file, sent = open(path, mode), self._sent

        class File:
            def set_pipelined(self, _on):
                pass

            def write(self, data):
                sent.append(len(data))
                return file.write(data)

            read = file.read

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                file.close()

        return File()

    @staticmethod
    def listdir_attr(folder):
        entries = []
        for name in sorted(os.listdir(folder)):
            info = os.stat(os.path.join(folder, name))
            entries.append(
                SimpleNamespace(filename=name, st_mode=info.st_mode, st_size=info.st_size, st_mtime=info.st_mtime)
            )
        return entries


class LoopbackClient:
    """``SSHClient``'s surface over this machine: commands in its own shell, files on its own disk."""

    host = "loopback"
    #: What its SSH server runs a line in: the system's own shell, or a Windows one set to ``powershell``.
    shell = ""
    #: Whether the connection has dropped, and no new one is to be had.
    down = False

    def __init__(self):
        self.sent, self.asked = [], []

    def connect(self):
        pass

    def disconnect(self):
        pass

    @contextlib.contextmanager
    def sftp(self):
        if self.down:
            raise ConnectionError("dropped")
        yield LoopbackFiles(self.sent)

    def execute(self, command, stream=False, use_pty=False, timeout=None, on_output=None, should_stop=None):
        # As sshd runs a command: a session of its own, in the user's shell.
        self.asked.append(command)
        proc = subprocess.Popen(
            [self.shell, "-NoProfile", "-c", command] if self.shell else command, shell=not self.shell, stdout=subprocess.PIPE, stderr=subprocess.STDOUT if stream else subprocess.PIPE,
            stdin=subprocess.DEVNULL, start_new_session=os.name != "nt",
            env={**os.environ, "COLUMNS": "80"},  # as a terminal exports it: no answer may be cut at its width
        )
        if not stream:
            out, err = proc.communicate()
            return out.decode("utf-8", "replace").strip(), err.decode("utf-8", "replace").strip(), proc.returncode

        def pump():
            for line in iter(proc.stdout.readline, b""):
                on_output(line.decode("utf-8", "replace"))

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        end = None if timeout is None else time.monotonic() + timeout
        while proc.poll() is None:
            if should_stop is not None and should_stop():
                raise InterruptedError("stopped")
            if end is not None and time.monotonic() > end:
                raise TimeoutError("Command timed out")
            time.sleep(0.05)
        reader.join(5)
        return proc.returncode


class _Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if sys.version_info >= (3, 10) else tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        base = Path(folder.name).resolve()
        self.here, self.there = base / "here", base / "there"
        self.here.mkdir()
        self.client = LoopbackClient()
        self.remote = RemoteWorkspace(self.client, str(self.there), programs={"python": sys.executable.replace("\\", "/")})
        self.said = []

    def put(self, rel, text="x", root=None):
        path = (root or self.here) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def python(self, code, *args, **options):
        return self.remote.run(["{python}", "-c", code, *args], on_output=self.said.append, **options)

    @property
    def output(self):
        return "".join(self.said).replace("\r\n", "\n")


class TestSend(_Case):
    def test_only_what_changed_travels_and_what_is_gone_goes(self):
        self.put("a.txt", "one"), self.put("sub/b.txt", "two"), self.put("sub/__pycache__/b.pyc")
        first = self.remote.send(self.here, "work")
        self.assertEqual(sorted(first.sent), ["a.txt", "sub/b.txt"])
        self.assertEqual((self.there / "work/sub/b.txt").read_text(), "two")
        self.assertEqual(self.remote.send(self.here, "work").sent, [])

        self.put("a.txt", "longer now"), (self.here / "sub/b.txt").unlink()
        self.put("work/made_there.txt", root=self.there)
        second = self.remote.send(self.here, "work")
        self.assertEqual((second.sent, second.removed), (["a.txt"], ["sub/b.txt"]))
        self.assertFalse((self.there / "work/sub/b.txt").exists())
        self.assertTrue((self.there / "work/made_there.txt").exists(), "a job's own file stays")

    def test_patterns_choose_files_and_whole_folders(self):
        for rel in ("maps/a.exr", "maps/a.png", "keep.exr", ".git/config"):
            self.put(rel)
        sent = self.remote.send(self.here, "work", include=["*.exr"]).sent
        self.assertEqual(sorted(sent), ["keep.exr", "maps/a.exr"])

    def test_a_send_that_breaks_off_is_sent_again(self):
        self.put("a.txt")
        with patch.object(LoopbackClient, "execute", return_value=("", "disk full", 1)):
            self.remote._windows = os.name == "nt"
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                self.remote.send(self.here, "work")
        self.assertEqual(self.remote.send(self.here, "work").sent, ["a.txt"])

    def test_one_file_leaves_what_another_send_put_beside_it(self):
        a, b = self.put("a.txt"), self.put("b.txt")
        self.remote.send(a, "work"), self.remote.send(b, "work")
        self.assertEqual(sorted(p.name for p in (self.there / "work").iterdir()), ["a.txt", "b.txt"])

    def test_what_a_lost_job_left_there_is_put_right(self):
        """A job that saved a scene, then timed out, brings nothing back: the next job was given its half-saved scene, and
        what that one brought back was written over the good one here."""
        scene = self.put("scene.txt", "the good one")
        self.remote.send(self.here, "work")
        for text in ("half", "the bad one!"):  # another size, and the same size at another time
            there = self.put("work/scene.txt", text, self.there)
            os.utime(there, (1.6e9, 1.6e9))
            copy = self.remote.send(self.here, "work")
            self.assertEqual((copy.sent, there.read_text()), (["scene.txt"], "the good one"))
        self.assertEqual(self.remote.fetch("work", self.here, since=copy), [])
        self.assertEqual(scene.read_text(), "the good one")

    def test_a_folder_removed_there_is_sent_whole_again(self):
        self.put("a.txt"), self.put("sub/b.txt")
        self.remote.send(self.here, "work")
        self.remote.remove("work")
        self.assertEqual(sorted(self.remote.send(self.here, "work").sent), ["a.txt", "sub/b.txt"])
        self.assertTrue((self.there / "work/sub/b.txt").is_file())

    def test_two_checkouts_take_turns_in_one_folder(self):
        for source in ("main", "worktree"):
            self.put(f"{source}/lib.py", source)
        self.put("worktree/only/new.py")
        for source in ("main", "worktree", "main"):
            self.remote.send(self.here / source, "code")
            self.assertEqual((self.there / "code/lib.py").read_text(), source)
        self.assertEqual([p.name for p in (self.there / "code").iterdir()], ["lib.py"], "the other's own is left")

    def test_several_sources_are_brought_as_one(self):
        """A project and what it reads from beside itself: gone there once it reads it no more."""
        self.put("game/a.txt"), self.put("kit/k.txt"), self.put("kit/deep/d.txt")
        whole = {"": self.here / "game", "Packages/kit": self.here / "kit"}
        copy = self.remote.send(whole, "work")
        self.assertEqual(sorted(copy.sent), ["Packages/kit/deep/d.txt", "Packages/kit/k.txt", "a.txt"])
        self.assertEqual(self.remote.send(whole, "work").sent, [])
        copy = self.remote.send(self.here / "game", "work")
        self.assertEqual((copy.sent, copy.removed), ([], ["Packages/kit/deep/d.txt", "Packages/kit/k.txt"]))
        self.assertEqual([p.name for p in (self.there / "work").iterdir()], ["a.txt"])
        # One of several places answers for its own files alone.
        self.remote.send({"game": self.here / "game", "kit": self.here / "kit"}, "side")
        (self.here / "kit/k.txt").unlink(), (self.here / "game/a.txt").unlink()
        self.assertEqual(self.remote.send({"kit": self.here / "kit"}, "side").removed, ["kit/k.txt"])
        self.assertTrue((self.there / "side/game/a.txt").exists())

    def test_what_a_pattern_leaves_out_is_not_gone(self):
        self.put("scene.txt"), self.put("maps/m.txt")
        self.remote.send(self.here, "work")
        for how in ({"include": ["scene.txt"]}, {"exclude": ["maps"]}):
            self.assertEqual(self.remote.send(self.here, "work", **how).removed, [], how)
        self.assertTrue((self.there / "work/maps/m.txt").exists())

    def test_a_name_the_machines_code_page_cannot_spell_arrives(self):
        names = ["plain.txt", "caf\u00e9.txt", f"{chr(0x265E)}/{chr(0x2603)}.txt"]  # two symbols no Windows code page has
        for name in names:
            self.put(name, name)
        self.assertEqual(sorted(self.remote.send(self.here, "work").sent), sorted(names))
        for name in names:
            self.assertEqual((self.there / "work" / name).read_text(encoding="utf-8"), name)
        self.assertEqual(self.remote.send(self.here, "work").sent, [])

    def test_what_a_machine_keeps_for_itself_is_sent_again_only_once_it_changes_here(self):
        self.put("lock.json", "here"), self.put("a.txt")
        self.remote.send(self.here, "work", stays=["/lock.json"])
        there = self.put("work/lock.json", "its own", self.there)
        self.assertEqual(self.remote.send(self.here, "work", stays=["/lock.json"]).sent, [])
        self.assertEqual(there.read_text(), "its own")
        self.put("lock.json", "changed here")
        self.assertEqual(self.remote.send(self.here, "work", stays=["/lock.json"]).sent, ["lock.json"])
        self.assertEqual(there.read_text(), "changed here")

    def test_a_tree_is_listed_there_in_one_command(self):
        """A connection's round trip is a hundredth of a second and more: thousands of files are never asked one by one."""
        for n in range(30):
            self.put(f"d{n}/e/{n}.txt")
        self.remote.send(self.here, "work")
        self.client.asked.clear()
        with patch.object(LoopbackFiles, "listdir_attr", side_effect=AssertionError("asked folder by folder")):
            copy = self.remote.send(self.here, "work")
            self.assertEqual((copy.sent, copy.kept, len(self.client.asked)), ([], 30, 1))
            self.assertEqual(self.remote.fetch("work", self.here, since=copy), [])

    def test_a_machine_that_cannot_list_in_one_go_is_asked_folder_by_folder(self):
        self.put("a.txt"), self.put("sub/b.txt")
        self.remote.send(self.here, "work")
        with patch.object(RemoteWorkspace, "_LIST", "exit 3"), patch.object(RemoteWorkspace, "_LIST_WINDOWS", "exit 3"):
            self.put("work/sub/b.txt", "changed there", self.there)
            self.assertEqual(self.remote.send(self.here, "work").sent, ["sub/b.txt"])

    def test_a_file_gone_since_it_was_listed_is_no_failure(self):
        """A tree others work in: a part-written file is there one moment and renamed the next."""
        self.put("a.txt"), self.put("b.part")
        scan = RemoteWorkspace._scan

        def scanned(*args):
            found = scan(*args)
            (self.here / "b.part").unlink()
            return found

        with patch.object(RemoteWorkspace, "_scan", staticmethod(scanned)):
            self.assertEqual(self.remote.send(self.here, "work").sent, ["a.txt"])


class TestAFileThatGrowsAsItIsSent(_Case):
    """A log another program writes: listed at one size, packed at the next."""

    def setUp(self):
        super().setUp()
        self.log = self.put("run.log", "1")
        self.put("scene.txt", "s")
        scan = RemoteWorkspace._scan

        def scanned(*args):
            found = scan(*args)
            self.log.write_text("1 and a line more")
            return found

        grows = patch.object(RemoteWorkspace, "_scan", staticmethod(scanned))
        grows.start()
        self.addCleanup(grows.stop)

    def test_it_is_known_as_it_was_packed(self):
        for name in ("run.log", f"{chr(0x2603)}.log"):  # in the archive, and by itself
            with self.subTest(name=ascii(name)):
                self.log = self.put(name, "1")
                copy = self.remote.send(self.here, "work")
                self.assertEqual(copy.files[name][0], (self.there / "work" / name).stat().st_size)
                self.log.write_text("1 and a line more, and another")  # here, as the job runs
                made = self.put("work/map.exr", "the job's " + ascii(name), self.there)
                self.assertEqual([os.path.basename(p) for p in self.remote.fetch("work", self.here, since=copy)], [made.name])

    def test_a_job_that_changed_it_there_is_no_conflict(self):
        copy = self.remote.send(self.here, "work")
        self.put("work/run.log", "the job's own", self.there)
        self.assertEqual(self.remote.fetch("work", self.here, since=copy), [str(self.log)])
        self.assertEqual(self.log.read_text(), "the job's own")

    def test_a_version_too(self):
        copy = self.remote.send_version(self.here, "code")
        self.assertEqual(copy.files["run.log"][0], Path(copy.path, "run.log").stat().st_size)


class TestSendVersion(_Case):
    """A folder no later send changes, for what a job reads as long as it runs."""

    def setUp(self):
        super().setUp()
        self.put("lib/a.py", "a"), self.put("lib/b.py", "b"), self.put("lib/__pycache__/a.pyc")

    def send(self):
        return self.remote.send_version(self.here, "code")

    def aged(self, copy, hours=2.0):
        """*copy*'s folder, last asked for *hours* ago."""
        stood = time.time() - hours * 3600
        os.utime(copy.path, (stood, stood))
        return Path(copy.path)

    def test_one_a_job_added_a_file_to_is_that_jobs(self):
        """The next job found what an earlier one had made, as if it stood here; what Python keeps of its code is none."""
        first = self.send()
        self.put("lib/__pycache__/b.pyc", root=Path(first.path))
        self.assertEqual(self.send().path, first.path)
        self.put("lib/made.txt", root=Path(first.path))
        second = self.send()
        self.assertNotEqual(second.path, first.path)
        self.assertEqual([p.name for p in sorted(Path(second.path, "lib").iterdir())], ["a.py", "b.py"])
        self.assertEqual(self.send().path, second.path)

    def test_a_read_only_file_is_a_job_s_to_write_there(self):
        read_only = self.put("lib/a.py", "a")
        os.chmod(read_only, stat.S_IREAD)
        self.addCleanup(os.chmod, read_only, stat.S_IWRITE | stat.S_IREAD)
        self.assertTrue(os.access(Path(self.send().path, "lib/a.py"), os.W_OK))

    def test_a_later_send_leaves_an_earlier_one_as_it_was(self):
        first = self.send()
        self.assertEqual(sorted(first.sent), ["lib/a.py", "lib/b.py"])
        self.put("lib/b.py", "changed"), self.put("lib/c.py", "new")
        (self.here / "lib/a.py").unlink()
        second = self.send()
        self.assertEqual(sorted(second.sent), ["lib/b.py", "lib/c.py"])
        self.assertEqual(sorted(p.name for p in Path(second.path, "lib").iterdir()), ["b.py", "c.py"])
        self.assertEqual({p.name: p.read_text() for p in Path(first.path, "lib").iterdir()}, {"a.py": "a", "b.py": "b"})

    def test_what_another_one_holds_is_copied_there_and_the_same_is_the_same_folder(self):
        first = self.send()
        self.put("lib/b.py", "changed")
        second = self.send()
        self.assertEqual((second.sent, second.kept), (["lib/b.py"], 1), "the rest was there")
        a, b = (os.stat(os.path.join(copy.path, "lib/a.py")) for copy in (first, second))
        self.assertEqual(int(a.st_mtime), int(b.st_mtime))
        self.assertNotEqual((a.st_dev, a.st_ino), (b.st_dev, b.st_ino), "a file of its own: a job may write into it")
        again = self.send()
        self.assertEqual((again.path, again.sent, again.kept), (second.path, [], 2))
        # Another checkout between the two costs neither a thing.
        self.put("lib/a.py", "a", self.here.parent / "other")
        self.remote.send_version(self.here.parent / "other", "code")
        self.assertEqual(self.send().sent, [])

    def test_one_a_job_wrote_into_is_left_to_it(self):
        first = self.send()
        Path(first.path, "lib/a.py").write_text("a job's own")
        self.put("lib/log.txt", "a job's", Path(first.path))
        second = self.send()
        self.assertNotEqual(second.path, first.path)
        self.assertEqual(second.sent, ["lib/a.py"])
        self.assertEqual(Path(second.path, "lib/a.py").read_text(), "a")
        self.assertFalse(Path(second.path, "lib/log.txt").exists())
        self.assertEqual(Path(first.path, "lib/a.py").read_text(), "a job's own")
        self.assertEqual(self.send().path, second.path)

    def test_a_send_that_broke_off_is_never_taken_for_whole(self):
        with patch.object(RemoteWorkspace, "_bring", side_effect=OSError("dropped")), self.assertRaises(OSError):
            self.send()
        copy = self.send()
        self.assertEqual(sorted(copy.sent), ["lib/a.py", "lib/b.py"])
        self.assertEqual(sorted(p.name for p in Path(copy.path, "lib").iterdir()), ["a.py", "b.py"])

    def test_several_sources_stand_side_by_side(self):
        self.put("two.py", "2", self.here.parent / "other")
        copy = self.remote.send_version({"one": self.here / "lib", "two": self.here.parent / "other"}, "code")
        self.assertEqual(sorted(copy.sent), ["one/a.py", "one/b.py", "two/two.py"])

    def test_one_goes_once_nothing_asked_for_it_in_a_while_and_no_job_reads_it(self):
        read, idle, fresh = [], [], []
        for n, kept in enumerate((read, idle, fresh)):
            self.put("lib/b.py", "b" * (n + 2))
            kept.append(self.send())
        other = self.put("code/notes/mine.txt", root=self.there)
        os.utime(other.parent, (0, 0))
        later = []

        def begun(_text):
            if not later:
                later.append(None)
                self.aged(read[0]), self.aged(idle[0])
                self.put("lib/b.py", "the next one")
                later.append(self.send())
                go.write_text("")

        go = self.here.parent / "go"
        code = "import os, sys, time; print('up', flush=True); any(os.path.exists(sys.argv[1]) or time.sleep(0.1) for _ in range(600))"
        self.assertEqual(self.remote.run(["{python}", "-c", code, str(go)], on_output=begun, uses=[read[0].path]), 0)
        self.assertTrue(Path(read[0].path, "lib/b.py").exists(), "a job was reading it")
        self.assertFalse(Path(idle[0].path).exists())
        self.assertTrue(Path(fresh[0].path).exists())
        self.assertTrue(other.exists(), "no version: another's folder")
        self.assertEqual(sorted(p.name for p in (self.there / "code").iterdir()),
                         sorted(["notes", *(os.path.basename(c.path) for c in (read[0], fresh[0], later[1]))]))
        # The job over, its caller may read what it left: the hour starts again.
        self.put("lib/b.py", "one more still")
        self.send()
        self.assertTrue(Path(read[0].path).exists())


class TestRun(_Case):
    def test_arguments_environment_folder_and_exit_code_arrive_as_given(self):
        code = "import os,sys; print(sys.argv[1:]); print(os.environ['A']); print(os.getcwd()); sys.exit(7)"
        args = ["two words", "100%", 'say "hi"', "a&b", "caret^"]
        self.remote.env["A"] = "{root}/x %PATH%"
        self.assertEqual(self.python(code, *args, cwd="work"), 7)
        argv, a, cwd = self.output.splitlines()[:3]
        self.assertEqual(argv, repr(args))
        self.assertEqual(a, self.remote.root + "/x %PATH%")
        self.assertEqual(os.path.normcase(cwd), os.path.normcase(str(self.there / "work")))
        self.assertEqual(list((self.there / ".jobs").iterdir()), [], "its script is removed")

    def test_a_folder_with_a_percent_sign_is_entered(self):
        for folder in ("50%done", "a %PATH% b"):
            with self.subTest(folder):
                self.said.clear()
                self.assertEqual(self.python("import os; print(os.getcwd())", cwd=folder), 0)
                self.assertEqual(os.path.basename(self.output.strip()), folder)

    @unittest.skipUnless(os.name == "nt", "sh carries one")
    def test_a_line_break_windows_would_cut_the_command_at_is_refused(self):
        with self.assertRaisesRegex(ValueError, "line break"):
            self.python("print(1)\nprint(2)")

    def test_a_value_of_the_environment_arrives_whatever_it_holds(self):
        values = {"A": 'v"&echo INJECTED&"', "B": " a ^ b% | <x> (y)! ", "C": "caf\u00e9"}
        self.python("import os; print(ascii([os.environ[k] for k in 'ABC']))", env=values)
        self.assertEqual(self.output.splitlines(), [ascii(list(values.values()))])

    @unittest.skipUnless(os.name == "nt", "sh carries one")
    def test_a_line_break_in_a_value_is_refused(self):
        with self.assertRaisesRegex(ValueError, "line break"):
            self.python("print(1)", env={"A": "one\ntwo"})

    def test_a_line_of_the_shell_runs_as_one(self):
        self.assertEqual(self.remote.run("echo one&& echo two", on_output=self.said.append), 0)
        self.assertEqual(self.output.split(), ["one", "two"])

    def test_temp_files_stay_in_the_workspace(self):
        self.python("import tempfile; print(tempfile.gettempdir())")
        self.assertTrue(os.path.samefile(self.output.strip(), self.there / ".tmp"))

    def test_a_jobs_big_temp_files_stay_there_too_whatever_its_machine_names(self):
        with patch.dict(os.environ, {"PYTHONTK_LARGE_TEMP_ROOT": "elsewhere"}):
            self.python("import os; print(os.environ['PYTHONTK_LARGE_TEMP_ROOT'])")
        self.assertEqual(Path(self.output.strip()), self.there / ".tmp" / "ptk")

    def _ends(self, error, **how):
        """A command that writes for as long as it lives has ended, child and all, once `run` raised *error*."""
        beat = self.there / "beat.txt"
        child = self.put("child.py", "import time,sys\nwhile True:\n open(sys.argv[1],'a').write('.'); time.sleep(.05)")
        parent = "import subprocess,sys; subprocess.run([sys.executable,sys.argv[1],sys.argv[2]])"
        with self.assertRaises(error):
            self.python(parent, str(child), str(beat), **how)
        time.sleep(0.5)
        size = beat.stat().st_size
        time.sleep(0.5)
        self.assertEqual(beat.stat().st_size, size, "still running after the stop")

    def test_a_timeout_ends_it_there_with_what_it_started(self):
        self._ends(TimeoutError, timeout=15)

    def test_a_caller_can_stop_it(self):
        self._ends(InterruptedError, should_stop=lambda: (self.there / "beat.txt").exists())

    def test_a_dropped_connection_ends_it_there_and_is_said(self):
        def dropped():
            if (self.there / "beat.txt").exists():
                raise ConnectionError("dropped")

        self._ends(ConnectionError, should_stop=dropped)
        self.assertEqual(self.remote.jobs(), [])

    def test_a_connection_that_drops_as_it_ends_costs_no_exit_code(self):
        def on_output(_text):
            self.client.down = True

        self.assertEqual(self.remote.run(["{python}", "-c", "import sys; print(1); sys.exit(7)"], on_output=on_output), 7)

    def test_a_job_that_was_not_ended_stays_listed(self):
        started = self.there / "started.txt"
        code = "import sys,time; open(sys.argv[1],'w').close(); time.sleep(600)"
        with patch.object(RemoteWorkspace, "_kill", side_effect=RuntimeError("it still runs")):
            with self.assertRaises(InterruptedError), self.assertLogs("pythontk.net_utils.remote_workspace", "WARNING"):
                self.python(code, str(started), should_stop=started.exists)
            (job,) = self.remote.jobs()
            with self.assertRaisesRegex(RuntimeError, "still runs"):
                self.remote.stop(job)
        self.remote.stop(job)
        self.assertEqual(self.remote.jobs(), [])

    def test_a_job_that_ended_with_no_caller_is_no_job(self):
        """And the number it wrote is another program's by now: that one is never ended in its place."""
        name = "0" * 32 + (".cmd" if os.name == "nt" else ".sh")
        self.put(".jobs/" + name, "", self.there)
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
        self.addCleanup(other.wait), self.addCleanup(other.kill)
        self.put(".jobs/" + name + ".pid", str(other.pid), self.there)
        self.assertEqual(self.remote.jobs(), [])
        with self.assertRaisesRegex(ValueError, "no job"):
            self.remote.stop(name)
        self.remote._kill(str(self.there / ".jobs" / name).replace(os.sep, "/"))
        self.assertIsNone(other.poll())

    def test_a_job_that_lost_its_caller_is_listed_and_ended(self):
        self.assertEqual(self.remote.jobs(), [])
        beat, lost = self.there / "beat.txt", []
        code = "import time,sys\nwhile True:\n open(sys.argv[1],'a').write('.'); time.sleep(.05)"

        def caller():
            try:
                self.python("exec(%r)" % code, str(beat))
            except Exception as exc:
                lost.append(exc)

        thread = threading.Thread(target=caller, daemon=True)
        thread.start()
        end = time.monotonic() + 20
        while not beat.exists() and time.monotonic() < end:
            time.sleep(0.05)
        jobs = self.remote.jobs()
        self.assertEqual(len(jobs), 1)
        with self.assertRaisesRegex(ValueError, "no job"):
            self.remote.stop("another.cmd")
        self.remote.stop(jobs[0])
        thread.join(20)
        self.assertEqual(self.remote.jobs(), [])
        size = beat.stat().st_size
        time.sleep(0.5)
        self.assertEqual(beat.stat().st_size, size, "still running after the stop")

    def test_a_lost_job_is_ended_by_the_folder_it_works_in_and_no_other_is(self):
        code, ends = "import time; print('up', flush=True); time.sleep(600)", []

        class Another(RemoteWorkspace):
            _caller = staticmethod(lambda: "someone@another")

        def job(folder, remote):
            def run():
                with contextlib.suppress(Exception):
                    ends.append(remote.run(["{python}", "-c", code], on_output=self.said.append, uses=[folder]))

            before = self.output.count("up")
            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            end = time.monotonic() + 120
            while self.output.count("up") == before and time.monotonic() < end:
                time.sleep(0.05)
            return thread

        another = Another(self.client, str(self.there), programs=self.remote.programs)
        lost, beside, others = job("work", self.remote), job("work-2", self.remote), job("theirs", another)
        self.assertEqual(len(self.remote.jobs()), 3)
        (ended,) = self.remote.end_lost("work")
        lost.join(20)
        self.assertNotIn(ended, self.remote.jobs())
        self.assertEqual(self.remote.end_lost("work"), [])
        with self.assertRaisesRegex(RuntimeError, "someone@another"):
            self.remote.end_lost("theirs")
        self.assertEqual(len(self.remote.jobs()), 2)
        for each in self.remote.jobs():
            self.remote.stop(each)
        beside.join(20), others.join(20)
        self.assertEqual(self.remote.end_lost("theirs"), [])

    @unittest.skipUnless(os.name == "nt", "a connection to any other host has the screen it has")
    def test_a_job_with_a_screen_runs_as_any_other_and_leaves_nothing(self):
        """Its arguments, environment, folder, output and exit code arrive as given; its task goes with it."""
        if b"explorer.exe" not in subprocess.run(["tasklist"], capture_output=True).stdout.lower():
            self.skipTest("no one is signed in on this machine")
        code = "import os,sys; print(sys.argv[1:]); print(os.environ['A']); print(os.path.basename(os.getcwd())); sys.exit(7)"
        args = ["two words", "100%", 'say "hi"', "a&b", "caret^"]
        self.assertEqual(self.python(code, *args, cwd="work", env={"A": "1"}, screen=True), 7)
        self.assertEqual(self.output.splitlines(), [repr(args), "1", "work"])
        self.assertEqual(list((self.there / ".jobs").iterdir()), [], "its files are removed")
        self._ends(InterruptedError, should_stop=lambda: (self.there / "beat.txt").exists(), screen=True)
        self.assertEqual(self._tasks(), "", "no scheduled task stays, ended or stopped")
        # One the session never starts: it is given up, and said.
        never = RemoteWorkspace._ON_SCREEN.replace("conhost.exe", "no_such_program.exe")
        with patch.object(RemoteWorkspace, "_ON_SCREEN", never), patch.object(RemoteWorkspace, "_START_WAIT", 2):
            self.said.clear()
            self.assertEqual(self.python("print(1)", screen=True, timeout=120), 1)
        self.assertIn("never started", self.output)
        self.assertEqual(self._tasks(), "")

    def _tasks(self):
        """The scheduled tasks of this workspace's jobs (another session's may run beside this one)."""
        ask = "(Get-ScheduledTask | Where-Object { $_.Actions.Arguments -like '*%s*' }).TaskName" % self.there
        return subprocess.run(["powershell", "-NoProfile", "-Command", ask], capture_output=True, text=True).stdout.strip()

    def test_an_empty_value_unsets_what_the_host_sets(self):
        """A variable the host's user keeps for their own sessions can be taken away from a job."""
        with patch.dict(os.environ, HOSTS_OWN="1"):
            self.python("import os; print(repr(os.environ.get('HOSTS_OWN') or None))", env={"HOSTS_OWN": ""})
        self.assertEqual(self.output.strip(), "None")


@unittest.skipUnless(os.name == "nt", "a Windows machine's SSH server is set to one shell or the other")
class TestPowerShellAnswersTheConnection(_Case):
    """The other shell a Windows SSH server may run a line in, and a workspace whose path holds a space."""

    def setUp(self):
        super().setUp()
        self.there = self.there.parent / "over there (2)"
        self.client.shell = "powershell"
        self.remote = RemoteWorkspace(self.client, str(self.there), {"PYTHONUTF8": "1"}, self.remote.programs)

    def test_a_job_is_sent_run_and_brought_back(self):
        self.put("a.txt", "one"), self.put("it's/b.txt", "two")
        copy = self.remote.send(self.here, "the work")
        self.assertEqual((self.there / "the work/it's/b.txt").read_text(), "two")
        code = "import sys; open('made.txt','w').write(sys.argv[1]); print(sys.argv[1]); sys.exit(7)"
        self.assertEqual(self.python(code, 'caf\u00e9 "$x" & y', cwd="the work"), 7, self.output)
        self.assertEqual(self.output.strip(), 'caf\u00e9 "$x" & y')
        self.assertEqual([os.path.basename(p) for p in self.remote.fetch("the work", self.here, since=copy)], ["made.txt"])

    def test_a_job_is_listed_and_ended(self):
        beat, said = self.there / "beat.txt", []

        def stop():
            if not beat.exists():
                return False
            said.append(self.remote.jobs())
            return True

        code = "exec(%r)" % "import time,sys\nwhile True:\n open(sys.argv[1],'a').write('.'); time.sleep(.05)"
        with self.assertRaises(InterruptedError):
            self.python(code, str(beat), should_stop=stop)
        self.assertEqual([len(jobs) for jobs in said], [1])
        self.assertEqual(self.remote.jobs(), [])
        size = beat.stat().st_size
        time.sleep(0.5)
        self.assertEqual(beat.stat().st_size, size, "still running after the stop")


class TestFetch(_Case):
    def test_everything_or_what_a_pattern_names_comes_back_once(self):
        self.put("out/a.exr", "a", self.there), self.put("out/sub/b.txt", "b", self.there)
        landed = self.remote.fetch("out", self.here, include=["*.exr"])
        self.assertEqual(landed, [str(self.here / "a.exr")])
        self.remote.fetch("out", self.here)
        self.assertEqual((self.here / "sub/b.txt").read_text(), "b")
        with patch.object(LoopbackFiles, "get", side_effect=AssertionError("fetched again")):
            self.assertEqual(len(self.remote.fetch("out", self.here)), 2)

    def test_since_a_send_only_what_the_job_made_comes_back(self):
        self.put("in.txt"), self.put("scene.txt", "before")
        copy = self.remote.send(self.here, "work")
        self.put("work/scene.txt", "after the job", self.there), self.put("work/maps/m.exr", "m", self.there)
        landed = self.remote.fetch("work", self.here, since=copy)
        self.assertEqual(sorted(os.path.basename(p) for p in landed), ["m.exr", "scene.txt"])
        self.assertEqual((self.here / "scene.txt").read_text(), "after the job")

    def test_what_came_back_is_shared_from_then_on(self):
        """Seen 12-25: a job's maps, deleted here, came back with the next job's; the ones kept were sent again."""
        self.put("scene.txt")
        copy = self.remote.send(self.here, "work")
        self.put("work/maps/old.exr", "o", self.there), self.put("work/maps/kept.exr", "k", self.there)
        self.remote.fetch("work", self.here, since=copy)
        (self.here / "maps" / "old.exr").unlink()
        copy = self.remote.send(self.here, "work")
        self.assertEqual((copy.sent, copy.removed), ([], ["maps/old.exr"]))
        self.assertEqual([p.name for p in (self.there / "work" / "maps").iterdir()], ["kept.exr"])
        self.assertEqual(self.remote.fetch("work", self.here, since=copy), [])

    def test_a_file_changed_on_both_sides_is_never_written_over(self):
        self.put("scene.txt", "before")
        copy = self.remote.send(self.here, "work")
        self.put("work/scene.txt", "after the job", self.there), self.put("scene.txt", "edited here")
        self.put("work/new.txt", root=self.there)
        with self.assertRaisesRegex(FileExistsError, "scene.txt"):
            self.remote.fetch("work", self.here, since=copy)
        self.assertEqual((self.here / "scene.txt").read_text(), "edited here")
        self.assertFalse((self.here / "new.txt").exists(), "all of it, or none")

    def test_what_an_earlier_job_left_is_not_this_ones(self):
        self.put("scene.txt"), self.put("work/lost_run.txt", root=self.there)
        copy = self.remote.send(self.here, "work")
        self.put("work/maps/new.exr", root=self.there)
        landed = self.remote.fetch("work", self.here, since=copy)
        self.assertEqual([os.path.basename(p) for p in landed], ["new.exr"])
        self.assertFalse((self.here / "lost_run.txt").exists())
        self.put("work/maps/newer.exr", root=self.there)
        landed = self.remote.fetch("work/maps", self.here / "maps", since=copy)
        self.assertEqual(sorted(os.path.basename(p) for p in landed), ["new.exr", "newer.exr"], "a part of what was sent")

    def test_a_scene_sent_alone_gets_its_maps_back_each_time(self):
        """A map from before, never sent, is no edit made here while the job ran: a second bake was refused for the first
        one's map."""
        self.put("scene.txt"), self.put("maps/m.exr", "an older bake, made here")
        for bake in ("one", "the second"):
            copy = self.remote.send(self.here, "work", include=["scene.txt"])
            self.assertEqual(copy.removed, [])
            self.put("work/maps/m.exr", bake, self.there)
            self.remote.fetch("work", self.here, since=copy)
            self.assertEqual((self.here / "maps/m.exr").read_text(), bake)
        self.put("work/maps/m.exr", "a third", self.there), self.put("maps/m.exr", "painted here meanwhile")
        with self.assertRaisesRegex(FileExistsError, "m.exr"):
            self.remote.fetch("work", self.here, since=copy)

    def test_one_jobs_own_folder_comes_home_as_a_run_here_writes(self):
        """*once*: what it made is written over what stands here; what it left as it was sent never comes back."""
        self.put("read.txt"), self.put("over.txt", "sent")
        copy = self.remote.send(self.here, "work", include=["read.txt", "over.txt"])
        self.put("work/over.txt", "by the job", self.there), self.put("work/new.txt", "by the job", self.there)
        self.put("over.txt", "here meanwhile"), self.put("new.txt", "here before"), self.put("read.txt", "edited here")
        landed = self.remote.fetch("work", self.here, since=copy, once=True)
        self.assertEqual(sorted(os.path.basename(p) for p in landed), ["new.txt", "over.txt"])
        texts = [(self.here / name).read_text() for name in ("over.txt", "new.txt", "read.txt")]
        self.assertEqual(texts, ["by the job", "by the job", "edited here"])

    def test_what_one_job_made_is_written_over_a_file_of_its_size_and_second(self):
        """A short run writes as much as stood here, within a second of it: a map was left as it was before the bake."""
        self.put("read.txt")
        copy = self.remote.send(self.here, "work", include=["read.txt"])
        made, before = self.put("work/map.txt", "new", self.there), self.put("map.txt", "old")
        for path in (made, before):
            os.utime(path, (1_700_000_000, 1_700_000_000))
        self.remote.fetch("work", self.here, since=copy, once=True)
        self.assertEqual(before.read_text(), "new")

    def test_a_folder_removed_there_leaves_no_note_of_what_was_sent(self):
        self.put("a.txt")
        self.remote.send(self.here, "work")
        self.assertTrue(list((self.there / self.remote._SENT).iterdir()))
        self.remote.remove("work")
        self.assertEqual(list((self.there / self.remote._SENT).iterdir()), [])

    def test_the_same_file_on_both_sides_is_no_conflict(self):
        copy = self.remote.send(self.put("scene.txt"), "work")
        for path in (self.put("made.txt"), self.put("work/made.txt", root=self.there)):
            os.utime(path, (1.7e9, 1.7e9))
        self.assertEqual(self.remote.fetch("work", self.here, since=copy), [str(self.here / "made.txt")])

    def test_what_a_job_deleted_is_named_and_stays_here(self):
        self.put("a.txt"), self.put("old.txt"), self.put("cache/c.txt")
        copy = self.remote.send(self.here, "work")
        os.replace(self.there / "work/old.txt", self.there / "work/renamed.txt")
        (self.there / "work/cache/c.txt").unlink()
        landed = self.remote.fetch("work", self.here, since=copy, exclude=["cache"])
        self.assertEqual((landed, landed.removed), ([str(self.here / "renamed.txt")], ["old.txt"]))
        self.assertTrue((self.here / "old.txt").exists())
        self.assertEqual(sorted(self.remote.send(self.here, "work").sent), ["cache/c.txt", "old.txt"])


class TestFetchIsWholeOrNothing(_Case):
    def setUp(self):
        super().setUp()
        for name in "abc":
            self.put(name + ".txt", "old")
        self.copy = self.remote.send(self.here, "work")
        for name in "abc":
            self.put(f"work/{name}.txt", "baked there", self.there)
        self.put("work/new/map.exr", "light", self.there)

    def held(self):
        return {p.relative_to(self.here).as_posix(): p.read_text() for p in self.here.rglob("*") if p.is_file()}

    def fetch(self, **patched):
        with patch.multiple(LoopbackFiles, **{name: staticmethod(it) for name, it in patched.items()}) if patched else contextlib.nullcontext():
            return self.remote.fetch("work", self.here, since=self.copy)

    def test_a_file_here_named_like_a_part_is_left_alone(self):
        """``<file>.part`` and ``<file>.was.part`` are names a person's own file may have."""
        mine = {"b.txt.part": "mine", "a.txt.was.part": "mine too"}
        for name, text in mine.items():
            self.put(name, text)

        def get(source, target):
            if source.endswith("b.txt"):
                raise ConnectionError("dropped")
            shutil.copyfile(source, target)

        with self.assertRaises(ConnectionError):
            self.fetch(get=get)
        self.assertEqual({name: self.held().get(name) for name in mine}, mine)
        self.fetch()
        self.assertEqual({name: self.held().get(name) for name in mine}, mine)
        self.assertEqual(self.held()["a.txt"], "baked there")

    def test_a_file_there_named_like_a_part_comes_as_itself(self):
        self.put("work/a.txt.part", "a part there", self.there)
        self.fetch()
        self.assertEqual((self.held()["a.txt"], self.held()["a.txt.part"]), ("baked there", "a part there"))

    def test_a_name_that_leads_out_of_the_folder_is_refused(self):
        """What a host calls a file never says where on this machine it goes."""
        outside = ["../out.txt", "new/../../out.txt"] + ([r"a\..\..\out.txt", "C:out.txt"] if os.name == "nt" else [])
        for name in outside:
            with self.subTest(name), patch.object(RemoteWorkspace, "_listing", return_value={name: [1, 1]}):
                with self.assertRaisesRegex(ValueError, "outside"):
                    self.remote.fetch("work", self.here)

    def test_a_file_saved_here_as_the_rest_comes_is_never_written_over(self):
        saved = []

        def get(source, target):
            if not saved:
                saved.append((self.here / "b.txt").write_text("a person's edit"))
            shutil.copyfile(source, target)

        with self.assertRaisesRegex(FileExistsError, "b.txt"):
            self.fetch(get=get)
        self.assertEqual(self.held(), {"a.txt": "old", "b.txt": "a person's edit", "c.txt": "old"})

    def test_a_connection_that_drops_partway_leaves_all_as_it_was(self):
        came = []

        def get(source, target):
            came.append(source)
            if len(came) == 3:
                raise ConnectionError("dropped")
            shutil.copyfile(source, target)

        with self.assertRaises(ConnectionError):
            self.fetch(get=get)
        self.assertEqual(self.held(), {"a.txt": "old", "b.txt": "old", "c.txt": "old"})
        self.assertEqual(len(self.fetch()), 4)
        self.assertEqual(self.held(), {**{f"{n}.txt": "baked there" for n in "abc"}, "new/map.exr": "light"})

    def test_a_file_that_will_not_be_replaced_leaves_all_as_it_was(self):
        real = FileUtils.replace_file

        def replace(source, target):
            if os.path.basename(target) == "c.txt":
                raise PermissionError(13, "held open", target)
            real(source, target)

        def held_open(source, target):  # its own way back is another matter
            (real if source.endswith(".was.part") else replace)(source, target)

        with patch.object(FileUtils, "replace_file", staticmethod(held_open)), self.assertRaises(PermissionError):
            self.fetch()
        self.assertEqual(self.held(), {"a.txt": "old", "b.txt": "old", "c.txt": "old"})

    def test_a_file_that_may_not_be_written_leaves_all_as_it_was(self):
        locked = self.here / "b.txt"
        locked.chmod(0o444)
        self.addCleanup(locked.chmod, 0o666)
        if os.access(locked, os.W_OK):
            self.skipTest("this user writes any file")
        with self.assertRaisesRegex(PermissionError, "b.txt"):
            self.fetch()
        self.assertEqual(self.held(), {"a.txt": "old", "b.txt": "old", "c.txt": "old"})

    def test_a_record_that_will_not_be_written_costs_no_file(self):
        with patch.object(RemoteWorkspace, "_write", side_effect=ConnectionError("dropped")):
            self.assertEqual(len(self.fetch()), 4)
        self.assertEqual(self.held()["a.txt"], "baked there")

    def test_what_a_caller_does_to_a_file_is_done_before_it_takes_its_place(self):
        seen = []

        def prepare(path):
            seen.append((self.here / "a.txt").read_text())
            Path(path).write_text("told anew")

        self.remote.fetch("work", self.here, include=["a.txt"], since=self.copy, prepare=prepare)
        self.assertEqual((seen, self.held()["a.txt"]), (["old"], "told anew"))


class TestRemove(_Case):
    def test_only_what_is_inside_the_workspace(self):
        self.put("runs/one/a.txt", root=self.there), self.put("runs/two/a.txt", root=self.there)
        self.remote.remove("runs/one"), self.remote.remove("runs/never")
        self.assertEqual([p.name for p in (self.there / "runs").iterdir()], ["two"])
        self.put("runs/two.log", root=self.there)
        self.remote.remove("runs/two.log")
        self.assertEqual([p.name for p in (self.there / "runs").iterdir()], ["two"], "a file goes too")
        for path in ("", ".", "..", "runs/../..", str(self.here)):
            with self.subTest(path), self.assertRaises(ValueError):
                self.remote.remove(path)
        self.assertTrue(self.here.exists())


    def test_what_was_kept_long_enough_goes(self):
        for name, days in (("old", 5), ("new", 1)):
            stood = time.time() - days * 86400
            self.put(f"runs/{name}/a.txt", root=self.there)
            os.utime(self.there / "runs" / name, (stood, stood))
        self.assertEqual(self.remote.remove_old("runs", 3), ["old"])
        self.assertEqual([p.name for p in (self.there / "runs").iterdir()], ["new"])
        self.assertEqual(self.remote.remove_old("never", 3), [])

    def test_one_that_will_not_go_keeps_no_other_and_stops_nobody(self):
        """A program there holds a file of it open, or another caller cleans up at the same moment."""
        for name in ("held", "old", "taken"):
            self.put(f"runs/{name}/a.txt", root=self.there), self.put(f"runs/{name}/b.txt", root=self.there)
            os.utime(self.there / "runs" / name, (0, 0))

        def remove(path):
            if "/held/" in path:
                raise PermissionError(13, "held open", path)
            if "/taken/" in path:
                shutil.rmtree(os.path.dirname(path))
            os.remove(path)

        with patch.object(LoopbackFiles, "remove", staticmethod(remove)):
            self.assertIn("old", self.remote.remove_old("runs", 3))
        self.assertEqual([p.name for p in (self.there / "runs").iterdir()], ["held"])


class TestHosts(unittest.TestCase):
    def test_a_machine_is_named_in_the_users_settings(self):
        settings = {"box": {"host": "box.local", "user": "me", "root": "D:\\jobs\\", "env": {"A": "1"}, "programs": {"app": "m"}}}
        with patch.object(UserConfig, "load_file", return_value=settings), patch(
            "pythontk.net_utils.remote_workspace.SSHClient"
        ) as client:
            box = RemoteWorkspace.named("box")
            self.assertEqual((box.root, box.env, box.programs), ("D:/jobs", {"A": "1"}, {"app": "m"}))
            self.assertEqual(client.call_args.args, ("box.local",))
            with self.assertRaisesRegex(KeyError, "box"):
                RemoteWorkspace.named("other")

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows'")
    def test_a_password_powershell_encrypted_is_read(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "secret")
            made = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "ConvertTo-SecureString 'p%%ss w\u00f6rd' -AsPlainText -Force | ConvertFrom-SecureString | Out-File '%s'" % path],
                capture_output=True, text=True, timeout=120,
                # Under PowerShell 7 this names that one's modules, which this one cannot load.
                env={k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"},
            )
            self.assertTrue(os.path.isfile(path), made.stderr)
            self.assertEqual(Credentials.read_secure_string(path), "p%ss w\u00f6rd")


class TestRemoteOperationHost(_Case):
    """Python stands in for the application: its scenes are JSON files, its operations a package of this test's."""

    PACKAGE = "remote_op_probe"

    def setUp(self):
        super().setUp()
        code = self.here.parent / "code"
        self.put(self.PACKAGE + "/__init__.py", textwrap.dedent('''
            import json, os, sys, time

            class JsonSceneFiles:
                pairs = None
                def __init__(self): self.held = {}
                def moved(self, pairs): JsonSceneFiles.pairs = pairs
                def open(self, paths): self.held = {p: open(p).read() for p in paths}
                def modified(self): return []
                def save(self, paths): pass
                def close(self): pass

            def bake(scene, seconds=0.0, maps="../maps", drop="", until="", ctx=None):
                """Write a map near a scene and note it there."""
                print("baking", scene, flush=True)
                ctx.progress(0.5, "half")
                end = time.time() + (600 if until else seconds)
                while time.time() < end and not (until and os.path.exists(until)):
                    ctx.check()
                    time.sleep(0.05)
                folder = os.path.normpath(os.path.join(os.path.dirname(scene), maps))
                if drop: os.remove(os.path.join(os.path.dirname(scene), drop))
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, "m.exr"), "w") as f: f.write("light")
                with open(scene, "w") as f: f.write("baked, map in " + folder.replace(os.sep, "/"))
                from remote_op_probe import late  # as our packages load: a module is read at its first use
                return {"map": os.path.join(folder, "m.exr"), "machine": sys.path[0], "moved": JsonSceneFiles.pairs,
                        "late": late.WORD}
        '''), code)
        self.late = self.put(self.PACKAGE + "/late.py", "WORD = 'as it was'\n", code)
        sys.path.insert(0, str(code))
        self.addCleanup(sys.path.remove, str(code))
        self.addCleanup(sys.modules.pop, self.PACKAGE, None)
        self.put("project/workspace.mel", 'workspace -fr "scene" "scenes";\n')
        self.scene = self.put("project/scenes/room.json", "new")
        entry = Operation("py.bake", f"{self.PACKAGE}:bake", effect=Operation.CODE, host="py").describe()
        self.entry = dict(entry, provider=self.PACKAGE)
        self.host = BatchOperationHost("unused", scene_files=f"{self.PACKAGE}:JsonSceneFiles", timeout=600, grace=5)
        self.remote.programs["py"] = self.remote.programs["python"]

    def run_op(self, scope=None, on_progress=None, **args):
        runner = RemoteOperationHost(self.host, self.remote, "py", on_output=self.said.append)
        request = OpRequest(op="py.bake", args=dict(args, scene=str(self.scene)), scenes=[str(self.scene)])
        return runner.run(self.entry, request, scope=scope, on_progress=on_progress)

    def test_the_call_runs_there_and_what_it_made_comes_back(self):
        steps = []
        outcome = self.run_op(on_progress=lambda f, m: steps.append((f, m)))
        self.assertEqual(outcome.status, "done", outcome.error)
        here = str(self.here / "project").replace("\\", "/")
        self.assertEqual(self.scene.read_text(), "baked, map in %s/maps" % here, "its folder is told as it is here")
        self.assertEqual(outcome.result["moved"], [[here, here]], "the host was told what moved")
        self.assertEqual((self.here / "project/maps/m.exr").read_text(), "light")
        self.assertTrue(os.path.samefile(outcome.result["map"], self.here / "project/maps/m.exr"), outcome.result)
        self.assertIn(str(self.there / "packages").replace("\\", "/"), outcome.result["machine"].replace("\\", "/"))
        self.assertEqual(sorted(os.path.basename(c.target) for c in outcome.changes), ["m.exr", "room.json"])
        self.assertIn((0.5, "half"), steps)
        self.assertIn("baking", self.output)
        self.assertNotIn("::progress::", self.output)
        self.assertEqual(list((self.there / "runs").iterdir()), [], "its run folder is removed")

    def test_a_scene_in_no_project_gets_its_files_back_each_time(self):
        """Its name is a name, whatever characters it holds, and it is sent alone."""
        self.scene = self.put("alone/room[1].json", "new")
        self.put("alone/room1.json", "another"), self.put("alone/older/room[1].json", "a copy")
        for _run in range(2):
            outcome = self.run_op(maps="maps")
            self.assertEqual(outcome.status, "done", outcome.error)
            self.assertEqual((self.here / "alone/maps/m.exr").read_text(), "light")
            self.assertTrue(self.scene.read_text().startswith("baked"))
        (project,) = (self.there / "projects").iterdir()
        self.assertEqual(sorted(p.name for p in project.iterdir()), ["maps", "room[1].json"])

    def test_a_file_the_call_deleted_is_named_and_stays(self):
        self.put("project/scenes/old.json")
        outcome = self.run_op(drop="old.json")
        self.assertEqual(outcome.status, "partial")
        self.assertIn("scenes/old.json", outcome.error)
        self.assertTrue((self.here / "project/scenes/old.json").exists())
        self.assertTrue(self.scene.read_text().startswith("baked"), "the rest came back")

    def test_a_dropped_connection_is_an_outcome(self):
        real = LoopbackClient.execute

        def execute(client, command, stream=False, **how):
            if stream:
                raise ConnectionError("the line went dead")
            return real(client, command, **how)

        with patch.object(LoopbackClient, "execute", execute):
            outcome = self.run_op()
        self.assertEqual(outcome.status, "partial")
        self.assertIn("the line went dead", outcome.error)

    def test_a_line_that_drops_as_the_files_come_is_taken_up_again(self):
        came = []

        def get(source, target):
            came.append(source)
            if len(came) == 1:
                raise ConnectionError("dropped")
            shutil.copyfile(source, target)

        with patch.object(LoopbackFiles, "get", staticmethod(get)):
            outcome = self.run_op()
        self.assertEqual(outcome.status, "done", outcome.error)
        self.assertTrue(self.scene.read_text().startswith("baked"))

    def test_files_that_do_not_come_back_leave_the_project_as_it_was_and_are_named(self):
        def get(source, target):
            if source.endswith("room.json"):
                raise ConnectionError("dropped")
            shutil.copyfile(source, target)

        with patch.object(LoopbackFiles, "get", staticmethod(get)):
            outcome = self.run_op()
        self.assertEqual(outcome.status, "partial")
        self.assertIn(str(self.there / "projects").replace("\\", "/"), outcome.error, "where they stand")
        self.assertEqual(self.scene.read_text(), "new")
        self.assertFalse((self.here / "project/maps/m.exr").exists())

    def test_files_that_came_back_are_told_so_whatever_is_noted_there(self):
        real, armed = RemoteWorkspace._write, []

        def write(sftp, path, data):
            if armed and "/.sent/" in path:
                raise ConnectionError("dropped")
            return real(sftp, path, data)

        with patch.object(RemoteWorkspace, "_write", staticmethod(write)):
            outcome = self.run_op(on_progress=lambda _f, _m: armed.append(1))
        self.assertEqual(outcome.status, "done", outcome.error)
        here = str(self.here / "project").replace("\\", "/")
        self.assertEqual(self.scene.read_text(), "baked, map in %s/maps" % here)

    def test_a_call_that_lost_its_line_is_ended_before_the_next_one(self):
        """It worked on in the project's folder there, and the next call brought its files back as its own."""
        real, lost = LoopbackClient.execute, []

        def execute(client, command, stream=False, **how):
            if client.down:
                raise ConnectionError("no way to it")
            if stream and not lost:
                lost.append(subprocess.Popen(
                    command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                    start_new_session=os.name != "nt",
                ))
                time.sleep(2)  # to begin
                client.down = True
                raise ConnectionError("the line went dead")
            return real(client, command, stream=stream, **how)

        with patch.object(LoopbackClient, "execute", execute):
            first = self.run_op(seconds=20.0, maps="../maps_of_the_lost_one")
            self.assertEqual(first.status, "partial")
            self.client.down = False
            self.assertEqual(len(self.remote.jobs()), 1)
            steps = []
            second = self.run_op(on_progress=lambda _f, message: steps.append(message))
        self.assertEqual(second.status, "done", second.error)
        self.assertIsNotNone(lost[0].wait(20))
        self.assertEqual(self.remote.jobs(), [])
        self.assertTrue(any("lost its line" in step for step in steps), steps)
        self.assertEqual(sorted(p.name for p in (self.here / "project").iterdir()), ["maps", "scenes", "workspace.mel"])

    def test_an_old_run_folder_that_will_not_go_refuses_no_call(self):
        self.put("runs/dead/output.log", root=self.there)
        os.utime(self.there / "runs/dead", (0, 0))

        def remove(path):
            if "/dead/" in path:
                raise PermissionError(13, "held open", path)
            os.remove(path)

        with patch.object(LoopbackFiles, "remove", staticmethod(remove)):
            outcome = self.run_op()
        self.assertEqual(outcome.status, "done", outcome.error)

    def test_two_calls_on_one_project_take_turns(self):
        """Each brings back what it made; run at once in one folder there, each brought back the other's too."""
        steps, outcomes, second = [], [], []

        def other():
            outcomes.append(self.run_op(on_progress=lambda f, m: steps.append(m)))

        def begun(_fraction, _message):
            if not second:
                second.append(threading.Thread(target=other, daemon=True))
                second[0].start()

        outcomes.append(self.run_op(seconds=1.0, on_progress=begun))
        second[0].join(120)
        self.assertEqual([o.status for o in outcomes], ["done", "done"], [o.error for o in outcomes])
        self.assertTrue(steps[0].startswith("waiting for another run"), steps)

        scope = CancelScope()

        def canceled(_fraction, _message):
            scope.cancel("enough")
            outcomes.append(self.run_op(scope=scope))

        self.run_op(on_progress=lambda f, m: canceled(f, m) if len(outcomes) == 2 else None)
        self.assertEqual(outcomes[2].status, "cancelled")

    def test_a_call_ends_with_the_code_it_was_started_on(self):
        """Another call sends a changed module while one runs, which reads that module only then."""
        go, others, first = self.here.parent / "go", [], self.scene

        def begun(_fraction, _message):
            if not others:
                others.append(None)
                self.late.write_text("WORD = 'changed since'\n")
                self.scene = self.put("another/room.json", "new")
                others.append(self.run_op())
                go.write_text("")

        outcome = self.run_op(until=str(go), on_progress=begun)
        self.assertEqual((outcome.status, others[1].status), ("done", "done"), (outcome.error, others[1].error))
        self.assertEqual(others[1].result["late"], "changed since")
        self.assertEqual(outcome.result["late"], "as it was")
        self.assertTrue(first.read_text().startswith("baked"))

    def test_the_code_of_a_call_is_kept_while_it_runs(self):
        names = lambda: {p.name for p in (self.there / "packages").iterdir()}  # noqa: E731
        go, kept = self.here.parent / "go", []

        def begun(_fraction, _message):
            if not kept:
                kept.extend(names())
                os.utime(self.there / "packages" / kept[0], (0, 0))
                self.late.write_text("WORD = 'changed since'\n")
                self.scene = self.put("another/room.json", "new")
                self.run_op()
                go.write_text("")

        self.assertEqual(self.run_op(until=str(go), on_progress=begun).status, "done")
        self.assertEqual(len(kept), 1)
        self.assertIn(kept[0], names())

    def test_a_scene_changed_here_meanwhile_is_left_alone(self):
        outcome = self.run_op(on_progress=lambda f, m: self.scene.write_text("edited here"))
        self.assertEqual(outcome.status, "partial")
        self.assertIn("room.json", outcome.error)
        self.assertEqual(self.scene.read_text(), "edited here")

    def test_a_cancel_reaches_it(self):
        scope = CancelScope()
        began = time.monotonic()
        outcome = self.run_op(scope=scope, seconds=600.0, on_progress=lambda f, m: scope.cancel("enough"))
        self.assertLess(time.monotonic() - began, 400, "it ran to its end")
        self.assertIn(outcome.status, ("cancelled", "partial"), outcome.error)
        self.assertIn("cancel", outcome.error)
        self.assertEqual(self.scene.read_text(), "new")

    def test_a_crash_says_why(self):
        self.host.scene_files = f"{self.PACKAGE}:Missing"
        outcome = self.run_op()
        self.assertFalse(outcome.ok)
        self.assertIn("Missing", outcome.error)

    def test_what_cannot_run_there_is_refused_at_once(self):
        with self.assertRaisesRegex(ValueError, "no 'app' program"):
            RemoteOperationHost(self.host, self.remote, "app")
        with self.assertRaisesRegex(ValueError, "this machine only"):
            RemoteOperationHost(BatchOperationHost("engine", command=lambda run: []), self.remote, "py")

    def test_the_catalog_puts_a_runner_on_the_machine_named(self):
        catalog = OperationCatalog([self.entry])
        catalog.on = "box"
        point = SimpleNamespace(name="py", value="x:y", load=lambda: lambda: self.host)
        with patch("pythontk.core_utils.operation_catalog._operation_catalog.PackageManager.entry_points", return_value=[point]), patch.object(
            RemoteWorkspace, "named", return_value=self.remote
        ) as named:
            outcome = catalog.run("py.bake", {"scene": str(self.scene)}, apply=True, scenes=[self.scene])
        named.assert_called_once_with("box")
        self.assertEqual(outcome.status, "done", outcome.error)
        self.assertTrue(self.scene.read_text().startswith("baked"))

    def test_a_call_no_application_answers_is_never_run_here_in_silence(self):
        entry = dict(self.entry, id="plain.bake")
        entry.pop("host")
        catalog = OperationCatalog([entry])
        catalog.on = "box"
        outcome = catalog.run("plain.bake", {"scene": str(self.scene)}, apply=True)
        self.assertEqual(outcome.status, "failed")
        self.assertIn("box", outcome.error)
        self.assertEqual(self.scene.read_text(), "new")

    def test_paths_are_told_as_the_other_machine_has_them(self):
        pairs = [("C:\\work\\room" if os.name == "nt" else "/work/room", "M:/jobs/room-1")]
        root = pairs[0][0]
        for given, told in (
            (root, "M:/jobs/room-1"),
            (os.path.join(root, "a b", "s.ma"), "M:/jobs/room-1/a b/s.ma"),
            ('open("%s/s.ma"); x()' % root.replace("\\", "/"), 'open("M:/jobs/room-1/s.ma"); x()'),
            (root + "s", root + "s"),
        ):
            self.assertEqual(RemotePaths.retold(given, pairs), told)
        self.assertEqual(RemotePaths.retold({"a": [root, 3]}, pairs), {"a": ["M:/jobs/room-1", 3]})
        shared = r"\\server\share\proj"
        for given in (shared + r"\scenes\a.ma", "//server/share/proj/scenes/a.ma", shared.replace("\\", "\\\\") + r"\\scenes\\a.ma"):
            self.assertEqual(RemotePaths.retold(given, [(shared, "M:/jobs/p")]), "M:/jobs/p/scenes/a.ma")
        back = [("M:/jobs/p", shared.replace("\\", "/"))]
        self.assertEqual(RemotePaths.retold("M:/jobs/p/scenes/a.ma", back), "//server/share/proj/scenes/a.ma")


class TestAnApplicationThatAnswersItsOwnRunFolder(_Case):
    """An engine's editor: it serves the run folder in its own language, opens one project folder, keeps a cache there
    it makes again by itself, and reads a package that stands outside the project. Python stands in for it."""

    ENGINE = textwrap.dedent('''
        import json, os, sys
        project, run = sys.argv[1:3]
        request = json.load(open(os.path.join(run, "request.json")))
        def put(rel, text):
            path = os.path.join(project, *rel.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").write(text)
        cached = os.path.isfile(os.path.join(project, "Library", "cache.bin"))
        lock = open(os.path.join(project, "Packages", "lock.json")).read()
        put("Library/cache.bin", "made again by the engine")
        put("Packages/lock.json", "as resolved there")
        put("Assets/made.txt", "made in " + project)
        print("engine ran")
        json.dump({"op": request["op"], "status": "done", "dry_run": request["dry_run"], "changes": [], "issues": [],
                   "result": {"project": project, "scenes": request["scenes"], "code": request["args"]["code"],
                              "book": os.path.isfile(os.path.join(project, "Assets", "Library", "book.txt")),
                              "cached": cached, "lock": lock, "files": sorted(os.listdir(project))}},
                  open(os.path.join(run, "outcome.json"), "w"))
    ''')

    def setUp(self):
        super().setUp()
        self.put("game/Assets/scene.level", "a scene")
        self.put("game/Packages/lock.json", "as resolved here")
        self.put("game/Library/huge.bin", "a cache")
        self.put("game/Assets/Library/book.txt", "an asset of that name")
        self.put("kernel/engine.py", self.ENGINE)
        self.put("kernel/Tests~/big.bin", "x")
        self.project = self.here / "game"
        self.told = []
        self.release = ""
        self.beside = {str(self.here / "kernel"): "Packages/kernel"}
        self.engine = "Packages/kernel/engine.py"
        self.remote.programs["engine"] = self.remote.programs["python"]
        self.host = BatchOperationHost(
            "unused", command=self.command, timeout=600, grace=5,
            project=lambda scenes: RemoteProject(
                str(self.project), skip=("/Library",), stays=("/Packages/lock.json",),
                beside=self.beside, release=self.release,
            ),
        )

    def command(self, run_dir):
        request = json.loads((Path(run_dir) / OpRequest.REQUEST_FILE).read_text(encoding="utf-8"))
        self.told.append(request["scenes"])
        return [str(self.project.joinpath(*self.engine.split("/"))), str(self.project), str(run_dir)]

    def run_op(self):
        runner = RemoteOperationHost(self.host, self.remote, "engine", on_output=self.said.append)
        entry = {"id": "engine.exec", "effect": Operation.CODE, "host": "engine", "provider": "nothing"}
        scenes = [str(self.project / "Assets" / "scene.level")]
        request = OpRequest(op="engine.exec", args={"code": "Open(%r)" % str(self.project)}, scenes=scenes)
        return runner.run(entry, request)

    def test_it_opens_the_project_there_and_what_it_made_comes_back(self):
        outcome = self.run_op()
        self.assertEqual(outcome.status, "done", outcome.error)
        here = str(self.project).replace(os.sep, "/")
        self.assertEqual((self.project / "Assets/made.txt").read_text(), "made in " + here)
        self.assertEqual([os.path.basename(c.target) for c in outcome.changes], ["made.txt"])
        self.assertEqual(outcome.result["scenes"], [here + "/Assets/scene.level"], "told as it is here")
        self.assertIn(here, outcome.result["code"])
        self.assertIn("engine ran", self.output)
        self.assertEqual({tuple(t) for t in self.told}, {(str(self.project / "Assets" / "scene.level"),)}, "the host's own checks ran here")

    def test_what_it_makes_again_by_itself_stays_on_each_machine(self):
        first = self.run_op().result
        self.assertEqual(first["lock"], "as resolved here")
        self.assertFalse(first["cached"], "this machine's cache did not travel")
        self.assertTrue(first["book"], "an asset's folder of the cache's name did")
        second = self.run_op().result
        self.assertTrue(second["cached"], "its own is kept there for the next run")
        self.assertEqual(second["lock"], "as resolved there", "changed there and not here, it is not sent over")
        self.assertEqual(sorted(os.listdir(self.project / "Library")), ["huge.bin"])
        self.assertEqual((self.project / "Packages/lock.json").read_text(), "as resolved here")
        self.assertFalse((self.project / "Packages/kernel").exists(), "a folder from beside the project is not put in it here")

    def test_what_a_project_reads_no_more_from_beside_itself_is_gone_there(self):
        """A package linked here is embedded there, and an embedded one wins over the one the project names later."""
        self.assertEqual(self.run_op().status, "done")
        (project,) = (self.there / "projects").iterdir()
        self.assertTrue((project / "Packages/kernel/engine.py").exists())
        self.beside, self.engine = {}, "Assets/engine.py"
        self.put("game/Assets/engine.py", self.ENGINE)
        outcome = self.run_op()
        self.assertEqual(outcome.status, "done", outcome.error)
        self.assertFalse((project / "Packages/kernel").exists())

    def test_a_project_is_opened_only_in_the_release_it_names(self):
        self.remote.programs["engine"] = str(self.there / "editors" / "{release}" / "engine")
        self.release = "6000.3"
        outcome = self.run_op()
        self.assertEqual(outcome.status, "failed")
        self.assertIn("loopback has no engine 6000.3", outcome.error)
        self.assertFalse((self.project / "Assets/made.txt").exists())

    def test_a_program_of_another_release_never_opens_the_project(self):
        """An editor's path written out in the settings opened an older project, upgraded it, and brought that back."""
        self.release = "6000.3"
        outcome = self.run_op()
        self.assertEqual(outcome.status, "failed")
        self.assertIn("the project is engine 6000.3's", outcome.error)
        self.assertFalse((self.project / "Assets/made.txt").exists())
        self.remote.programs["engine"] = sys.executable
        self.release = os.path.basename(os.path.dirname(sys.executable))  # a path that names it is its own
        self.assertEqual(self.run_op().status, "done")

    def test_a_project_a_person_opened_meanwhile_is_not_written_into(self):
        def command(run_dir, asked=self.command):
            if self.told:
                raise RuntimeError("an editor has it open")
            return asked(run_dir)

        self.host.command = command
        outcome = self.run_op()
        self.assertEqual(outcome.status, "partial")
        self.assertIn("an editor has it open", outcome.error)
        self.assertIn("its files stay on", outcome.error)
        self.assertFalse((self.project / "Assets/made.txt").exists())

    def test_a_refusal_of_the_host_itself_is_told(self):
        self.host.command = lambda run: (_ for _ in ()).throw(RuntimeError("an editor has it open"))
        outcome = self.run_op()
        self.assertFalse(outcome.ok)
        self.assertIn("an editor has it open", outcome.error)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/python
# coding=utf-8
"""``FileLock``: a file one process at a time holds."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from pythontk import TempArtifacts
from pythontk.file_utils import file_lock
from pythontk.file_utils.file_lock import FileLock

REPO_ROOT = Path(__file__).resolve().parents[1]

HOLD = (
    "import sys, time\n"
    "from pythontk.file_utils.file_lock import FileLock\n"
    "print(FileLock(sys.argv[1]).acquire(), flush=True)\n"  # collected at once: not held
    "lock = FileLock(sys.argv[1])\n"
    "print(lock.acquire(), flush=True)\n"
    "time.sleep(60)\n"
)


class FileLockTest(unittest.TestCase):
    def setUp(self):
        store = TempArtifacts.scoped("file_lock")
        self.addCleanup(store.cleanup)
        self.path = Path(store.dir_path()) / "it.lock"

    def lock(self) -> FileLock:
        lock = FileLock(self.path)
        self.addCleanup(lock.release)
        return lock

    def test_one_holder_at_a_time(self):
        first, second = self.lock(), self.lock()
        self.assertTrue(first.acquire())
        self.assertTrue(first.acquire(), "its own stays held")
        self.assertFalse(second.acquire())
        self.assertEqual((first.acquired, second.acquired), (True, False))
        first.release()
        self.assertFalse(first.acquired)
        self.assertTrue(second.acquire(), "let go at once, with the file still there")
        first.release()  # holds none: the other's stays
        self.assertFalse(self.lock().acquire())

    def test_asking_whether_it_is_held_takes_and_makes_nothing(self):
        lock = self.lock()
        self.assertFalse(lock.is_held())
        self.assertFalse(self.path.exists())
        lock.acquire()
        self.assertTrue(lock.is_held())
        self.assertTrue(self.lock().is_held())
        lock.release()
        self.assertFalse(self.lock().is_held())
        self.assertTrue(self.lock().acquire())

    def test_a_file_its_holder_shares_with_nobody_is_held_not_an_error(self):
        """Windows: a program may open the file for itself alone, so even
        opening it is refused. ``is_held`` said so and ``acquire`` raised.
        Added: 2026-12-23"""
        self.path.touch()
        lock = self.lock()
        with patch.object(file_lock, "open", create=True, side_effect=PermissionError(13, "in use")):
            self.assertTrue(lock.is_held())
            self.assertFalse(lock.acquire())
            self.assertFalse(lock.acquire(timeout=0.02, poll=0.005))
        self.assertTrue(lock.acquire())
        missing = FileLock(self.path.with_name("other.lock"))
        with patch.object(file_lock, "open", create=True, side_effect=PermissionError(13, "read-only")):
            with self.assertRaises(PermissionError):  # a folder nothing may be made in: no wait helps
                missing.acquire(timeout=30)

    def test_a_wait_ends_when_the_holder_lets_go(self):
        first, second = self.lock(), self.lock()
        first.acquire()
        waits = []

        def waiting():
            waits.append(1)
            if len(waits) == 3:
                first.release()

        self.assertTrue(second.acquire(timeout=30, poll=0.001, waiting=waiting))
        self.assertEqual(len(waits), 3)

    def test_a_wait_past_its_time_holds_nothing(self):
        first, second = self.lock(), self.lock()
        first.acquire()
        self.assertFalse(second.acquire(timeout=0.02, poll=0.005))
        self.assertFalse(second.acquired)

    def test_what_a_wait_raises_ends_it_with_nothing_held(self):
        first, second = self.lock(), self.lock()
        first.acquire()

        def cancel():
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            second.acquire(timeout=30, waiting=cancel)
        first.release()
        self.assertFalse(second.acquired)
        self.assertFalse(self.lock().is_held())

    def test_a_killed_process_leaves_nothing_held(self):
        holder = subprocess.Popen(
            [sys.executable, "-c", HOLD, str(self.path)],
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        )
        self.addCleanup(holder.stdout.close)
        self.addCleanup(holder.wait)
        self.addCleanup(holder.kill)
        self.assertEqual([holder.stdout.readline().strip() for _ in range(2)], ["True", "True"])
        lock = self.lock()
        self.assertTrue(lock.is_held())
        self.assertFalse(lock.acquire())
        holder.kill()
        holder.wait()
        self.assertTrue(lock.acquire(timeout=30))


if __name__ == "__main__":
    unittest.main()

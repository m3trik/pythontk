# !/usr/bin/python
# coding=utf-8
"""``FileLock``: a file one process at a time may hold.

An operating system lock (a byte range on Windows, ``flock`` elsewhere) on an
open file, so it is let go when its holder ends, however it ends: nobody has to
judge whether one left behind is stale. The file is only what the lock is on:
nothing is written to it, and it stays when the lock is let go (removing it
would let two processes hold two files of one name).

Prior art: the ``filelock`` package, whose class name and ``acquire`` /
``release`` this keeps. Not used: pythontk takes no dependency, and a wait here
can be canceled and a holder asked after without waiting or making the file.
"""

import os
import time
from pathlib import Path
from typing import IO, Callable, Optional, Union


class FileLock:
    """An exclusive lock on a file, between processes and between the holders of
    one process alike.

    Example:
        >>> lock = FileLock("O:/project.lock")
        >>> if lock.acquire(timeout=60):
        ...     try:
        ...         build()
        ...     finally:
        ...         lock.release()

    Parameters:
        path: The file the lock is on, made by the first :meth:`acquire` in a
            folder that is there.
    """

    def __init__(self, path: Union[str, "os.PathLike[str]"]):
        self.path = Path(path)
        self._handle: Optional[IO[bytes]] = None

    @property
    def acquired(self) -> bool:
        """Whether this object holds the lock."""
        return self._handle is not None

    def acquire(
        self,
        timeout: float = 0.0,
        poll: float = 0.05,
        waiting: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Take the lock; one this object holds already stays held.

        Parameters:
            timeout: Seconds to wait for another holder to let go; by default
                the answer is given at once.
            poll: Seconds between two tries.
            waiting: Called before each wait. What it raises (a cancel) ends the
                wait, with nothing held.

        Returns:
            Whether this object holds it now.

        Raises:
            OSError: The file is not there and cannot be made, or is read-only.
                One whose permissions alone refuse this user reads as held:
                Windows answers both alike.
        """
        deadline = time.monotonic() + timeout
        while self._handle is None:
            handle = self._open()
            if handle is not None:
                if self._lock(handle):
                    self._handle = handle
                    break
                handle.close()
            if time.monotonic() >= deadline:
                return False
            if waiting is not None:
                waiting()
            time.sleep(poll)
        return True

    def release(self) -> None:
        """Let the lock go, at once; nothing where this object holds none."""
        handle, self._handle = self._handle, None
        if handle is not None:
            self._unlock(handle)
            handle.close()

    def is_held(self) -> bool:
        """Whether anyone holds the lock, this object included. The file is not
        made, and one that will not open (Windows: its holder shares it with
        nobody) is held."""
        if self._handle is not None:
            return True
        try:
            handle = open(self.path, "r+b")
        except FileNotFoundError:
            return False
        except PermissionError:
            return True
        with handle:
            if not self._lock(handle):
                return True
            self._unlock(handle)
        return False

    def _open(self) -> Optional[IO[bytes]]:
        """The file, made where it is not there; None where its holder shares it
        with nobody (Windows refuses to open such a file at all)."""
        try:
            return open(self.path, "a+b")
        except PermissionError:
            if self.path.is_file() and os.access(self.path, os.W_OK):
                return None
            raise

    @staticmethod
    def _lock(handle: IO[bytes]) -> bool:
        """Lock *handle*'s file without waiting; whether it was free."""
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    @staticmethod
    def _unlock(handle: IO[bytes]) -> None:
        """Let *handle*'s lock go now: Windows may let a closed handle's go late."""
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass  # closing the handle lets it go

# !/usr/bin/python
# coding=utf-8
"""The rename that waits for whoever holds the file, below everything that writes one.

``FileUtils.replace_file`` is its public name. It lives here because the kernel's own
writers (:class:`ApiSurface`'s cache, :class:`AgentInstructions`' sync) rank below
``FileUtils`` and meet the same refusal.
"""

import os
import time
from typing import Union


class _HeldFile:
    """Renames onto, or away from, a file another program may be reading."""

    #: Windows codes for "another process has this file open right now":
    #: ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION.
    LOCK_ERRORS = (5, 32)
    #: Waits between attempts: about a second in all (pip's budget, same cause).
    DELAYS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.25, 0.25)
    #: The wait a LARGE file earns past that second: seconds per MiB of the
    #: file, in steps of :attr:`STEP`, up to the cap.
    WAIT_PER_MB = 0.1
    WAIT_MAX = 60.0
    STEP = 0.5

    @classmethod
    def replace(
        cls, src: Union[str, "os.PathLike[str]"], dst: Union[str, "os.PathLike[str]"]
    ) -> None:
        """What ``FileUtils.replace_file`` documents."""
        try:
            megabytes = os.path.getsize(src) / 1048576.0
        except OSError:
            megabytes = 0.0
        wait = min(cls.WAIT_MAX, 1.0 + cls.WAIT_PER_MB * megabytes)
        # A schedule, not a deadline: the sleeps ARE the wait, so it holds
        # under a patched clock as well as a real one.
        delays = list(cls.DELAYS)
        while sum(delays) < wait:
            delays.append(cls.STEP)
        for delay in delays:
            try:
                os.replace(src, dst)
                return
            except PermissionError as e:
                if getattr(e, "winerror", None) not in cls.LOCK_ERRORS:
                    raise
            time.sleep(delay)
        os.replace(src, dst)

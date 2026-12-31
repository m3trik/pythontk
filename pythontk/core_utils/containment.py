# !/usr/bin/python
# coding=utf-8
"""What a fault nobody foresaw costs a pass over many owners: the one it was met at."""

import logging
from typing import Any, Callable, Dict, Hashable, Optional

from pythontk.core_utils.test_sandbox import TestSandbox


class Containment:
    """A pass over many owners (a rig read, a file stated, a scene made) in which an exception
    nobody foresaw costs the owner it was met at, and no other.

    Each owner's part of the pass runs through :meth:`step`, the pass through :meth:`whole`.
    A step that raises is logged, its owner left out (:attr:`left`), and the pass made again
    without it, so what the step half did is in nothing that is kept: a pass begins by clearing
    what it fills, or is told how to (*undo*). A pass that meets no fault is made once.

    A refusal a step foresees is its own to catch. In a test run (:attr:`strict`) a fault is
    raised where it is met, so every suite fails on one.

    Example:
        >>> held, read = Containment(), {}
        >>> def reading():
        ...     read.clear()
        ...     for name, share in (("a", 2), ("b", 0), ("c", 4)):
        ...         held.step(name, f"{name} is left out", lambda: read.update({name: 1 / share}))
        ...     return dict(read)
        >>> held.strict = False
        >>> held.whole(reading), held.left
        ({'a': 0.5, 'c': 0.25}, {'b': 'ZeroDivisionError: division by zero'})
    """

    #: Whether a fault is raised where it is met; None: in every run of tests
    #: (``TestSandbox.running``, asked as each one is made: a session outlives a run in it).
    strict: Optional[bool] = None

    def __init__(self, logger: Any = None, strict: Optional[bool] = None):
        """
        Parameters:
            logger: Told of each fault: whose it is and why, and at debug level where.
            strict: :attr:`strict` of this one alone; so a part of a pass whose caller makes it
                no second time raises.
        """
        self.logger = logger or logging.getLogger(__name__)
        strict = self.strict if strict is None else strict
        self.strict = TestSandbox.running() if strict is None else strict
        #: ``{owner: its fault, in words}`` of each owner left out.
        self.left: Dict[Hashable, str] = {}

    def step(self, owner: Hashable, said: str, run: Callable[..., Any], *args: Any, instead: Optional[Callable[..., Any]] = None) -> Any:
        """What *run* gives of *args*, the part of *owner* in the pass; what *instead* gives of
        them where that owner is left out, or None.

        Parameters:
            owner: What the fault costs, by any key that tells it from the others.
            said: What the log says of a fault, without its full stop: whose it is, and how
                it arrives.
            instead: Lands the owner without *run*. A fault in it leaves the owner out whole.
        """
        for key, attempt in ((owner, run), ((owner, "instead"), instead)):
            if attempt is None or key in self.left:
                continue
            try:
                return attempt(*args)
            except Exception as error:  # noqa: BLE001 -- nobody foresaw it
                if self.strict:
                    raise
                self.left[key] = f"{type(error).__name__}: {error}"
                self.logger.warning(f"{said} ({self.left[key]}).")
                self.logger.debug(f"The fault at {owner}:", exc_info=True)
        return None

    def whole(self, run: Callable[[], Any], undo: Optional[Callable[[], None]] = None) -> Any:
        """What *run*, the pass, gives once it meets no fault its steps have not met before.
        An error of the pass that is no step's is raised, and so is a stop.

        Parameters:
            undo: Takes back what a pass that failed, was stopped or is made again has made."""
        while True:
            known = len(self.left)
            try:
                made = run()
                if len(self.left) == known:
                    return made
            except BaseException as error:
                # A stop (``OperationCancelled``) is no fault: the pass is not made again after one.
                if len(self.left) == known or not isinstance(error, Exception):
                    if undo is not None:
                        undo()
                    raise
            if undo is not None:
                undo()

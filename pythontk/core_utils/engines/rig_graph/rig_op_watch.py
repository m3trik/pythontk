# !/usr/bin/python
# coding=utf-8
"""Whether a host's builder asks for all an op says: its own tests, watched while they build.

A parameter one app reads and the other's builder forgets is lost with nothing said. No text
of a builder settles that (a key comes of a loop, a table, a helper in another class), but a
build does: while :class:`RigOpWatch` watches, each record's params note which of them the
builder looks up, and :meth:`RigOpWatch.unasked` tells the rest of each op's row
(``RigGraph.OPS``). A host's test names those it means to leave, each with why.

What it cannot see it tells as never asked for, never the other way: a map no record built
says, and one a builder takes by ``dict(...)`` (its ``.copy()`` is watched on). It tells
nothing of what a source says, nor of a value one branch of a builder leaves.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from pythontk.core_utils.engines.rig_graph.rig_capability import RigCapability
from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph, RigRecord
from pythontk.core_utils.engines.rig_graph.rig_ops import RigOp


class _Asked(dict):
    """A record's params, or a map in them, that note what is looked up of them."""

    def __init__(self, held: Dict[str, Any], notes: "RigOpWatch", op: str, head: str = "") -> None:
        super().__init__({key: _Asked(value, notes, op, f"{head}{key}.") if type(value) is dict and not RigOp.moving(value) else value for key, value in held.items()})
        self._notes, self._op, self._head = notes, op, head

    def get(self, key: Any, default: Any = None) -> Any:
        self._notes.note(self._op, f"{self._head}{key}", default)
        return dict.get(self, key, default)

    def __getitem__(self, key: Any) -> Any:
        self._notes.note(self._op, f"{self._head}{key}")
        return dict.__getitem__(self, key)

    def __contains__(self, key: Any) -> bool:
        self._notes.note(self._op, f"{self._head}{key}")
        return dict.__contains__(self, key)

    def items(self) -> Any:
        if self._head:  # a map gone through is asked for whole; all the params are only passed on
            self._notes.note(self._op, f"{self._head}*")
        return dict.items(self)

    def copy(self) -> "_Asked":
        return _Asked(self, self._notes, self._op, self._head)

    def __deepcopy__(self, memo: Dict[int, Any]) -> "_Asked":
        return self.copy()


class RigOpWatch:
    """The parameters a host's builder looks up while it builds.

    Example:
        >>> with RigOpWatch(RigCapability("some_app", ("transform/path",))) as watch:
        ...     pass  # the host's own tests of its builder
        >>> watch.unasked({"transform/path": {"u": "..."}})  # doctest: +SKIP
    """

    #: Where the graph's own code is, whose looking a param up is no builder's.
    _OURS = os.path.dirname(os.path.abspath(__file__))
    #: What of that code reads a param for the builder that calls it: that builder looks it up.
    _READERS = (RigGraph.taken.__code__, RigExpr.turn_picked.__code__)

    def __init__(self, capability: RigCapability) -> None:
        self.capability = capability
        self.asked: Dict[str, Set[str]] = {}
        #: ``{(op, path): the values a builder takes one left out for}``.
        self.defaults: Dict[Tuple[str, str], List[Any]] = {}
        self._read: Optional[Any] = None

    def note(self, op: str, path: str, default: Any = None) -> None:
        """Note that the code two calls up looks *path* of an *op* up, or has a reader (:attr:`_READERS`) do."""
        frame, ours = sys._getframe(2), None
        while frame is not None and os.path.dirname(os.path.abspath(frame.f_code.co_filename)) == self._OURS:
            frame, ours = frame.f_back, frame.f_code
        if ours is not None and ours not in self._READERS:
            return
        self.asked.setdefault(op, set()).add(path)
        if default is not None:
            self.defaults.setdefault((op, path), []).append(default)

    def __enter__(self) -> "RigOpWatch":
        read = self._read = RigRecord.__dict__["from_dict"]

        def from_dict(cls: Any, data: Dict[str, Any]) -> RigRecord:
            record = read.__func__(cls, data)
            record.params = _Asked(record.params, self, record.key)
            return record

        RigRecord.from_dict = classmethod(from_dict)
        return self

    def __exit__(self, *_error: Any) -> None:
        RigRecord.from_dict = self._read

    def _met(self, op: str, path: str) -> bool:
        """Whether the parameter at *path* was asked for: by itself, or its map whole."""
        asked, stem = self.asked.get(op, ()), path[:-2] if path.endswith(".*") else path
        return stem in asked or f"{stem.rpartition('.')[0]}.*" in asked or path.endswith(".*") and any(name.startswith(f"{stem}.") for name in asked)

    def unasked(self, left: Dict[str, Iterable[str]]) -> List[str]:
        """What is wrong with how the builder asks: each parameter of an op it builds that it
        never looked up and neither refuses nor names in *left* (``{op: the paths}``), each it
        takes for another value than its row does where it is left out, and each name in *left*
        or refused that says nothing."""
        wrong: List[str] = []
        for op in self.capability.builds:
            row, refused, spare = RigGraph.OPS[op], self.capability.refuses.get(op, {}), set(left.get(op, ()))
            own = [path for path in row.params if not path.startswith("sources.")]
            for path in own:
                if self._met(op, path):
                    if path in spare:
                        wrong.append(f"{op}: {path} is asked for, and is named as left")
                elif path not in spare and not any(name.partition("=")[0] == path for name in refused):
                    wrong.append(f"{op}: {path} is never asked for")
            wrong += [f"{op}: {path} is named as left, and is none of its" for path in spare if path not in own]
            names = {*own, *(row.channels or ()), *row.roles}
            wrong += [f"{op}: {name} is refused, and is none of its" for name in refused if name.partition("=")[0] not in names]
            for path in own:
                said = row.default(path)
                other = [value for value in self.defaults.get((op, path), ()) if said is not None and value != said]
                if other:
                    wrong.append(f"{op}: {path} left out is {other[0]!r} here, and {said!r} by its row")
        return wrong

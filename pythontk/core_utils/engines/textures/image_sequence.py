# !/usr/bin/python
# coding=utf-8
"""Which image of a numbered sequence a map shows (:class:`ImageSequence`)."""

import math
from typing import Any, Dict, Mapping, NamedTuple, Optional


class ImageSequence(NamedTuple):
    """The number, in its files' names, of the image a map shows at a frame: always
    :attr:`image`; or, where it plays, that one at the frame :attr:`start` and the next at each
    frame after it.

    One that plays runs through :attr:`count` images and stands at the last, or starts over
    (:attr:`cyclic`); with no count it has no end, and no beginning. One that stands at its last
    stands before its start too, at the number before its first.

    Example:
        >>> [ImageSequence(11, start=5, count=3).shown(frame) for frame in (1, 5, 6, 7, 8)]
        [10, 11, 12, 13, 13]
    """

    image: int = 1
    start: Optional[int] = None  #: The frame it shows :attr:`image` at; none: it stands still.
    count: Optional[int] = None  #: How many images it plays; none: without end.
    cyclic: bool = False

    def shown(self, frame: float) -> int:
        """The number of the image it shows at *frame*, of which the whole counts."""
        if self.start is None:
            return self.image
        since = math.floor(frame) - self.start
        if self.count is not None:
            since = since % self.count if self.cyclic else min(max(since, -1), self.count - 1)
        return self.image + since

    def stated(self) -> Dict[str, Any]:
        """It as a map of a ``MaterialReading`` states it (``sequence``)."""
        return {word: value for word, value in self._asdict().items() if value is not None and value is not False}

    @classmethod
    def of(cls, stated: Optional[Mapping[str, Any]]) -> Optional["ImageSequence"]:
        """What a map states of its ``sequence``; ``None`` where its image is one file."""
        if not stated:
            return None
        start, count = (None if stated.get(word) is None else int(stated[word]) for word in ("start", "count"))
        return cls(int(stated.get("image", 1)), start, count, bool(stated.get("cyclic")))

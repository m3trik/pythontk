# !/usr/bin/python
# coding=utf-8
"""What an :class:`~pythontk.img_utils.image_check.ImageCheck` may find, the limits it is held to, and
how it is told."""

import re
from typing import Iterable, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np

from pythontk.core_utils.operation_catalog.outcome import Issue
from pythontk.img_utils._img_utils import ImgUtils

Size = Tuple[int, int]


class _ImageReportInternal:
    """How a report writes what it names."""

    @staticmethod
    def number(value: float) -> str:
        """Three figures, and never as a power of ten where it is large."""
        return f"{value:.3g}" if abs(value) < 999.5 else f"{value:,.0f}"

    @classmethod
    def color(cls, values: Iterable[float]) -> str:
        return f"({', '.join(map(cls.number, values))})"

    @staticmethod
    def pixels(count: int, one: str, more: str) -> str:
        """*count* and the verb it takes."""
        return f"{count:,} pixel {one}" if count == 1 else f"{count:,} pixels {more}"


class ImageLimits(NamedTuple):
    """The most a changed picture may differ and still be the same.

    ``None`` leaves a fault unread; ``math.inf`` reads it and lets any amount pass.
    """

    #: How far any place may be off, 0 to 100 (black against white), stated for a spot 5 pixels across:
    #: a lone pixel may be 5 times as far off, an area 15 across a third. 0: every pixel the same.
    #: 5 for a file whose encoder stores color at half size (JPEG, WebP).
    off: Optional[float] = 3.0
    #: How much of the picture may lie past *off*, in percent. Where it may be all of it, no one reason
    #: is looked for.
    share: Optional[float] = 0.0
    #: How many times larger either side may be, along either edge. Other sizes are compared at the smaller.
    size: Optional[float] = 1.0
    #: Pixels that hold no finite number where the original's do, or the other way round.
    broken: Optional[float] = 0

    @classmethod
    def exact(cls) -> "ImageLimits":
        """Every pixel the same."""
        return cls(off=0.0)


class ImageSpot(NamedTuple):
    """One place where the pictures differ."""

    #: Left, top, right and bottom, in pixels of the changed picture.
    box: Tuple[int, int, int, int]
    #: Its worst pixel, across and down, in the same.
    at: Tuple[int, int]
    off: float
    #: How many of those compared lie past the limit.
    pixels: int
    #: The mean color about *at*, in the pictures' own values.
    was: Tuple[float, ...]
    now: Tuple[float, ...]


class ImageCause(NamedTuple):
    """One reason that explains a difference over the whole picture."""

    #: What a report's issue is called: ``flipped``, ``brightness``...
    code: str
    message: str


class ImageReport(NamedTuple):
    """What :meth:`~pythontk.img_utils.image_check.ImageCheck.compare` read."""

    limits: ImageLimits
    #: The original's width and height, and the changed picture's.
    sizes: Tuple[Size, Size]
    #: Pixels compared: those of the mask that are finite in both, at the smaller size.
    compared: int
    #: Pixels that are no finite number in the changed picture alone, and in the original alone.
    broken: int
    unknown: int
    #: The farthest any place is off, and how much of the picture lies past the limit, in percent.
    #: ``None``: not read.
    off: Optional[float]
    share: Optional[float]
    #: The one reason for most of it, if there is one.
    cause: Optional[ImageCause]
    #: The places that differ, or that differ besides the cause: the worst first.
    spots: List[ImageSpot]
    #: How far off each pixel is, below 0 where it is darker, NaN where one of the two is no number: what
    #: ``ImageCheck.picture`` draws.
    map: Optional[np.ndarray]

    @property
    def alike(self) -> bool:
        """Whether both pictures are of one shape."""
        return ImgUtils.same_shape(*self.sizes)

    @property
    def ok(self) -> bool:
        """Whether nothing passed its limit."""
        return not self.issues

    @property
    def issues(self) -> List[Issue]:
        """What passed its limit: ``image.size``, ``image.broken``, ``image.unknown`` (the original is no
        number there), ``image.unread`` (nothing could be compared), ``image.differs``, and a cause's:
        ``image.blank``, ``flipped``, ``turned``, ``moved``, ``channels``, ``inverted``, ``encoded``,
        ``brightness``, ``tint``."""
        return [Issue(code=f"image.{code}", message=told, location=at) for code, _, told, at in self._faults()]

    @property
    def outcome(self) -> str:
        """The answer in a few words, for a line of a panel or a log: what each issue is about, or ``the same
        picture``, which is said of one that was compared and lies nowhere past the limit on its places."""
        faults = [short for _, short, _, _ in self._faults()]
        if faults:
            return "; ".join(faults)
        if self.off is None:
            return "its pixels were not compared"
        passed = self.off and self.limits.off >= 100  # any amount may
        same = not (self.share or passed or self.broken or self.unknown)
        return "the same picture" if same else "no more off than is allowed"

    def _faults(self) -> Iterator[Tuple[str, str, str, str]]:
        """What passed its limit: its code, a few words, the whole message and where it is."""
        write, limits, (was, now), found = _ImageReportInternal, self.limits, self.sizes, False
        larger = max(max(a / b, b / a) for a, b in zip(was, now))
        turned = self.cause is not None and self.cause.code == "turned" and was == now[::-1]  # which says it all
        if limits.size is not None and larger > limits.size and not turned:
            found = True
            yield "size", "another size", f"It is {now[0]} x {now[1]}; the original is {was[0]} x {was[1]}.", ""
        if limits.broken is not None and self.broken + self.unknown > limits.broken:
            found = True
            if self.broken:
                said = write.pixels(self.broken, "is no finite number.", "are no finite number.")
                yield "broken", write.pixels(self.broken, "holds no number", "hold no number"), said, ""
            if self.unknown:
                short = write.pixels(self.unknown, "cannot be judged", "cannot be judged")
                yield "unknown", short, f"{short}: the original is no finite number there.", ""
        if not self.compared and not found:
            shape = "" if self.alike else f": {now[0]} x {now[1]} is another shape than {was[0]} x {was[1]}"
            yield "unread", "nothing could be compared", f"No pixel was compared{shape}.", ""
        if self.cause is not None:
            short = re.split("[:;]", self.cause.message)[0].rstrip(".")
            yield self.cause.code, short[0].lower() + short[1:], self.cause.message, ""
        past = 100.0 * sum(s.pixels for s in self.spots) / max(self.compared, 1)
        if limits.share is not None and past > limits.share:
            worst, count, besides = self.spots[0], len(self.spots), self.cause is not None
            x0, y0, x1, y1 = worst.box
            places, much = f"{count:,} place{'' if count == 1 else 's'}", f"{write.number(past)}% of the picture"
            yield (
                "differs",
                f"{'besides that, it ' if besides else ''}differs in {places}, {much}",
                f"{'Besides that, ' if besides else ''}{places} differ{'s' if count == 1 else ''}, {much}. "
                f"The worst, {x1 - x0} x {y1 - y0} pixels, is {worst.off:.3g} off, {limits.off:g} allowed: it is "
                f"{write.color(worst.now)}, it was {write.color(worst.was)}.",
                f"({x0}, {y0})",
            )

    def __str__(self) -> str:
        issues = self.issues
        verdict = f"{len(issues)} fault{'s' if len(issues) > 1 else ''}" if issues else "ok"
        worst = "" if self.off is None else f"worst {self.off:.3g} off, "
        lines = [f"image: {worst}{self.compared:,} pixels compared: {verdict}"]
        return "\n".join(lines + [f"  {i.code:15} {i.location}: {i.message}" for i in issues])

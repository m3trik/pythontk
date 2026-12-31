# !/usr/bin/python
# coding=utf-8
"""How a ``file`` node plays a numbered sequence of images (:class:`MaSequences`)."""

import re
from typing import Optional

from pythontk.core_utils.engines.textures.image_sequence import ImageSequence
from pythontk.file_utils.ma_file.ma_expression import MaExpression


class MaSequences:
    """A ``file`` node shows the image its *Image Number* and its *Frame Offset* add up to
    (``frameExtension``, ``frameOffset``; measured in Maya 2025: each a whole number, the first
    rounded). Maya plays one by an expression on the Image Number, ``frame`` as its own *Use
    Image Sequence* writes it: the number of the image counted from 1, and the Frame Offset what
    the first one's number is over that.

    Any other expression there is a number the scene works out, as a rig's is.

    Example:
        >>> MaSequences.said(ImageSequence(11, start=5, count=3))
        '.O[0] = clamp(0, 3, frame - 4);'
        >>> MaSequences.read(".O[0] = clamp(0, 3, frame - 4);")
        ImageSequence(image=1, start=5, count=3, cyclic=False)
    """

    NUMBER, OFFSET, ON = "frameExtension", "frameOffset", "useFrameExtension"
    #: What plays one, in the graph's own form of an expression, by what it does at its end.
    _SINCE = r"(?P<since>frame(?: (?P<sign>[+-]) (?P<by>\d+)(?:\.0*)?)?)"
    _FORMS = (
        rf"{_SINCE}",
        rf"clamp\({_SINCE}, 0(?:\.0*)?, (?P<count>\d+)(?:\.0*)?\)",
        rf"{_SINCE} - (?P<count>\d+) \* floor\((?:\((?P=since)\)|frame) / (?P=count)\) \+ 1",
    )

    @staticmethod
    def said(sequence: ImageSequence) -> str:
        """The expression that plays *sequence* on an Image Number, in Maya's own words."""
        first = sequence.start if sequence.cyclic else sequence.start - 1
        since = f"frame {'-' if first > 0 else '+'} {abs(first)}" if first else "frame"
        if sequence.count is None:
            return f".O[0] = {since};"
        if not sequence.cyclic:
            return f".O[0] = clamp(0, {sequence.count}, {since});"
        return f".O[0] = {since} - {sequence.count} * floor(({since}) / {sequence.count}) + 1;"

    @classmethod
    def read(cls, text: str) -> Optional[ImageSequence]:
        """What an expression of *text* plays on an Image Number, its first image numbered 1;
        ``None`` where it does anything else."""
        made = MaExpression.read(text)
        plays = (re.fullmatch(rf"O\[0\] = {form}", made.program) for form in cls._FORMS) if made is not None else ()
        found = next(filter(None, plays), None)
        if found is None:
            return None
        held = found.groupdict()
        first = int(held["by"] or 0) * (1 if held["sign"] == "-" else -1)
        cyclic = "floor" in made.program
        return ImageSequence(1, first if cyclic else first + 1, int(held["count"]) if held.get("count") else None, cyclic)

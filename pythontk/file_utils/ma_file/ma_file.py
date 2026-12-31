# !/usr/bin/python
# coding=utf-8
"""A Maya scene file asked and edited where it lies, with no Maya."""

from __future__ import annotations

import os
import re
from typing import Callable, Dict, FrozenSet, List, Mapping, Optional

from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.ma_file.ma_text import MaText

__all__ = ["MaFile"]


class _MaFileInternal:
    """A ``.ma``'s lines as bytes that survive a rewrite."""

    #: A header record (``fileInfo "key" "value";``), its strings as the file escapes them.
    _FILE_INFO = re.compile(rf'^fileInfo\s+"({MaText.WITHIN})"\s+"({MaText.WITHIN})"\s*;')
    #: A file node's texture path (``setAttr ".ftn" -type "string" "...";``).
    _TEXTURE = re.compile(
        r'^(\s*setAttr\s+"\.(?:ftn|fileTextureName)"\s+-type\s+"string"\s+")'
        rf'({MaText.WITHIN})("\s*;.*)$',
        re.S,
    )

    @staticmethod
    def _lines(path: str) -> List[str]:
        """The file as lines, one character per byte (latin-1), each with its own line
        ending: what :meth:`_write` puts back byte for byte."""
        with open(path, "r", encoding="latin-1", newline="") as fh:
            return fh.readlines()

    @staticmethod
    def _write(path: str, lines: List[str]) -> None:
        """Write :meth:`_lines`' *lines* back to *path*, atomically."""
        data = "".join(lines).encode("latin-1")

        def write(part: str) -> None:
            with open(part, "wb") as fh:
                fh.write(data)

        FileUtils.atomic_write(path, write)

    @staticmethod
    def _held(text: str, codec: str) -> str:
        """*text* as :meth:`_lines` holds it in a file written in *codec*."""
        return text.encode(codec).decode("latin-1")

    @staticmethod
    def _said(held: str, codec: str, errors: str = "strict") -> str:
        """What a string :meth:`_lines` holds says, its escapes undone."""
        return MaText.unquoted(held.encode("latin-1").decode(codec, errors))

    @classmethod
    def _names_in_bytes(cls, path: str, names: FrozenSet[bytes], chunk_size: int) -> bool:
        """Whether the file at *path* holds one of *names* anywhere, read in overlapping
        chunks: a name cut by a read still matches, the first hit ends the read, and a
        scene of any size costs one chunk of memory."""
        overlap = max(len(name) for name in names) - 1
        with open(path, "rb") as fh:
            tail = b""
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    return False
                window = tail + chunk
                if any(name in window for name in names):
                    return True
                tail = window[-overlap:] if overlap else b""


class MaFile(_MaFileInternal):
    """A Maya scene on disk: its header records read and stamped, its texture paths
    renamed, its rig logic asked, each without Maya and without the scene being read.

    An edit keeps every other byte: the file's own code page (its ``//Codeset:`` line,
    :meth:`MaText.codec`), each line's own ending, and nothing written until the whole
    result is spelled (so a value the code page cannot hold leaves the file as it was).
    """

    #: A header ends at the first node; a file with none is read this far.
    HEADER_LINES = 20000
    #: The node types that mean a rule moves something, so a scene holding one has rig
    #: logic its keys do not state.
    RIG_LOGIC_TYPES: FrozenSet[str] = frozenset(
        {
            "parentConstraint",
            "pointConstraint",
            "orientConstraint",
            "scaleConstraint",
            "aimConstraint",
            "poleVectorConstraint",
            "geometryConstraint",
            "normalConstraint",
            "tangentConstraint",
            "pointOnPolyConstraint",  # what rides a surface: Constrain > Rivet makes one of these
            "uvPin",
            "proximityPin",
            "expression",
            "ikHandle",
            "motionPath",
            "pointOnCurveInfo",
            "nearestPointOnCurve",
            "animCurveUL",  # set-driven keys
            "animCurveUA",
            "animCurveUU",
            # A matrix network into offsetParentMatrix: the largest population on a
            # production module, so a rig of nothing else is one too.
            "multMatrix",
            "blendMatrix",
        }
    )

    @classmethod
    def file_info(cls, path: str) -> Dict[str, str]:
        """The ``fileInfo`` records of the ``.ma`` at *path*, read from its header alone.

        Parameters:
            path: The file.

        Returns:
            ``{key: value}`` in the file's order, each decoded in the file's code page;
            ``{}`` for a file that is not a ``.ma`` or cannot be read.
        """
        found: Dict[str, str] = {}
        if os.path.splitext(str(path))[1].lower() != ".ma":
            return found
        try:
            with open(path, "r", encoding="latin-1", newline="") as fh:
                lines = []
                for count, line in enumerate(fh):
                    if line.startswith("createNode") or count > cls.HEADER_LINES:
                        break
                    lines.append(line)
            codec = MaText.codec(path)
            for line in lines:
                match = cls._FILE_INFO.match(line)
                if match:
                    key, value = (cls._said(group, codec, "replace") for group in match.groups())
                    found[key] = value
        except (OSError, ValueError):
            return {}
        return found

    #: The node types a file's time setup is read of, beside the nodes every scene has
    #: (its time node): the script nodes, one of which holds what its time slider plays.
    CLOCK_TYPES: FrozenSet[str] = frozenset({"script"})

    @classmethod
    def clock(cls, path: str) -> Dict[str, float]:
        """The time setup the ``.ma`` at *path* states, read of its header and
        :attr:`CLOCK_TYPES` alone (``MaText.load``'s *only*): what a host that adds the
        file to a scene adopts, since Maya takes a clock only from a file it opens.

        Parameters:
            path: The file.

        Returns:
            ``fps``, ``frame_start``, ``frame_end``, ``anim_start``, ``anim_end`` and
            ``frame_current``, as the whole reading of the file gives them
            (``MaTextScene.time_setup``); ``{}`` for a file that is not a ``.ma`` or
            cannot be read.
        """
        from pythontk.file_utils.ma_file.ma_eval import MaEval  # each reads a scene: not what a header needs
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene

        if os.path.splitext(str(path))[1].lower() != ".ma":
            return {}
        try:
            text = MaText.load(path, only=cls.CLOCK_TYPES)
        except (OSError, ValueError):
            return {}
        return MaTextScene(text, MaEval(text)).time_setup()

    @classmethod
    def stamp_file_info(cls, path: str, info: Mapping[str, str]) -> None:
        """Write *info* into the header of the ``.ma`` at *path* as ``fileInfo`` records,
        each replacing the record of its key.

        Parameters:
            path: The file, rewritten in place.
            info: ``{key: value}``.

        Raises:
            OSError: The file could not be rewritten (it is left as it was).
            ValueError: A value the file's code page cannot spell (it is left as it was).
        """
        lines = cls._lines(path)
        codec = MaText.codec(path)
        newline = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
        stamped = [
            cls._held(f"fileInfo {MaText.quoted(key)} {MaText.quoted(str(value))};{newline}", codec)
            for key, value in info.items()
        ]
        out: List[str] = []
        inserted = False
        for line in lines:
            match = None if inserted else cls._FILE_INFO.match(line)
            if match and MaText.unquoted(match.group(1)) in info:
                continue
            if not inserted and line.startswith("createNode"):
                out.extend(stamped)
                inserted = True
            out.append(line)
        if not inserted:
            out.extend(stamped)
        cls._write(path, out)

    @classmethod
    def repath_textures(cls, path: str, repath: Callable[[str], Optional[str]]) -> int:
        """Rename the texture paths the file nodes of the ``.ma`` at *path* state.

        Parameters:
            path: The file, rewritten in place when a path changed.
            repath: Given a stated path, the path to state in its place, or None to keep
                it. Where a texture goes is the caller's rule; a path is written with
                forward slashes, as the format writes one.

        Returns:
            How many lines changed.

        Raises:
            OSError: The file could not be read or rewritten.
            ValueError: A path the file's code page cannot spell.
        """
        lines = cls._lines(path)
        codec = MaText.codec(path)
        changed = 0
        for index, line in enumerate(lines):
            match = cls._TEXTURE.match(line)
            if not match:
                continue
            new = repath(cls._said(match.group(2), codec))
            if new is None:
                continue
            spelled = MaText.quoted(str(new).replace("\\", "/"))[1:-1]
            lines[index] = match.group(1) + cls._held(spelled, codec) + match.group(3)
            changed += 1
        if changed:
            cls._write(path, lines)
        return changed

    @classmethod
    def has_rig_logic(cls, path: str, chunk_size: int = 1 << 20) -> bool:
        """Whether the scene at *path* declares a node of :attr:`RIG_LOGIC_TYPES`.

        A ``.ma`` is asked by the type each ``createNode`` line names. A ``.mb`` holds its
        type names as plain strings, so its bytes are searched for them: a name that sits
        in string data there reads as a hit, which a caller that only asks a question by
        it can afford. Both stop at the first hit.

        Parameters:
            path: The scene.
            chunk_size: How many bytes of a ``.mb`` are read at a time.

        Returns:
            False for a file of another kind, or one that cannot be read.
        """
        ext = os.path.splitext(str(path))[1].lower()
        names = frozenset(name.encode("ascii") for name in cls.RIG_LOGIC_TYPES)
        try:
            if ext == ".mb":
                return cls._names_in_bytes(path, names, chunk_size)
            if ext != ".ma":
                return False
            with open(path, "rb") as fh:
                for line in fh:
                    if line.startswith(b"createNode "):
                        words = line.split(None, 2)
                        if len(words) > 1 and words[1] in names:
                            return True
        except OSError:
            return False
        return False

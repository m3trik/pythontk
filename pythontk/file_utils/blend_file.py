# !/usr/bin/python
# coding=utf-8
"""A ``.blend`` asked with no Blender: which kinds of data its blocks hold."""

from __future__ import annotations

import os
import struct
from typing import BinaryIO, FrozenSet, List, Optional, Set, Tuple

from pythontk.file_utils.file_dependencies import FileDependencies

__all__ = ["BlendFile"]


class _BlendFileInternal:
    """The two things a ``.blend`` states about its blocks: each one's kind, by number,
    and the catalog that names those numbers."""

    MAGIC = b"BLENDER"

    @classmethod
    def _blocks(cls, fh: BinaryIO) -> Optional[Tuple[Set[int], bytes, str]]:
        """Walk the block headers of the open file, skipping each payload.

        Both layouts are read: the 12-byte header of files before 5.0 (4- or 8-byte
        pointers, either byte order, 20- or 24-byte block headers) and 5.0's, which states
        its own size and has 32-byte block headers.

        Returns:
            ``(the kind numbers seen, the catalog's bytes, the byte order)``, or None for
            a file that is not a ``.blend`` or ends before its catalog.
        """
        if fh.read(len(cls.MAGIC)) != cls.MAGIC:
            return None
        head = fh.read(10)
        if head[:2].isdigit():  # 5.0+: the header states its own size
            fh.seek(int(head[:2]))
            order, block = "<", struct.Struct("<4siQqq")
            kind_at, size_at = 1, 3
        else:
            order = "<" if head[1:2] == b"v" else ">"
            pointer = "Q" if head[0:1] == b"-" else "I"
            fh.seek(12)
            block = struct.Struct(f"{order}4si{pointer}ii")
            kind_at, size_at = 3, 1
        seen: Set[int] = set()
        catalog = None
        while True:
            raw = fh.read(block.size)
            if len(raw) < block.size:
                break
            fields = block.unpack(raw)
            code, size = fields[0], fields[size_at]
            if code == b"ENDB":
                break
            if code == b"DNA1":
                catalog = fh.read(size)
                continue
            seen.add(fields[kind_at])
            fh.seek(size, 1)
        return None if catalog is None else (seen, catalog, order)

    @staticmethod
    def _struct_names(catalog: bytes, order: str) -> List[str]:
        """The struct names of a ``DNA1`` catalog, in the order blocks number them.

        The catalog is ``SDNA``, then ``NAME`` (field names), ``TYPE`` (type names),
        ``TLEN`` (a size per type) and ``STRC`` (per struct: its type, a field count and a
        type and name per field), each part on a 4-byte boundary.
        """
        at = 8  # past SDNA and NAME

        def count() -> int:
            nonlocal at
            value = struct.unpack_from(order + "i", catalog, at)[0]
            at += 4
            return value

        def strings(total: int) -> List[str]:
            nonlocal at
            out = []
            for _ in range(total):
                end = catalog.index(b"\0", at)
                out.append(catalog[at:end].decode("ascii", "replace"))
                at = end + 1
            at = (at + 3) & ~3
            return out

        strings(count())  # the field names: not needed
        at += 4  # TYPE
        types = strings(count())
        at += 4 + 2 * len(types)  # TLEN and its sizes
        at = (at + 3) & ~3
        at += 4  # STRC
        names = []
        for _ in range(count()):
            type_index, fields = struct.unpack_from(order + "hh", catalog, at)
            at += 4 + 4 * fields
            names.append(types[type_index])
        return names


class BlendFile(_BlendFileInternal):
    """A ``.blend`` on disk, asked what it holds without Blender.

    Built, not adopted. Blender reads the file exactly, but a question asked before
    any Blender runs is the point; Blender Asset Tracer, the maintained reader, runs
    inside Blender since 2.0 and is GPL, a dependency this package's license does not
    take. The block headers and the file's own catalog are all a question of kinds needs.
    """

    EXTENSION = ".blend"
    #: The kinds that mean a rule moves something: every constraint (an object's or a pose
    #: bone's, IK among them) is a ``bConstraint``, every driver a ``ChannelDriver``.
    RIG_LOGIC_STRUCTS: FrozenSet[str] = frozenset({"bConstraint", "ChannelDriver"})

    @classmethod
    def block_structs(cls, path: str) -> Optional[Set[str]]:
        """The struct names of every data block written to the ``.blend`` at *path*.

        Parameters:
            path: The file; gzip and zstd wrappers are undone where this interpreter can
                (:meth:`FileDependencies.open_decompressed`).

        Returns:
            The names, or None when the file cannot be read (no decoder for its
            compression, cut short, not a ``.blend``): what "unknown" costs is the
            caller's to decide, so it is never an empty set.
        """
        try:
            fh = FileDependencies.open_decompressed(path)
            if fh is None:
                return None
            with fh:
                read = cls._blocks(fh)
            if read is None:
                return None
            seen, catalog, order = read
            names = cls._struct_names(catalog, order)
            return {names[index] for index in seen if 0 <= index < len(names)}
        except (OSError, struct.error, ValueError, IndexError, EOFError):
            return None

    @classmethod
    def has_rig_logic(cls, path: str) -> bool:
        """Whether the ``.blend`` at *path* holds a block of :attr:`RIG_LOGIC_STRUCTS`.

        Parameters:
            path: The file.

        Returns:
            True also for a ``.blend`` that cannot be read: to a caller that asks a
            question by it, that guess costs one question too many, never a rig lost
            unasked. False for a file of another kind, or none.
        """
        if os.path.splitext(str(path))[1].lower() != cls.EXTENSION or not os.path.isfile(path):
            return False
        structs = cls.block_structs(path)
        return structs is None or bool(structs & cls.RIG_LOGIC_STRUCTS)

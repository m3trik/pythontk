# !/usr/bin/python
# coding=utf-8
"""A ``.blend`` asked with no Blender: which kinds of data its blocks hold, and which files they read."""

from __future__ import annotations

import functools
import os
import re
import struct
from typing import BinaryIO, Collection, Dict, FrozenSet, List, Optional, Pattern, Set, Tuple

from pythontk.file_utils.file_dependencies import FileDependencies

__all__ = ["BlendFile"]


class _BlendFileInternal:
    """What a ``.blend`` states about its blocks: each one's kind, by number, and the
    catalog that names those numbers and lays out each kind."""

    MAGIC = b"BLENDER"

    @classmethod
    def _blocks(
        cls, fh: BinaryIO, wanted: Collection[int] = ()
    ) -> Optional[Tuple[Set[int], "_Catalog", List[Tuple[int, bytes]]]]:
        """Walk the block headers of the open file, skipping each payload but the *wanted*
        kinds'.

        Both layouts are read: the 12-byte header of files before 5.0 (4- or 8-byte
        pointers, either byte order, 20- or 24-byte block headers) and 5.0's, which states
        its own size and has 32-byte block headers.

        Returns:
            ``(the kind numbers seen, the catalog, (kind, payload) of each wanted block)``,
            or None for a file that is not a ``.blend`` or ends before its catalog.
        """
        if fh.read(len(cls.MAGIC)) != cls.MAGIC:
            return None
        head = fh.read(5)  # no more than the shorter header: a zstd stream may go forward only
        if head[:2].isdigit():  # 5.0+: the header states its own size
            fh.seek(int(head[:2]))
            order, block = "<", struct.Struct("<4siQqq")
            kind_at, size_at, wide = 1, 3, 8
        else:
            order = "<" if head[1:2] == b"v" else ">"
            pointer = "Q" if head[0:1] == b"-" else "I"
            block = struct.Struct(f"{order}4si{pointer}ii")
            kind_at, size_at, wide = 3, 1, struct.calcsize("=" + pointer)
        seen: Set[int] = set()
        held: List[Tuple[int, bytes]] = []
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
            if fields[kind_at] in wanted:
                held.append((fields[kind_at], fh.read(size)))
            else:
                fh.seek(size, 1)
        return None if catalog is None else (seen, _Catalog(catalog, order, wide), held)

    @classmethod
    def _read(cls, path: str, wanted: Collection[int] = ()) -> Optional[Tuple[Set[int], "_Catalog", List[Tuple[int, bytes]]]]:
        """:meth:`_blocks` of the file at *path*, whatever wraps it; None where it cannot be read."""
        try:
            fh = FileDependencies.open_decompressed(path)
            if fh is None:
                return None
            with fh:
                return cls._blocks(fh, wanted)
        except (OSError, struct.error, ValueError, IndexError, EOFError):
            return None


class _Catalog:
    """A ``.blend``'s own account of its kinds (``DNA1``), in the order blocks number them.

    It is ``SDNA``, then ``NAME`` (field names), ``TYPE`` (type names), ``TLEN`` (a size per
    type) and ``STRC`` (per struct: its type, a field count and a type and name per field),
    each part on a 4-byte boundary.

    Parameters:
        catalog: Its bytes.
        order: The file's byte order, as ``struct`` spells it.
        pointer: The size of a pointer in it.
    """

    def __init__(self, catalog: bytes, order: str, pointer: int) -> None:
        self.pointer = pointer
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

        fields = strings(count())
        at += 4  # TYPE
        types = strings(count())
        at += 4  # TLEN
        #: The bytes each type takes.
        self.sizes: Dict[str, int] = dict(zip(types, struct.unpack_from(f"{order}{len(types)}h", catalog, at)))
        at = (at + 2 * len(types) + 3) & ~3
        at += 4  # STRC
        #: Each kind's name and its fields, ``(type, name)``: ``("char", "name[1024]")``.
        self.kinds: List[Tuple[str, List[Tuple[str, str]]]] = []
        for _ in range(count()):
            type_index, total = struct.unpack_from(order + "hh", catalog, at)
            words = struct.unpack_from(f"{order}{2 * total}h", catalog, at + 4)
            at += 4 + 4 * total
            self.kinds.append((types[type_index], [(types[of], fields[name]) for of, name in zip(words[::2], words[1::2])]))

    def place(self, kind: int, wanted: Pattern[str]) -> Optional[Tuple[int, int]]:
        """Where the first field *wanted* matches (``char name[1024]``) begins in a block of
        *kind*, and the bytes it takes; None where it has none."""
        start = 0
        for of, name in self.kinds[kind][1]:
            size = self.pointer if name.startswith(("*", "(*")) else self.sizes[of]
            for many in re.findall(r"\[(\d+)\]", name):
                size *= int(many)
            if wanted.match(f"{of} {name}"):
                return start, size
            start += size
        return None


class BlendFile(_BlendFileInternal):
    """A ``.blend`` on disk, asked what it holds and what it reads without Blender.

    Built, not adopted. Blender reads the file exactly, but a question asked before
    any Blender runs is the point; Blender Asset Tracer, the maintained reader, runs
    inside Blender since 2.0 and is GPL, a dependency this package's license does not
    take. The blocks and the file's own catalog are all such a question needs.
    """

    EXTENSION = ".blend"
    #: The kinds that mean a rule moves something: every constraint (an object's or a pose
    #: bone's, IK among them) is a ``bConstraint``, every driver a ``ChannelDriver``.
    RIG_LOGIC_STRUCTS: FrozenSet[str] = frozenset({"bConstraint", "ChannelDriver"})
    #: The kinds that read a file. Where a render, a bake or a cache is written is none.
    FILE_STRUCTS: FrozenSet[str] = frozenset(
        "CacheFile CacheFileLayer Image ImageView Library MeshCacheModifierData MovieClip "
        "NodeShaderScript NodeShaderTexIES VFont Volume bSound".split()
    )
    #: The kinds that name a folder a simulation plays from.
    CACHE_STRUCTS: FrozenSet[str] = frozenset({"PointCache", "FluidDomainSettings", "OceanModifierData"})
    #: The folder beside a scene that holds those it keeps on disk and names nowhere, by the scene's own name.
    CACHE_FOLDER = "blendcache_{}"
    #: The field that names it; ``name`` in a kind older than the field's own word.
    _PATH_FIELD = re.compile(r"char (?:name|filepath|path|cache_directory|cachepath)\[1024\]$")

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
        read = cls._read(path)
        if read is None:
            return None
        seen, catalog, _held = read
        return {catalog.kinds[index][0] for index in seen if 0 <= index < len(catalog.kinds)}

    @classmethod
    def files(cls, path: str) -> Optional[Dict[str, str]]:
        """The files the ``.blend`` at *path* reads: its images, sounds, clips, fonts, volumes,
        caches and the libraries it links (whose own files are theirs to name).

        Parameters:
            path: The file, as :meth:`block_structs` takes it.

        Returns:
            ``{as the file names it: its absolute path}``, there or not, in the file's order;
            None when the file cannot be read, as :meth:`block_structs`.
        """
        return cls._named(path, cls.FILE_STRUCTS)

    @classmethod
    def cache_folders(cls, path: str) -> Optional[List[str]]:
        """The folders on disk the simulations of the ``.blend`` at *path* play from: the one beside it named after it
        (:attr:`CACHE_FOLDER`), and each it names. A geometry nodes bake put in a folder of its own is not told.

        Parameters:
            path: The file, as :meth:`block_structs` takes it.

        Returns:
            Their absolute paths, those that hold something; None when the file cannot be read, as :meth:`block_structs`.
        """
        named = cls._named(path, cls.CACHE_STRUCTS)
        if named is None:
            return None
        folder, name = os.path.split(os.path.abspath(path))
        own = os.path.join(folder, cls.CACHE_FOLDER.format(os.path.splitext(name)[0]))
        return [each for each in dict.fromkeys((own, *named.values())) if os.path.isdir(each) and os.listdir(each)]

    @classmethod
    def _named(cls, path: str, structs: Collection[str]) -> Optional[Dict[str, str]]:
        """``{as the file names it: its absolute path}`` for each path a block of *structs* names."""
        whole = os.path.abspath(path)
        try:
            stood = os.stat(whole)
            said = cls._said(whole, stood.st_mtime_ns, stood.st_size)
        except OSError:
            return None
        folder = os.path.dirname(whole)
        return {
            each: os.path.normpath(os.path.join(folder, each[2:]) if each.startswith("//") else each)
            for kind, each in said
            if kind in structs
        }

    @staticmethod
    @functools.lru_cache(maxsize=8)
    def _said(path: str, _mtime: int, _size: int) -> Tuple[Tuple[str, str], ...]:
        """``(kind, path)`` for each path the file names, in its order: one reading for every question about the file as
        it stands, for it is walked twice (its catalog comes last) and may be compressed. One that cannot be read is an
        ``OSError``, so it is asked again the next time."""
        cls = BlendFile
        read = cls._read(path)
        if read is None:
            raise OSError(f"{path} cannot be read")
        catalog, places = read[1], {}
        for index, (name, _fields) in enumerate(catalog.kinds):
            place = catalog.place(index, cls._PATH_FIELD) if name in cls.FILE_STRUCTS | cls.CACHE_STRUCTS else None
            if place is not None:
                places[index] = (*place, catalog.sizes[name])
        read = cls._read(path, places) if places else read
        found = []
        for kind, data in read[2] if read is not None else ():
            start, size, stride = places[kind]
            for at in range(start, len(data), stride):
                said = data[at : at + size].split(b"\0", 1)[0].decode("utf-8", "surrogateescape")
                if said:
                    found.append((catalog.kinds[kind][0], said))
        return tuple(found)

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

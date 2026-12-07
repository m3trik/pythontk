# !/usr/bin/python
# coding=utf-8
"""Rewrite the payload of a binary FBX -- no DCC, no FBX SDK.

:class:`FbxMedia` is the writer :mod:`fbx_file` deliberately is not, scoped to
the edits a hand-off pipeline needs on its scratch copy: replacing the
``Video`` objects' ``Content`` payloads -- the textures
``FBXExportEmbeddedTextures`` copies into the file at full authoring
resolution (:meth:`FbxMedia.downsize`), and the grayscale ones FBX2glTF would
pack as white (:meth:`FbxMedia.expand_grayscale`) -- dropping animation
takes the converter would bake for nothing (:meth:`FbxMedia.drop_takes`),
merging the takes an importer would otherwise play only one of into one
(:meth:`FbxMedia.merge_takes`), dropping the apparatus of a baked rig
(:meth:`FbxMedia.drop_apparatus`), and
embedding the files the scene records name by file name -- the lightmaps, the
reflection probe, the shadow maps -- so a deliverable needs nothing beside it
(:meth:`FbxMedia.embed_dependencies`). Everything else is copied byte for
byte. Only the record headers are re-serialized, because binary FBX stores
every record's end as an *absolute* offset, so one payload that changes size
moves every header after it.

Why it exists: measured on a production assembly, the FBX handed to FBX2glTF
was 366 MB, 353 MB of it 4096x4096 PNG, every byte of which the texture pass
afterwards resized to 2048 and threw away. Downsizing the images *in the FBX*
to that same ceiling loses nothing the deliverable would have kept, and it
runs on the pipeline's scratch payload, so the live scene is never touched --
the alternative, restaging the scene's file nodes and restoring them
afterwards, is exactly the pattern a DCC crash turns into corrupted texture
paths. Measured quiet, end to end: the push went from 419 s to 333 s -- the
converter ~365 -> ~290 s (a fifth: its cost is mostly the animation it bakes
over every node, not the images -- a 12 MB textureless export of the same
scene still took over 300 s), and every pass after it now reads 2K images
(sidecar 17 -> 9 s, optimize 21 -> 10 s), with ~600 MB less scratch per push.

Example:
    >>> FbxMedia.embedded("scene.fbx")[0]
    {'name': 'wall_Base_color.png', 'format': 'PNG', 'size': (4096, 4096), 'bytes': 19500000}
    >>> FbxMedia.downsize("scene.fbx", "scene_2k.fbx", max_size=2048)
    {'images': 29, 'resized': 27, 'before': 353200000, 'after': 61000000}
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import mmap
import ntpath
import os
import posixpath
import re
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from pythontk.core_utils.engines.scene_export._effect_keys import EffectKeys
from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord
from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.engines.scene_export.scene_records import Scope, SceneRecords
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.file_dependencies import FileDependencies
from pythontk.file_utils.mesh_convert.fbx_file import FBX_MAGIC, FbxFile

logger = logging.getLogger(__name__)


@dataclass
class _Record:
    """One binary-FBX node record, held as raw byte spans."""

    name: bytes
    prop_count: int
    #: The property list, verbatim (type tags included).
    props: Any
    children: List["_Record"] = field(default_factory=list)
    #: Bytes between the last child and the record's end -- the NULL sentinel
    #: a record with children carries, copied rather than reasoned about.
    tail: bytes = b""
    #: A replacement property list, when this record is being rewritten.
    replaced: Optional[bytes] = None
    size: int = 0

    @property
    def payload(self) -> Any:
        return self.props if self.replaced is None else self.replaced


class _TakeCurves:
    """The takes of one parsed FBX as curves to write: each take's base layer
    and the one curve of a Model's property on it, found or added with the
    objects and connections a reader reaches it by. :meth:`close` declares what
    was added."""

    def __init__(self, media: type, roots: List["_Record"], hlen: int) -> None:
        self._media = media
        self._hlen = hlen
        self.sections = {record.name: record for record in roots}
        self._objects = self.sections.get(b"Objects")
        self._connections = self.sections.get(b"Connections")
        #: Whether the file has the sections a curve is written into.
        self.writable = self._objects is not None and self._connections is not None
        self.records: Dict[int, _Record] = {}
        self.stacks: Dict[str, int] = {}
        self._layers: Dict[int, List[int]] = {}
        self._curves: Dict[Tuple[int, int, str, str], int] = {}
        self._added: Dict[bytes, int] = {}
        if not self.writable:
            return
        for record in self._objects.children:
            head = media._scalars(record)
            if head and isinstance(head[0], int):
                self.records[head[0]] = record
        for uid, name in media._stacks(self.sections).items():
            self.stacks.setdefault(name, uid)
        owner: Dict[int, int] = {}
        driven: Dict[int, List[Tuple[int, str]]] = {}
        curves: List[Tuple[int, int, str]] = []
        for row in (media._scalars(c) for c in self._connections.children):
            if len(row) < 3 or row[1] not in self.records:
                continue
            kind = self.records[row[1]].name
            prop = row[3].decode("utf-8", "replace") if len(row) > 3 and isinstance(row[3], bytes) else ""
            if kind == b"AnimationLayer":
                self._layers.setdefault(row[2], []).append(row[1])
            elif kind == b"AnimationCurveNode":
                if prop:
                    driven.setdefault(row[1], []).append((row[2], prop))
                elif row[0] == b"OO":
                    owner[row[1]] = row[2]
            elif kind == b"AnimationCurve":
                curves.append((row[1], row[2], prop))
        for curve, node, component in curves:
            for target, prop in driven.get(node, ()):
                if node in owner:
                    self._curves.setdefault((owner[node], target, prop, component), curve)
        self._taken = media._taken_ids(roots, self._objects)

    def _add(self, kind: bytes, label: str, key: str, children: Sequence["_Record"] = ()) -> int:
        media, s = self._media, self._media._pack_string
        uid = media._media_id(f"{kind.decode()}:{key}", self._taken)
        self._taken.add(uid)
        text = label.encode("utf-8") + b"\x00\x01" + kind.replace(b"Animation", b"Anim")
        record = media._new_record(kind, [media._pack_long(uid), s(text), s(b"")], children, self._hlen)
        # The FBX SDK reads a layer as a block even when it is empty: one
        # with no closing NULL drops the file's every take (measured in
        # Unity 6000.3, 2026-12-06; Blender's writer special-cases it too).
        record.tail = record.tail or b"\0" * (self._hlen + 1)
        self._objects.children.append(record)
        self.records[uid] = record
        self._added[kind] = self._added.get(kind, 0) + 1
        return uid

    def _wire(self, child: int, parent: int, prop: Optional[str] = None) -> None:
        self._connections.children.append(self._media._connection(child, parent, prop, self._hlen))

    def stack(self, take: str) -> "_Record":
        """*take*'s stack, added where the file has none."""
        if take not in self.stacks:
            self.stacks[take] = self._add(b"AnimationStack", take, take)
        return self.records[self.stacks[take]]

    def _base_layer(self, take: str) -> int:
        """*take*'s first layer, the one both DCCs key, added to a stack with none."""
        stack = self.stacks[take]
        if not self._layers.get(stack):
            self._layers[stack] = [self._add(b"AnimationLayer", "BaseLayer", take)]
            self._wire(self._layers[stack][0], stack)
        return self._layers[stack][0]

    def find(self, take: str, model: int, prop: str, component: str) -> Optional["_Record"]:
        """The curve of *model*'s *prop* ``component`` in *take*; ``None`` when
        its base layer has none."""
        layers = self._layers.get(self.stacks.get(take, 0)) or (0,)
        return self.records.get(self._curves.get((layers[0], model, prop, component), 0))

    def curve(
        self, take: str, model: int, prop: str, component: str, label: str, rest: Mapping[str, float]
    ) -> "_Record":
        """:meth:`find`'s curve, added where the take has none: a curve node
        named *label* declaring each component of *rest* at its value there."""
        found = self.find(take, model, prop, component)
        if found is not None:
            return found
        media, hlen = self._media, self._hlen
        s = media._pack_string
        layer = self._base_layer(take)
        real = lambda value: b"D" + struct.pack("<d", float(value))  # noqa: E731
        number = [s(b"Number"), s(b""), s(b"A")]
        rows = [media._new_record(b"P", [s(c.encode()), *number, real(v)], (), hlen) for c, v in rest.items()]
        key = f"{take}:{model}:{prop}"
        node = self._add(b"AnimationCurveNode", label, key, [media._new_record(b"Properties70", (), rows, hlen)])
        default = media._new_record(b"Default", [real(rest[component])], (), hlen)
        version = media._new_record(b"KeyVer", [media._pack_int(4009)], (), hlen)
        curve = self._add(b"AnimationCurve", "", f"{key}:{component}", [default, version])
        self._wire(node, layer)
        self._wire(node, model, prop)
        self._wire(curve, node, component)
        self._curves[(layer, model, prop, component)] = curve
        return self.records[curve]

    def close(self) -> None:
        """Declare what was added in the file's ``Definitions``."""
        self._media._shift_definitions(self.sections, self._added, self._hlen)


class _FbxMediaInternal:
    """Parse and re-serialize helpers for :class:`FbxMedia`."""

    #: Containers rewritten in place. Anything else (DDS, TGA, EXR, ...) is
    #: left as found: the point is to shrink what the converter will read and
    #: re-embed, and those it either ignores or cannot decode.
    REWRITABLE_FORMATS = ("PNG", "JPEG")

    #: Pixel modes resized as they are; every other mode is converted to RGB
    #: or RGBA first (palette, bilevel), or skipped (16-bit, float) so a depth
    #: the FBX carried is never silently halved here.
    RESIZABLE_MODES = ("L", "LA", "RGB", "RGBA")

    #: Pixel modes a PNG or JPEG decodes to with no green or blue channel --
    #: what :meth:`FbxMedia.expand_grayscale` rewrites. A palette image is not
    #: one: it decodes to RGB(A).
    GRAYSCALE_MODES = ("1", "L", "LA", "I;16", "I;16B", "I;16L")

    _FOOTER_TAIL = 4 + 4 + 120 + 16  # zeros, version, zeros, magic

    #: The objects an animation take owns, owner first: a stack holds layers,
    #: a layer holds curve nodes, a curve node holds curves.
    TAKE_CHAIN = (
        b"AnimationStack",
        b"AnimationLayer",
        b"AnimationCurveNode",
        b"AnimationCurve",
    )
    #: The sounds it owns, owner first: a stack holds audio layers, a layer
    #: the clips playing on it.
    SOUND_CHAIN = (b"AnimationStack", b"AudioLayer", b"Audio")

    @staticmethod
    def _header_fmt(wide: bool) -> Tuple[str, int]:
        return ("<QQQ", 24) if wide else ("<III", 12)

    @classmethod
    def _parse(cls, buf, pos: int, wide: bool) -> Tuple[Optional[_Record], int]:
        """Parse the record at *pos*; ``(None, end)`` for a NULL record.

        Raises:
            ValueError: A record that ends before it starts, past the buffer
                or past its parent -- a truncated or corrupt file.
        """
        fmt, hlen = cls._header_fmt(wide)
        end, count, plen = struct.unpack_from(fmt, buf, pos)
        if end and not pos < end <= len(buf):
            raise ValueError("truncated or corrupt FBX record")
        name_len = buf[pos + hlen]
        name_start = pos + hlen + 1
        name = bytes(buf[name_start : name_start + name_len])
        props_start = name_start + name_len
        if end == 0:
            return None, props_start
        props = buf[props_start : props_start + plen]
        cur = props_start + plen
        sentinel = hlen + 1
        children: List[_Record] = []
        while cur < end - sentinel:
            if struct.unpack_from(fmt, buf, cur)[0] == 0:
                break
            child, cur = cls._parse(buf, cur, wide)
            if cur > end:
                # Its overrun would swallow its siblings and the next record
                # into its tail, which a rewrite then emits twice.
                raise ValueError("truncated or corrupt FBX record")
            children.append(child)
        return _Record(name, count, props, children, bytes(buf[cur:end])), end

    @classmethod
    def _measure(cls, record: _Record, hlen: int) -> int:
        """Set and return the serialized size of *record* and its subtree."""
        size = hlen + 1 + len(record.name) + len(record.payload) + len(record.tail)
        for child in record.children:
            size += cls._measure(child, hlen)
        record.size = size
        return size

    @classmethod
    def _emit(cls, record: _Record, out, pos: int, wide: bool) -> int:
        """Write *record* at absolute *pos*; return the position after it."""
        fmt, hlen = cls._header_fmt(wide)
        payload = record.payload
        end = pos + record.size
        out.write(struct.pack(fmt, end, record.prop_count, len(payload)))
        out.write(bytes((len(record.name),)))
        out.write(record.name)
        out.write(payload)
        cur = pos + hlen + 1 + len(record.name) + len(payload)
        for child in record.children:
            cur = cls._emit(child, out, cur, wide)
        out.write(record.tail)
        return end

    @classmethod
    def _load(cls, buf) -> Tuple[int, List[_Record], bytes, bytes]:
        """``(version, roots, footer_id, footer_magic)`` of a binary FBX buffer.

        Raises:
            ValueError: Not a binary FBX, a truncated or corrupt one, or a
                footer this writer cannot re-emit faithfully (the caller then
                leaves the file alone).
        """
        if bytes(buf[: len(FBX_MAGIC)]) != FBX_MAGIC:
            raise ValueError("not a binary FBX")
        try:
            version = struct.unpack_from("<I", buf, len(FBX_MAGIC))[0]
            wide = version >= 7500
            pos = len(FBX_MAGIC) + 4
            roots: List[_Record] = []
            while True:
                record, pos = cls._parse(buf, pos, wide)
                if record is None:
                    break
                roots.append(record)
        except (struct.error, IndexError) as error:
            # A file cut short has the magic but not the body.
            raise ValueError(f"truncated or corrupt FBX: {error}") from error
        footer = bytes(buf[pos:])
        if len(footer) < 16 + cls._FOOTER_TAIL:
            raise ValueError("unrecognised FBX footer")
        tail = footer[-cls._FOOTER_TAIL :]
        stated = struct.unpack_from("<I", tail, 4)[0]
        if tail[:4] != b"\0" * 4 or stated != version or tail[8:128] != b"\0" * 120:
            raise ValueError("unrecognised FBX footer")
        return version, roots, footer[:16], footer[-16:]

    @classmethod
    def _write(cls, out, version: int, roots: List[_Record], footer_id, magic) -> None:
        wide = version >= 7500
        hlen = cls._header_fmt(wide)[1]
        out.write(FBX_MAGIC)
        out.write(struct.pack("<I", version))
        pos = len(FBX_MAGIC) + 4
        for record in roots:
            cls._measure(record, hlen)
            pos = cls._emit(record, out, pos, wide)
        out.write(b"\0" * (hlen + 1))  # the top-level NULL record
        out.write(footer_id)
        offset = pos + hlen + 1 + len(footer_id)
        # Alignment padding as the SDK writes it: up to the next 16-byte
        # boundary, and a full 16 when already aligned.
        pad = ((offset + 15) & ~15) - offset or 16
        out.write(b"\0" * pad)
        out.write(b"\0" * 4)
        out.write(struct.pack("<I", version))
        out.write(b"\0" * 120)
        out.write(magic)

    @classmethod
    def _video_records(
        cls, roots: Iterable[_Record], wired_only: bool = False
    ) -> List[Tuple[str, _Record]]:
        """``(basename, Content record)`` for every embedded ``Video`` object.

        *wired_only* keeps only the media something is connected under -- a
        material's texture. What nothing references is a file the scene
        records name (:meth:`FbxMedia.embed_dependencies`), which no
        converter reads as a texture.
        """
        roots = list(roots)
        wired = cls._wired_ids(roots) if wired_only else None
        found: List[Tuple[str, _Record]] = []
        for root in roots:
            if root.name != b"Objects":
                continue
            for obj in root.children:
                if obj.name != b"Video":
                    continue
                if wired is not None:
                    head = cls._scalars(obj)
                    if not head or head[0] not in wired:
                        continue
                content = None
                for child in obj.children:
                    if child.name == b"Content" and child.prop_count:
                        content = child
                if content is not None and bytes(content.props[:1]) == b"R":
                    found.append((cls._video_file(obj), content))
        return found

    @classmethod
    def _sound_records(cls, roots: Iterable[_Record]) -> List[Tuple[str, _Record]]:
        """``(basename, Content record)`` for every ``Audio`` object holding
        its sound's bytes: a sound's first clip holds them, the rest an empty
        ``Content`` (the FBX SDK's rule, :meth:`_add_sounds`)."""
        found: List[Tuple[str, _Record]] = []
        for root in roots:
            for obj in root.children if root.name == b"Objects" else ():
                if obj.name != b"Audio":
                    continue
                content = cls._audio_content(obj)
                if content is not None and len(content.payload) > 5:
                    found.append((FileDependencies.file_name(cls._audio_path(obj)), content))
        return found

    @staticmethod
    def _audio_content(audio: _Record) -> Optional[_Record]:
        """The ``Content`` field of an ``Audio`` record, or ``None``."""
        return next((c for c in audio.children if c.name == b"Content"), None)

    @classmethod
    def _audio_rows(cls, audio: _Record) -> Dict[bytes, _Record]:
        """``{b"Path" | b"RelPath": P record}`` of an ``Audio`` record."""
        block = cls._find_properties(audio)
        rows = {}
        for row in block.children if block is not None else ():
            head = cls._scalars(row)
            if len(head) >= 5 and head[0] in cls._VIDEO_ROWS and isinstance(head[4], bytes):
                rows[head[0]] = row
        return rows

    @classmethod
    def _audio_path(cls, audio: _Record) -> str:
        """The file an ``Audio`` record names, as it names it: its ``Path``,
        else its ``RelPath``; ``""`` when it names none."""
        rows = cls._audio_rows(audio)
        texts = [cls._scalars(rows[key])[4].decode("utf-8", "replace") for key in cls._VIDEO_ROWS if key in rows]
        return next((text for text in texts if text), "")

    @classmethod
    def _media_records(cls, roots: Iterable[_Record]) -> List[Tuple[str, _Record]]:
        """``(basename, Content record)`` for every file the FBX embeds: its
        images and what else its ``Video`` objects hold, then its sounds."""
        roots = list(roots)
        return cls._video_records(roots) + cls._sound_records(roots)

    @staticmethod
    def _video_file(video: _Record) -> str:
        """The file name a ``Video`` record's ``Filename`` names, folder-less;
        ``""`` when it names none."""
        filename = ""
        for child in video.children:
            if child.name == b"Filename" and len(child.props) > 5:
                filename = bytes(child.props[5:]).decode("utf-8", "replace")
        return FileDependencies.file_name(filename)

    @classmethod
    def _wired_ids(cls, roots: Iterable[_Record]) -> set:
        """Every object id a connection names as the CHILD -- wired under
        something (a Video under its Texture, a Texture under its material)."""
        wired = set()
        for root in roots:
            if root.name != b"Connections":
                continue
            for record in root.children:
                row = cls._scalars(record)
                if len(row) >= 3 and isinstance(row[1], int):
                    wired.add(row[1])
        return wired

    @staticmethod
    def _raw(record: _Record) -> bytes:
        """The bytes of a single ``R`` property."""
        return bytes(record.props[5:])

    @staticmethod
    def _pack_raw(data: bytes) -> bytes:
        return b"R" + struct.pack("<I", len(data)) + data

    @staticmethod
    def _pack_string(data: bytes) -> bytes:
        return b"S" + struct.pack("<I", len(data)) + data

    @staticmethod
    def _pack_long(value: int) -> bytes:
        return b"L" + struct.pack("<q", value)

    @staticmethod
    def _pack_int(value: int) -> bytes:
        return b"I" + struct.pack("<i", value)

    @staticmethod
    def _new_record(
        name: bytes, props: Sequence[bytes], children: Sequence[_Record], hlen: int
    ) -> _Record:
        """A record built here: packed *props*, and the NULL sentinel a record
        with children closes on (*hlen* is the layout's header length)."""
        return _Record(
            name,
            len(props),
            b"".join(props),
            list(children),
            b"\0" * (hlen + 1) if children else b"",
        )

    @classmethod
    def _media_record(cls, oid: int, name: str, data: bytes, hlen: int) -> _Record:
        """A ``Video`` holding *data* as *name*, wired to nothing.

        The fields an SDK writes for embedded media, every path the bare file
        name: the deliverable names no folder, and the name is what Unity's
        ``ModelImporter.ExtractTextures`` writes the bytes back under.
        """
        text = name.encode("utf-8")
        s = cls._pack_string

        def record(tag: bytes, *props: bytes, children=()) -> _Record:
            return cls._new_record(tag, props, children, hlen)

        def path(key: bytes) -> _Record:
            return record(b"P", s(key), s(b"KString"), s(b"XRefUrl"), s(b""), s(text))

        return record(
            b"Video",
            cls._pack_long(oid),
            s(text + b"\x00\x01Video"),
            s(b"Clip"),
            children=(
                record(b"Type", s(b"Clip")),
                record(b"Properties70", children=(path(b"Path"), path(b"RelPath"))),
                record(b"UseMipMap", cls._pack_int(0)),
                record(b"Filename", s(text)),
                record(b"RelativeFilename", s(text)),
                record(b"Content", cls._pack_raw(data)),
            ),
        )

    @staticmethod
    def _named(entry: Any) -> Tuple[str, str]:
        """``(file name, path)`` -- an entry :meth:`_add_media` embeds: a path
        goes in under its own file name, a ``(name, path)`` pair under *name*."""
        if isinstance(entry, (tuple, list)) and len(entry) == 2:
            return str(entry[0]), str(entry[1])
        path = str(entry)
        return FileDependencies.file_name(path), path

    @staticmethod
    def _media_id(name: str, taken: set) -> int:
        """An object id for the media *name*: the same for the same name, so
        two exports of one scene number it alike, and one *taken* never is."""
        digest = hashlib.sha256(b"pythontk.FbxMedia:" + name.casefold().encode())
        oid = int.from_bytes(digest.digest()[:8], "little") & 0x3FFF_FFFF_FFFF_FFFF
        while not oid or oid in taken:
            oid += 1
        return oid

    @classmethod
    def _shift_count(cls, record: _Record, delta: int, name: bytes = b"Count") -> None:
        """Move *record*'s *name* counter child by *delta* (never below zero),
        keeping its integer width."""
        for child in record.children:
            if child.name != name:
                continue
            head = cls._scalars(child)
            if head and isinstance(head[0], int):
                count = max(0, head[0] + delta)
                wide = bytes(child.payload[:1]) == b"L"
                child.replaced = cls._pack_long(count) if wide else cls._pack_int(count)

    @classmethod
    def _shift_definitions(
        cls, sections: Mapping[bytes, _Record], deltas: Mapping[bytes, int], hlen: int
    ) -> None:
        """Move the ``Definitions`` counts by *deltas* ``{object type: change}``
        -- each type's, and the total by what moved -- declaring a type the
        file had none of when objects of it were added. A file without the
        section is left alone."""
        definitions = sections.get(b"Definitions")
        if definitions is None:
            return
        total = 0
        for kind, delta in deltas.items():
            if not delta:
                continue
            declared = next(
                (
                    child
                    for child in definitions.children
                    if child.name == b"ObjectType" and cls._scalars(child)[:1] == [kind]
                ),
                None,
            )
            if declared is not None:
                cls._shift_count(declared, delta)
            elif delta > 0:
                definitions.children.append(
                    cls._new_record(
                        b"ObjectType",
                        [cls._pack_string(kind)],
                        [cls._new_record(b"Count", [cls._pack_int(delta)], (), hlen)],
                        hlen,
                    )
                )
            else:
                continue
            total += delta
        if total:
            cls._shift_count(definitions, total)

    @classmethod
    def _taken_ids(cls, roots: Iterable[_Record], objects: _Record) -> set:
        """Every object id the file uses -- its objects' and its connections'
        -- and 0, which none may take."""
        roots = list(roots)
        taken = {0}
        for record in objects.children:
            head = cls._scalars(record)
            if head and isinstance(head[0], int):
                taken.add(head[0])
        return taken | cls._wired_ids(roots)

    @classmethod
    def _remove_objects(
        cls,
        sections: Mapping[bytes, _Record],
        graph: Mapping[str, Any],
        removed: set,
        hlen: int,
        also: Optional[Callable[[_Record], bool]] = None,
    ) -> Dict[bytes, int]:
        """Remove every object whose id is in *removed* -- and each one *also*
        says goes, its id then joining *removed* -- every connection naming
        one, and their ``Definitions`` counts. *graph* is the file's
        :meth:`FbxMedia._model_graph`.

        Returns:
            ``{record name: count}`` of the objects removed.
        """
        objects = sections[b"Objects"]
        connections = sections.get(b"Connections")
        counts: Dict[bytes, int] = {}
        survivors = []
        for record in objects.children:
            oid = graph["id_of"].get(id(record))
            if oid in removed or (also is not None and also(record)):
                removed.add(oid)  # its connections go below
                counts[record.name] = counts.get(record.name, 0) + 1
            else:
                survivors.append(record)
        objects.children = survivors
        if connections is not None:
            connections.children = [
                record
                for record, row in graph["rows"]
                if not (len(row) >= 3 and (row[1] in removed or row[2] in removed))
            ]
        cls._shift_definitions(
            sections, {kind: -count for kind, count in counts.items()}, hlen
        )
        return counts

    #: The Model properties an importer moves a mesh by: Unity's (the FBX
    #: SDK's pivot reset) brings each node's pivots to its origin THROUGH its
    #: mesh, so every instance of one geometry must agree on them. The
    #: offsets (``RotationOffset``, ``ScalingOffset``) are translations the
    #: node keeps -- measured, instances that differ only in those land right.
    GEOMETRY_PIVOTS: Tuple[bytes, ...] = (
        b"RotationPivot",
        b"ScalingPivot",
        b"GeometricTranslation",
        b"GeometricRotation",
        b"GeometricScaling",
    )
    _PIVOT_DEFAULTS = {b"GeometricScaling": (1.0, 1.0, 1.0)}

    @classmethod
    def _pivot_set(cls, model: _Record) -> Tuple[Tuple[float, ...], ...]:
        """*model*'s :attr:`GEOMETRY_PIVOTS`, each its default where it writes none."""
        found: Dict[bytes, Tuple[float, ...]] = {}
        for child in model.children:
            if child.name != b"Properties70":
                continue
            for prop in child.children:
                head = cls._scalars(prop)
                if head and head[0] in cls.GEOMETRY_PIVOTS:
                    found[head[0]] = tuple(float(v) for v in cls._decoded(prop)[4:7])
        return tuple(
            found.get(key, cls._PIVOT_DEFAULTS.get(key, (0.0, 0.0, 0.0)))
            for key in cls.GEOMETRY_PIVOTS
        )

    #: Material slots that hold the host's own lighting, not the asset's:
    #: Maya's StingrayPBS wires Autodesk's environment cubes and BRDF table
    #: into every material. No engine samples them -- each lights its scene
    #: its own way.
    HOST_LIGHTING_SLOTS: Tuple[bytes, ...] = (
        b"Maya|TEX_global_diffuse_cube",
        b"Maya|TEX_global_specular_cube",
        b"Maya|TEX_brdf_lut",
    )

    @classmethod
    def _prop_span(cls, raw: bytes, index: int) -> Tuple[int, int]:
        """``(start, end)`` of the *index*-th property in a record's *raw* list
        (the type widths :class:`FbxFile`'s reader decodes by).

        Raises:
            ValueError: A property type this reader does not know.
        """
        pos = start = 0
        for _ in range(index + 1):
            start = pos
            kind = raw[pos : pos + 1]
            scalar = FbxFile._SCALAR_PROPS.get(kind)
            if scalar:
                pos += 1 + scalar[1]
            elif kind in (b"S", b"R"):
                pos += 5 + struct.unpack_from("<I", raw, pos + 1)[0]
            elif kind in FbxFile._ARRAY_PROPS:
                # length, encoding, then the stored (maybe compressed) bytes
                pos += 13 + struct.unpack_from("<I", raw, pos + 9)[0]
            else:
                raise ValueError(f"unknown FBX property type {kind!r}")
        return start, pos

    @classmethod
    def _replace_prop(cls, record: _Record, index: int, packed: bytes) -> None:
        """Replace *record*'s *index*-th property with *packed*, one of its own type.

        Raises:
            ValueError: The property is of another type, or not there.
        """
        raw = bytes(record.payload)
        start, end = cls._prop_span(raw, index)
        if end > len(raw) or raw[start : start + 1] != packed[:1]:
            raise ValueError(
                f"property {index} of {record.name!r} is not a {packed[:1]!r}"
            )
        record.replaced = raw[:start] + packed + raw[end:]

    @classmethod
    def _add_media(
        cls,
        sections: Dict[bytes, _Record],
        entries: Sequence[Tuple[str, str]],
        hlen: int,
    ) -> Dict[str, Any]:
        """Append a :meth:`_media_record` per ``(name, path)`` in *entries*,
        a sound as FBX's own audio (:meth:`_add_sounds`).

        Each file goes in under *name* -- the spelling its record joins on,
        which a case-insensitive file system may have found under another. A
        name the file already embeds -- compared without case, as the file
        systems Unity extracts onto compare -- is reported ``present`` and
        left; so is a repeat in *entries*. The ``Definitions`` count each
        added object, declaring a type the file had none of.

        Raises:
            ValueError: The file has no ``Objects`` section.
            OSError: A file in *entries* cannot be read.
        """
        from pythontk.audio_utils._audio_utils import AudioUtils

        report: Dict[str, Any] = {"embedded": [], "present": [], "bytes": 0}
        objects = sections.get(b"Objects")
        if objects is None:
            raise ValueError("FBX has no Objects section")
        roots = list(sections.values())
        have = {name.casefold() for name, _record in cls._media_records(roots)}
        taken = cls._taken_ids(roots, objects)
        sounds: Dict[str, bytes] = {}
        videos = 0
        for name, path in entries:
            if not name:
                continue
            if name.casefold() in have:
                report["present"].append(name)
                continue
            with open(path, "rb") as fh:
                data = fh.read()
            have.add(name.casefold())
            report["embedded"].append(name)
            report["bytes"] += len(data)
            if AudioUtils.is_supported_source_extension(name):
                sounds[name] = data
                continue
            oid = cls._media_id(name, taken)
            taken.add(oid)
            objects.children.append(cls._media_record(oid, name, data, hlen))
            videos += 1
        cls._shift_definitions(sections, {b"Video": videos}, hlen)
        if sounds:
            cls._add_sounds(sections, sounds, hlen)
        return report

    @classmethod
    def _add_sounds(cls, sections: Dict[bytes, _Record], sounds: Mapping[str, bytes], hlen: int) -> None:
        """Add *sounds* ``{file name: bytes}`` as FBX states a sound: an
        ``Audio`` clip for each cue of the file's ``audio`` record that plays
        it, on an ``AudioLayer`` of the cue's take, from ``ClipIn`` to
        ``ClipOut`` on the file's timeline (the take's start plus the cue's
        seconds), ``Offset`` into the sound.

        The form the FBX SDK writes for a timeline's sounds (measured on Maya
        2025's export, 2026-12-06): a sound's bytes are in its first clip's
        ``Content`` and each further clip has an empty one under the same
        ``Path``, so a sound is in the file once, and the SDK's reader gives
        every clip the file it extracts. Without the empty ``Content`` it
        loads the first clip alone. Cues heard at once lie on layers of their
        own, since a track holds one sound at a time. A sound no take of the
        file plays (a still write has none) is one clip on no layer.
        """
        roots = list(sections.values())
        objects, connections = sections[b"Objects"], sections.get(b"Connections")
        taken = cls._taken_ids(roots, objects)
        records = {}
        for record in objects.children:
            if record.name == b"AnimationStack":
                records[cls._scalars(record)[0]] = record
        stacks: Dict[str, int] = {}
        for uid, name in cls._stacks(sections).items():
            stacks.setdefault(name, uid)
        folded = {name.casefold(): name for name in stacks}
        by_name = {name.casefold(): name for name in sounds}
        applied = cls._applied_channel(roots, SceneRecords.AUDIO.key)
        payload = applied[1] if applied is not None and SceneRecords.AUDIO.is_current(applied[1]) else {}
        ticks = FbxFile.TICKS_PER_SECOND
        plays: Dict[str, List[Tuple[int, int, int, str]]] = {}
        for cue in payload.get("cues") or () if connections is not None else ():
            sound = by_name.get(str(cue.get("sound") or "").casefold())
            clip = str(cue.get("clip") or "")
            take = clip if clip in stacks else folded.get(clip.casefold())
            if not clip and len(stacks) == 1:
                take = next(iter(stacks))
            if sound is None or take is None:
                continue
            start = cls._named_times(records[stacks[take]]).get(b"LocalStart", 0)
            times = [round(float(cue.get(key) or 0.0) * ticks) for key in ("time", "stop", "offset")]
            plays.setdefault(take, []).append((start + times[0], start + times[1], times[2], sound))

        s, long = cls._pack_string, cls._pack_long
        added = {b"AudioLayer": 0, b"Audio": 0}
        held: set = set()

        def row(name: bytes, kind: bytes, label: bytes, value: bytes) -> _Record:
            return cls._new_record(b"P", [s(name), s(kind), s(label), s(b""), value], (), hlen)

        def add(kind: bytes, key: str, label: str, subclass: bytes, children: Sequence[_Record]) -> int:
            uid = cls._media_id(f"{kind.decode()}:{key}", taken)
            taken.add(uid)
            text = label.encode("utf-8") + b"\x00\x01" + kind
            record = cls._new_record(kind, [long(uid), s(text), s(subclass)], children, hlen)
            record.tail = record.tail or b"\0" * (hlen + 1)
            objects.children.append(record)
            added[kind] += 1
            return uid

        def clip_of(sound: str, key: str, times: Sequence[Tuple[bytes, int]]) -> int:
            path = s(sound.encode("utf-8"))
            rows = [row(name, b"KString", b"XRefUrl", path) for name in cls._VIDEO_ROWS]
            rows += [row(name, b"KTime", b"Time", long(value)) for name, value in times if value]
            first = sound not in held
            held.add(sound)
            content = cls._new_record(b"Content", [cls._pack_raw(sounds[sound])] if first else [], (), hlen)
            block = cls._new_record(b"Properties70", (), rows, hlen)
            return add(b"Audio", key, os.path.splitext(sound)[0], b"Clip", [block, content])

        for take in stacks:
            lanes: List[Tuple[int, int]] = []  # (layer id, when its last clip ends)
            for index, (start, stop, offset, sound) in enumerate(sorted(plays.get(take, ()))):
                lane = next((i for i, (_uid, end) in enumerate(lanes) if end <= start), len(lanes))
                if lane == len(lanes):
                    label = f"{take} sounds" + (f" {lane + 1}" if lane else "")
                    uid = add(b"AudioLayer", f"{take}:{lane}", label, b"", ())
                    connections.children.append(cls._connection(uid, stacks[take], None, hlen))
                    lanes.append((uid, stop))
                lanes[lane] = (lanes[lane][0], stop)
                times = [(b"ClipIn", start), (b"ClipOut", stop), (b"Offset", offset)]
                uid = clip_of(sound, f"{take}:{index}:{sound}", times)
                connections.children.append(cls._connection(uid, lanes[lane][0], None, hlen))
        for sound in sounds:
            if sound not in held:
                clip_of(sound, sound, ())
        cls._shift_definitions(sections, added, hlen)

    @classmethod
    def _models(
        cls, roots: Iterable[_Record]
    ) -> Iterator[Tuple[Optional[str], _Record]]:
        """``(display name, record)`` of every ``Model``, in file order."""
        for root in roots:
            if root.name != b"Objects":
                continue
            for record in root.children:
                if record.name == b"Model":
                    head = cls._scalars(record)
                    name = FbxFile.display_name(head[1]) if len(head) > 1 else None
                    yield name, record

    @classmethod
    def _carrier_props(
        cls, roots: Iterable[_Record], keys: Iterable[str]
    ) -> Iterator[Tuple[Optional[str], str, Any, _Record]]:
        """:meth:`_carrier_channels`, each with the ``P`` record it was read from.

        A carrier is a Model :meth:`SceneStoreBase.is_carrier` names one: a
        property of a record's name on another node is an artist's (Maya's FBX
        exporter writes every custom string attribute), read by no reader --
        the materials reader (``MeshConvert._carried_record``) and unitytk's
        ``CarrierFile`` take carriers alone. One wired under another Model is
        named with its parent's name (``Module|data_export``): a grouped
        module's own, never the scene's (``SceneStoreBase.is_scene_carrier``)."""
        wanted = {key.encode("utf-8"): key for key in keys}
        roots = list(roots)
        parents = cls._model_parents(roots)
        for name, record in cls._models(roots):
            if not SceneStoreBase.is_carrier(name):
                continue
            head = cls._scalars(record)
            parent = parents.get(head[0]) if head else None
            if parent is not None:
                name = f"{parent}|{name}"
            for child in record.children:
                if child.name != b"Properties70":
                    continue
                for prop in child.children:
                    head = cls._scalars(prop)
                    if len(head) < 5 or head[0] not in wanted:
                        continue
                    value = head[4]
                    if not isinstance(value, bytes) or not value.strip():
                        continue
                    try:
                        payload = json.loads(value.decode("utf-8"))
                    except (ValueError, UnicodeDecodeError):
                        continue
                    yield name, wanted[head[0]], payload, prop

    @classmethod
    def _model_parents(cls, roots: Iterable[_Record]) -> Dict[int, str]:
        """Each Model's parent Model's display name, by the child's id: an
        ``OO`` link between two Models (one wired to the scene root, id 0,
        has none)."""
        roots = list(roots)
        names: Dict[int, str] = {}
        for name, record in cls._models(roots):
            head = cls._scalars(record)
            if head and isinstance(head[0], int):
                names[head[0]] = name or ""
        parents: Dict[int, str] = {}
        for root in roots:
            if root.name != b"Connections":
                continue
            for record in root.children:
                row = cls._scalars(record)
                if (
                    len(row) >= 3
                    and row[0] == b"OO"
                    and row[1] in names
                    and row[2] in names
                ):
                    parents[row[1]] = names[row[2]] or str(row[2])  # unnamed: still a parent
        return parents

    @classmethod
    def _carrier_channels(
        cls, roots: Iterable[_Record], keys: Iterable[str]
    ) -> Iterator[Tuple[Optional[str], str, Any]]:
        """``(carrier name, record key, decoded payload)`` for every Model's
        user property among *keys*, in file order -- one per carrier (a
        referenced module ships its own). A blank or malformed value is
        skipped."""
        for name, key, payload, _prop in cls._carrier_props(roots, keys):
            yield name, key, payload

    @classmethod
    def _applied_channel(
        cls, roots: Iterable[_Record], key: str
    ) -> Optional[Tuple[_Record, Any]]:
        """The ``P`` record holding the *key* record a reader applies, and its
        payload (:meth:`_applied_channels`); ``None`` when no carrier holds
        one."""
        return cls._applied_channels(roots, (key,)).get(key)

    @classmethod
    def _applied_channels(
        cls, roots: Iterable[_Record], keys: Iterable[str]
    ) -> Dict[str, Tuple[_Record, Any]]:
        """``{key: (P record, payload)}`` for each of *keys* a reader applies,
        in one walk: the scene's own carrier's (the root-level ``data_export``,
        ``SceneStoreBase.is_scene_carrier``), else the first module's in file
        order -- the copy :meth:`FbxMedia.reader_records` takes. The handoff
        is the scene's own alone: one on a module's carrier describes that
        module, never the file (the FBX handoff's own rule): the precedence
        is ``SceneStoreBase.reader_values``."""
        chosen = SceneStoreBase.reader_values(
            (name, True, key, (prop, payload))
            for name, key, payload, prop in cls._carrier_props(roots, tuple(keys))
        )
        return {key: value for key, (value, _own) in chosen.items()}

    @staticmethod
    def _scalars(record: _Record) -> List[Any]:
        """The record's leading ``L``/``I``/``S`` properties, decoded.

        Stops at the first property of any other type: the callers read object
        ids, display names and connection rows, which are all at the head.
        """
        raw = bytes(record.payload)
        out: List[Any] = []
        pos = 0
        while pos < len(raw):
            kind = raw[pos : pos + 1]
            if kind == b"L":
                out.append(struct.unpack_from("<q", raw, pos + 1)[0])
                pos += 9
            elif kind == b"I":
                out.append(struct.unpack_from("<i", raw, pos + 1)[0])
                pos += 5
            elif kind == b"S":
                length = struct.unpack_from("<I", raw, pos + 1)[0]
                out.append(raw[pos + 5 : pos + 5 + length])
                pos += 5 + length
            else:
                break
        return out

    @classmethod
    def _write_part(cls, target: str, version, roots, footer_id, magic):
        """Serialize into a tracked ``.part`` beside *target*; return its path.

        :meth:`FileUtils.atomic_write` with the promotion left to the caller:
        the replace has to wait until its mmap closes, because Windows refuses
        to replace a mapped file. A raise inside :meth:`_write` (disk full is
        realistic for a multi-hundred-MB payload) removes the partial file; a
        process that dies first leaves it to the store's age-gated sweep.
        """

        def write(part: str) -> None:
            with open(part, "wb") as out:
                cls._write(out, version, roots, footer_id, magic)

        return FileUtils.atomic_write(target, write, promote=False)

    @staticmethod
    def _promote(part: str, target: str) -> None:
        """Swap the finished *part* in for *target*, or remove it.

        The other half of :meth:`_write_part`, run once its mmap is closed. A
        replace still refused once :meth:`FileUtils.replace_file` has waited
        out the lock leaves *target* exactly as it was -- and takes the
        ``.part`` with it: left behind, it was a full-size copy of the file in
        the synced export folder, one per refused pass per run (production,
        2026-10-07: four, ~970 MB).
        """
        try:
            FileUtils.replace_file(part, target)
        except BaseException:
            try:
                os.remove(part)
            except OSError:
                pass
            raise

    @classmethod
    def _rewrite_images(
        cls,
        src: str,
        dst: Optional[str],
        edit: Callable[[str, Any], Any],
        *,
        count_key: str,
        workers: Optional[int],
        png_compress_level: int,
        jpeg_quality: int,
        smaller_only: bool = False,
    ) -> Dict[str, Any]:
        """Re-encode each embedded PNG/JPEG that *edit* returns a new image for.

        *edit* gets the image's basename and its opened Pillow image (header
        read, pixels not yet loaded) and returns the replacement, or ``None``
        to keep the embedded bytes. A replacement keeps its container, so the
        ``Filename`` the SDK extracts it under still describes the bytes; one
        that fails to decode or encode keeps its bytes, with a warning.
        *smaller_only* keeps them too when the re-encode is not smaller.

        Only media a material's texture references is read: the files the
        scene records name (:meth:`FbxMedia.embed_dependencies`) are wired to
        nothing and read by no converter -- a horizon map is data a resize
        destroys, and a lightmap EXR no image Pillow opens.

        Returns:
            ``{"images", <count_key>, "before", "after"}`` -- embedded image
            count, how many were replaced, and the embedded bytes before and
            after. When nothing was replaced the file is not written at all.
        """
        from PIL import Image

        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            videos = cls._video_records(roots, wired_only=True)
            report = {
                "images": len(videos),
                count_key: 0,
                # The record length, not a copy of every payload just to size it.
                "before": sum(len(r.props) - 5 for _n, r in videos),
                "after": 0,
            }

            def rewrite(item: Tuple[str, _Record]) -> Optional[bytes]:
                name, record = item
                data = cls._raw(record)
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        fmt = image.format
                        if fmt not in cls.REWRITABLE_FORMATS:
                            return None
                        replacement = edit(name, image)
                        if replacement is None:
                            return None
                        out = io.BytesIO()
                        if fmt == "PNG":
                            replacement.save(
                                out, format="PNG", compress_level=png_compress_level
                            )
                        else:
                            if replacement.mode == "RGBA":
                                replacement = replacement.convert("RGB")
                            replacement.save(out, format="JPEG", quality=jpeg_quality)
                except Exception as error:  # noqa: BLE001 -- keep the authored bytes
                    logger.warning("FbxMedia: %s left as found: %s", name, error)
                    return None
                encoded = out.getvalue()
                if smaller_only and len(encoded) >= len(data):
                    return None
                return encoded

            from pythontk.img_utils._img_utils import ImgUtils

            count = max(1, min(ImgUtils.encode_workers(workers), len(videos) or 1))
            with ThreadPoolExecutor(
                max_workers=count, thread_name_prefix="ptk-fbx-media"
            ) as pool:
                results = list(pool.map(rewrite, videos))
            for (_name, record), encoded in zip(videos, results):
                if encoded is not None:
                    record.replaced = cls._pack_raw(encoded)
                    report[count_key] += 1
            report["after"] = sum(len(r.payload) - 5 for _n, r in videos)
            if not report[count_key]:
                return report

            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        # After the mmap closes: Windows refuses to replace a mapped file, and
        # `target` is `src` for an in-place run.
        cls._promote(part, target)
        return report

    # ---- takes ------------------------------------------------------------

    @classmethod
    def _head_string(cls, record: _Record) -> Optional[str]:
        """*record*'s first property as text, when it is a string."""
        head = cls._scalars(record)
        if head and isinstance(head[0], bytes):
            return head[0].decode("utf-8", "replace")
        return None

    @staticmethod
    def _decoded(record: _Record) -> List[Any]:
        """Every property of *record*, decoded (arrays as lists).

        Raises:
            ValueError: A property that does not decode -- a cut payload or a
                broken zlib stream -- as ``FbxFile.load`` says it.
        """
        stream = io.BytesIO(bytes(record.payload))
        try:
            return [
                FbxFile._read_property(stream, True) for _ in range(record.prop_count)
            ]
        except (struct.error, zlib.error) as error:
            raise ValueError(
                f"Corrupt FBX record {bytes(record.name)!r}: {error}"
            ) from error

    @classmethod
    def _stacks(cls, sections: Mapping[bytes, _Record]) -> Dict[int, str]:
        """``{uid: take name}`` of every ``AnimationStack``, in file order."""
        stacks: Dict[int, str] = {}
        objects = sections.get(b"Objects")
        for record in objects.children if objects is not None else ():
            if record.name != b"AnimationStack":
                continue
            head = cls._scalars(record)
            if len(head) > 1 and isinstance(head[0], int):
                stacks[head[0]] = FbxFile.display_name(head[1]) or ""
        return stacks

    @classmethod
    def _drop_stacks(
        cls, sections: Mapping[bytes, _Record], stacks: Mapping[int, str]
    ) -> Dict[str, Any]:
        """Remove the ``AnimationStack`` objects *stacks* names, and everything
        only they own -- :meth:`FbxMedia.drop_takes` on a parsed file.

        Returns:
            ``{"takes", "objects", "connections"}`` as ``drop_takes`` reports.
        """
        objects = sections[b"Objects"]
        alive = {
            name for uid, name in cls._stacks(sections).items() if uid not in stacks
        }
        kind_of: Dict[int, bytes] = {}
        id_of_record: Dict[int, int] = {}
        for record in objects.children:
            if record.name not in cls.TAKE_CHAIN and record.name not in cls.SOUND_CHAIN:
                continue
            head = cls._scalars(record)
            if not head or not isinstance(head[0], int):
                continue
            kind_of[head[0]] = record.name
            id_of_record[id(record)] = head[0]

        connections = sections.get(b"Connections")
        rows = [
            (record, cls._scalars(record))
            for record in (connections.children if connections else [])
        ]
        parents: Dict[int, List[int]] = {}
        for _record, row in rows:
            if len(row) >= 3 and row[1] in kind_of:
                parents.setdefault(row[1], []).append(row[2])

        # Owner-first, so every owner's verdict is settled before its
        # members are judged.
        dropped = set(stacks)
        for chain in (cls.TAKE_CHAIN, cls.SOUND_CHAIN):
            for owner, member in zip(chain, chain[1:]):
                for oid, kind in kind_of.items():
                    if kind != member:
                        continue
                    owners = [p for p in parents.get(oid, ()) if kind_of.get(p) == owner]
                    if owners and all(p in dropped for p in owners):
                        dropped.add(oid)
        cls._hand_on_sounds(
            [r for r in objects.children if r.name == b"Audio"],
            {uid for uid in dropped if kind_of[uid] == b"Audio"},
        )

        removed: Dict[bytes, int] = {}
        survivors = []
        for record in objects.children:
            oid = id_of_record.get(id(record))
            if oid in dropped:
                removed[record.name] = removed.get(record.name, 0) + 1
            else:
                survivors.append(record)
        objects.children = survivors

        report: Dict[str, Any] = {"takes": list(stacks.values()), "objects": {}}
        report["connections"] = 0
        if connections is not None:
            connections.children = [
                record
                for record, row in rows
                if not (len(row) >= 3 and (row[1] in dropped or row[2] in dropped))
            ]
            report["connections"] = len(rows) - len(connections.children)

        # A Takes entry is a name: it goes with the last stack of that name.
        gone = set(stacks.values()) - alive
        takes = sections.get(b"Takes")
        if takes is not None:
            takes.children = [
                child
                for child in takes.children
                if not (child.name == b"Take" and cls._head_string(child) in gone)
            ]
            left = [cls._head_string(c) for c in takes.children if c.name == b"Take"]
            for child in takes.children:
                if child.name == b"Current" and cls._head_string(child) in gone:
                    if left:
                        child.replaced = cls._pack_string(left[0].encode("utf-8"))

        definitions = sections.get(b"Definitions")
        if definitions is not None:
            total = 0
            for object_type in definitions.children:
                if object_type.name != b"ObjectType":
                    continue
                head = cls._scalars(object_type)
                count = removed.get(head[0], 0) if head else 0
                if count:
                    cls._shift_count(object_type, -count)
                    total += count
            if total:
                cls._shift_count(definitions, -total)
        report["objects"] = {k.decode(): v for k, v in removed.items()}
        return report

    @classmethod
    def _hand_on_sounds(cls, clips: Sequence[_Record], dropped: set) -> None:
        """Give each sound's bytes to a clip that stays, where the clip holding
        them is *dropped* (object ids): a sound is in the file once."""
        empty: Dict[str, _Record] = {}
        for clip in clips:
            content = cls._audio_content(clip)
            if content is not None and not content.payload and cls._scalars(clip)[0] not in dropped:
                empty.setdefault(cls._audio_path(clip), content)
        for clip in clips:
            content = cls._audio_content(clip)
            if content is None or not content.payload or cls._scalars(clip)[0] not in dropped:
                continue
            heir = empty.pop(cls._audio_path(clip), None)
            if heir is not None:
                heir.replaced, heir.prop_count = bytes(content.payload), 1

    @classmethod
    def _take_rows(
        cls, objects: _Record, connections: Optional[_Record]
    ) -> Tuple[List[Tuple[str, int, str, Any]], List[Tuple[str, Any, Any, Any]]]:
        """``(rows, links)`` for :meth:`FbxFile._build_take_model`: each object
        (an ``AnimationCurve`` with its key arrays decoded) and each
        connection of a parsed file."""
        wanted = {name.encode("ascii") for name in FbxFile.CURVE_ARRAYS}
        rows = []
        for record in objects.children:
            head = cls._scalars(record)
            if not head or not isinstance(head[0], int):
                continue
            arrays = None
            if record.name == b"AnimationCurve":
                arrays = {
                    child.name.decode("ascii"): cls._decoded(child)[0]
                    for child in record.children
                    if child.name in wanted and child.prop_count
                }
            display = FbxFile.display_name(head[1]) if len(head) > 1 else None
            rows.append(
                (record.name.decode("ascii", "replace"), head[0], display or "", arrays)
            )
        links = []
        for record in connections.children if connections is not None else ():
            row = cls._scalars(record)
            if len(row) < 3:
                continue
            kind = (
                row[0].decode("ascii", "replace")
                if isinstance(row[0], bytes)
                else str(row[0])
            )
            prop = (
                row[3].decode("utf-8", "replace")
                if len(row) > 3 and isinstance(row[3], bytes)
                else None
            )
            links.append((kind, row[1], row[2], prop))
        return rows, links

    @classmethod
    def _takes_settings(
        cls, sections: Mapping[bytes, _Record]
    ) -> Tuple[Optional[str], Optional[float]]:
        """``(current take, frames per second)`` a parsed file declares."""
        current = None
        for child in getattr(sections.get(b"Takes"), "children", ()):
            if child.name == b"Current":
                current = cls._head_string(child) or None
        found: Dict[bytes, Any] = {}
        for child in getattr(sections.get(b"GlobalSettings"), "children", ()):
            if child.name != b"Properties70":
                continue
            for prop in child.children:
                values = cls._decoded(prop)
                if len(values) >= 5 and values[0] in (b"TimeMode", b"CustomFrameRate"):
                    found[values[0]] = values[4]
        fps = FbxFile._frame_rate(found.get(b"TimeMode"), found.get(b"CustomFrameRate"))
        return current, fps

    @staticmethod
    def _pack_array(code: str, values: Sequence[Any]) -> bytes:
        """An FBX array property, encoded as :class:`FbxWriter` writes one."""
        from pythontk.file_utils.mesh_convert._fbx_writer import FbxWriter

        buf = bytearray()
        FbxWriter._write_property(buf, FbxWriter.array(code, values))
        return bytes(buf)

    @classmethod
    def _write_curve(
        cls,
        record: _Record,
        times: Sequence[int],
        values: Sequence[float],
        flags: Sequence[int],
        data: Sequence[Tuple[float, ...]],
        counts: Sequence[int],
        hlen: int,
    ) -> None:
        """Replace an ``AnimationCurve``'s keys and attribute runs (*flags*,
        *data* and *counts* per run). Each array keeps the element type the
        file stored it in."""
        arrays = {
            b"KeyTime": ("l", list(times)),
            b"KeyValueFloat": ("f", list(values)),
            b"KeyAttrFlags": ("i", list(flags)),
            b"KeyAttrDataFloat": ("f", [x for d in data for x in d]),
            b"KeyAttrRefCount": ("i", list(counts)),
        }
        for child in record.children:
            if child.name in arrays:
                code, items = arrays.pop(child.name)
                stored = bytes(child.payload[:1]).decode("ascii", "replace")
                if stored and stored in "fdli":
                    code = stored
                child.replaced = cls._pack_array(code, items)
        for tag, (code, items) in arrays.items():  # a curve that lacked one
            record.children.append(
                cls._new_record(tag, [cls._pack_array(code, items)], (), hlen)
            )

    @classmethod
    def _connection(
        cls, child: int, parent: int, prop: Optional[str], hlen: int
    ) -> _Record:
        """A ``C`` record: ``OO`` child under parent, ``OP`` onto *prop*."""
        props = [
            cls._pack_string(b"OO" if prop is None else b"OP"),
            cls._pack_long(child),
            cls._pack_long(parent),
        ]
        if prop is not None:
            props.append(cls._pack_string(prop.encode("utf-8")))
        return cls._new_record(b"C", props, (), hlen)

    @staticmethod
    def _find_properties(record: _Record) -> Optional[_Record]:
        """*record*'s ``Properties70`` child, or ``None``."""
        return next((c for c in record.children if c.name == b"Properties70"), None)

    @classmethod
    def _properties(cls, record: _Record, hlen: int) -> _Record:
        """*record*'s ``Properties70`` child, added when it has none -- ready
        for rows: an empty block a writer left without the NULL sentinel (a
        DCC's FBX writer does, measured 2026-11-10) gains one, which a record
        with children closes on; a strict reader refuses the file without it
        ("scope length not reached"), an empty block with one is valid."""
        block = cls._find_properties(record)
        if block is not None and not block.children and not block.tail:
            block.tail = b"\0" * (hlen + 1)
        if block is None:
            block = _Record(b"Properties70", 0, b"", [], b"\0" * (hlen + 1))
            if not record.children and not record.tail:
                record.tail = b"\0" * (hlen + 1)  # a leaf gains a closing NULL
            record.children.append(block)
        return block

    @classmethod
    def _declare_component(
        cls, node: _Record, donor: Optional[_Record], component: str, hlen: int
    ) -> None:
        """Give curve node *node* the ``P`` row for *component* when it has
        none: the *donor* node's (the curve's former node), else a zero."""
        wanted = component.encode("utf-8")
        block = cls._properties(node, hlen)
        if any(cls._scalars(p)[:1] == [wanted] for p in block.children):
            return
        source_block = cls._find_properties(donor) if donor is not None else None
        for source in source_block.children if source_block is not None else ():
            if cls._scalars(source)[:1] == [wanted]:
                block.children.append(
                    _Record(source.name, source.prop_count, bytes(source.payload))
                )
                return
        s = cls._pack_string
        block.children.append(
            cls._new_record(
                b"P",
                [
                    s(wanted),
                    s(b"Number"),
                    s(b""),
                    s(b"A"),
                    b"D" + struct.pack("<d", 0.0),
                ],
                (),
                hlen,
            )
        )

    @classmethod
    def _set_times(cls, record: _Record, times: Mapping[bytes, int], hlen: int) -> None:
        """Set the ``KTime`` rows *times* names on *record*'s
        ``Properties70``, adding any it lacks."""
        block = cls._properties(record, hlen)
        pending = dict(times)
        s = cls._pack_string
        for prop in block.children:
            head = cls._scalars(prop)
            if len(head) >= 4 and head[0] in pending:
                value = pending.pop(head[0])
                prop.replaced = b"".join(s(h) for h in head[:4]) + cls._pack_long(value)
                prop.prop_count = 5
        for key, value in pending.items():
            block.children.append(
                cls._new_record(
                    b"P",
                    [s(key), s(b"KTime"), s(b"Time"), s(b""), cls._pack_long(value)],
                    (),
                    hlen,
                )
            )

    @classmethod
    def _rename_object(cls, record: _Record, old: str, new: str, kind: bytes) -> None:
        """Name the object *record* -- ``(uid, "<name>\\0\\x01<kind>", subclass)``
        -- *new*, when it is named *old*."""
        head = cls._scalars(record)
        if new == old or len(head) < 3 or record.prop_count != 3:
            return
        if FbxFile.display_name(head[1]) != old:
            return
        label = new.encode("utf-8") + b"\x00\x01" + kind
        record.replaced = (
            cls._pack_long(head[0])
            + cls._pack_string(label)
            + cls._pack_string(head[2])
        )

    @classmethod
    def _rename_take(
        cls,
        sections: Mapping[bytes, _Record],
        stack: _Record,
        old: str,
        new: str,
        span: Sequence[int],
        hlen: int,
    ) -> None:
        """Name the take on *stack* *new* everywhere the file names it -- the
        stack, its ``Takes`` entry (file name and times, set to *span*'s
        extent) and ``Takes/Current``."""
        s = cls._pack_string
        cls._rename_object(stack, old, new, b"AnimStack")
        takes = sections.get(b"Takes")
        if takes is None:
            return
        if not takes.children and not takes.tail:
            takes.tail = b"\0" * (hlen + 1)  # it gains a child below
        times = []
        if span:
            times = [cls._pack_long(min(span)), cls._pack_long(max(span))]
        entry = next(
            (
                c
                for c in takes.children
                if c.name == b"Take" and cls._head_string(c) == old
            ),
            None,
        )
        if entry is None:
            entry = cls._new_record(b"Take", [s(b"")], [], hlen)
            takes.children.append(entry)
        entry.replaced = s(new.encode("utf-8"))
        cls._set_entry_fields(
            entry,
            {
                b"FileName": [s(new.replace(" ", "_").encode("utf-8") + b".tak")],
                **({b"LocalTime": times, b"ReferenceTime": times} if times else {}),
            },
            hlen,
        )
        current = next((c for c in takes.children if c.name == b"Current"), None)
        if current is None:
            current = cls._new_record(b"Current", [s(b"")], (), hlen)
            takes.children.insert(0, current)
        current.replaced = s(new.encode("utf-8"))

    @classmethod
    def _set_entry_fields(
        cls, entry: _Record, fields: Mapping[bytes, List[bytes]], hlen: int
    ) -> None:
        """Set each ``{tag: packed props}`` child of a ``Takes/Take`` *entry*,
        adding any it lacks."""
        pending = dict(fields)
        for child in entry.children:
            if child.name in pending:
                props = pending.pop(child.name)
                child.replaced, child.prop_count = b"".join(props), len(props)
        if pending and not entry.children and not entry.tail:
            entry.tail = b"\0" * (hlen + 1)
        for tag, props in pending.items():
            entry.children.append(cls._new_record(tag, props, (), hlen))

    @classmethod
    def _take_entry(
        cls, sections: Mapping[bytes, _Record], name: str
    ) -> Optional[_Record]:
        """The ``Takes/Take`` entry of the take *name*, or None."""
        takes = sections.get(b"Takes")
        return next(
            (
                c
                for c in (takes.children if takes is not None else ())
                if c.name == b"Take" and cls._head_string(c) == name
            ),
            None,
        )

    @classmethod
    def _plays_records(cls, roots: Sequence[_Record]) -> bool:
        """Whether a record the file carries plays on a take: a cue of
        ``audio``, a curve of ``render_effects``."""
        plays = {SceneRecords.AUDIO.key: "cues", SceneRecords.VISIBILITY.key: "curves"}
        found = cls._applied_channels(roots, tuple(plays))
        return any(isinstance(hit[1], dict) and hit[1].get(plays[key]) for key, hit in found.items())

    @classmethod
    def _hold(
        cls, roots: List[_Record], windows: Mapping[str, Tuple[int, int]], hlen: int, carrier: bool = True
    ) -> bool:
        """Hold a node of the parsed file over each take of *windows* (ticks) --
        :meth:`FbxMedia.hold_takes` on its records -- adding a take it lacks:
        the carrier, or with *carrier* off (a file that ships none) the first
        node none of those takes moves. ``False``, nothing changed, when there
        is no such node."""
        takes = _TakeCurves(cls, roots, hlen)
        if not takes.writable:
            return False
        parents = cls._model_parents(roots)
        nodes = [(name, record, cls._scalars(record)[0]) for name, record in cls._models(roots)]
        if carrier:
            nodes = [n for n in nodes if SceneStoreBase.is_carrier(n[0])]
            nodes.sort(key=lambda n: not SceneStoreBase.is_scene_carrier(n[0], n[2] not in parents))
        else:
            # One under another first: an importer may make a lone root the
            # model itself, which the hold would pin where it was exported.
            nodes = [n for n in nodes if not any(cls._moved(takes, take, n[2]) for take in windows)]
            nodes.sort(key=lambda n: n[2] not in parents)
        if not nodes:
            return False
        _name, holder, holder_id = nodes[0]
        block = cls._find_properties(holder)
        rest = next(
            (
                [float(v) for v in cls._decoded(prop)[4:7]]
                for prop in (block.children if block is not None else ())
                if cls._scalars(prop)[:1] == [b"Lcl Translation"]
            ),
            [0.0, 0.0, 0.0],
        )
        for name, (lo, hi) in windows.items():
            stack = takes.stack(name)
            times = {
                b"LocalStart": lo,
                b"LocalStop": hi,
                b"ReferenceStart": lo,
                b"ReferenceStop": hi,
            }
            if cls._named_times(stack) != times:
                cls._set_times(stack, times, hlen)
            cls._declare_take(takes.sections, name, lo, hi, hlen)
            curve = takes.curve(
                name, holder_id, "Lcl Translation", "d|X", "T", dict(zip(("d|X", "d|Y", "d|Z"), rest))
            )
            # One attribute run for both keys: linear, no tangent of its own.
            cls._write_curve(
                curve, [lo, hi], [rest[0]] * 2, [FbxFile._LINEAR], [(0.0, 0.0, 0.0, 0.0)], [2], hlen
            )
        takes.close()
        return True

    @staticmethod
    def _moved(takes: _TakeCurves, take: str, model: int) -> bool:
        """Whether *take* holds a curve of *model*'s translation."""
        return any(takes.find(take, model, "Lcl Translation", axis) is not None for axis in ("d|X", "d|Y", "d|Z"))

    @classmethod
    def _model_paths(cls, roots: Iterable[_Record]) -> Tuple[List[int], List[str]]:
        """Every Model's id and its path from the root (``"|grp|a:Box"``), in
        file order: what a record's target is joined to
        (``SceneRecords.TRANSPORT.join``)."""
        roots = list(roots)
        names: Dict[int, str] = {}
        for name, record in cls._models(roots):
            head = cls._scalars(record)
            if head and isinstance(head[0], int):
                names[head[0]] = name or ""
        above: Dict[int, int] = {}
        for root in roots:
            if root.name != b"Connections":
                continue
            for row in map(cls._scalars, root.children):
                if len(row) >= 3 and row[0] == b"OO" and row[1] in names and row[2] in names:
                    above[row[1]] = row[2]

        def path(uid: int) -> str:
            steps, seen = [], set()
            while uid in names and uid not in seen:  # cycle-safe
                seen.add(uid)
                steps.append(names[uid])
                uid = above.get(uid, 0)
            return "|" + "|".join(reversed(steps))

        return list(names), [path(uid) for uid in names]

    @classmethod
    def _declare_take(
        cls, sections: Mapping[bytes, _Record], name: str, lo: int, hi: int, hlen: int
    ) -> None:
        """Declare the take *name* over ``lo..hi`` (ticks) in the ``Takes``
        section, its entry added where the file has none."""
        takes = sections.get(b"Takes")
        if takes is None:
            return
        entry = cls._take_entry(sections, name)
        span = [cls._pack_long(lo), cls._pack_long(hi)]
        fields = {b"LocalTime": span, b"ReferenceTime": span}
        if entry is None:
            text = name.encode("utf-8")
            entry = cls._new_record(b"Take", [cls._pack_string(text)], [], hlen)
            if not takes.children and not takes.tail:
                takes.tail = b"\0" * (hlen + 1)  # it gains a child here
            takes.children.append(entry)
            fields = {b"FileName": [cls._pack_string(text.replace(b" ", b"_") + b".tak")], **fields}
        cls._set_entry_fields(entry, fields, hlen)

    @classmethod
    def _named_times(cls, record: _Record) -> Dict[bytes, int]:
        """``{name: KTime}`` of a stack's ``Properties70``."""
        found: Dict[bytes, int] = {}
        for child in record.children:
            if child.name != b"Properties70":
                continue
            for prop in child.children:
                head = cls._scalars(prop)
                if len(head) >= 5 and head[1] == b"KTime" and isinstance(head[4], int):
                    found[head[0]] = head[4]
        return found

    @classmethod
    def _stack_times(cls, record: _Record) -> List[int]:
        """The ``KTime`` values of a stack's ``Properties70``."""
        found = []
        for child in record.children:
            if child.name != b"Properties70":
                continue
            for prop in child.children:
                head = cls._scalars(prop)
                if len(head) >= 5 and head[1] == b"KTime" and isinstance(head[4], int):
                    found.append(head[4])
        return found


class FbxMedia(_FbxMediaInternal):
    """Read and rewrite the media a binary FBX embeds."""

    @classmethod
    def embedded(cls, path: str) -> List[Dict[str, Any]]:
        """Every embedded file: ``{"name", "format", "size", "bytes"}``.

        ``format`` / ``size`` are ``None`` when Pillow cannot decode the
        payload (a sound, a DDS cube map); ``bytes`` is always the embedded
        length.
        """
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = cls._load(buf)
            rows: List[Dict[str, Any]] = []
            try:
                from PIL import Image
            except ImportError:  # the byte counts are still an answer
                Image = None
            for name, record in cls._media_records(roots):
                data = cls._raw(record)
                fmt = size = None
                try:
                    if Image is None:
                        raise ValueError("Pillow unavailable")
                    with Image.open(io.BytesIO(data)) as image:
                        fmt, size = image.format, image.size
                except Exception:  # noqa: BLE001 -- undecodable is a valid answer
                    pass
                rows.append(
                    {"name": name, "format": fmt, "size": size, "bytes": len(data)}
                )
        return rows

    @classmethod
    def downsize(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        max_size: int,
        exempt: Iterable[str] = (),
        png_compress_level: int = 1,
        jpeg_quality: int = 90,
        workers: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Resize every embedded PNG/JPEG whose longest edge exceeds *max_size*.

        The same rule :meth:`MeshConvert.optimize_glb_textures` applies to the
        GLB afterwards -- longest edge to *max_size*, aspect kept, Lanczos, a
        normal map (by its registry filename type here, its slot there)
        resampled as one (``ImgUtils.resize_image(normal_map=True)``), a
        cutout (an Albedo_Transparency here, a MASK or BLEND material's base
        color there) with the color under its holes filled first
        (``alpha_is_transparency=True``) -- so an image this shrinks is one
        that pass would have shrunk anyway;
        pass its ceiling and the deliverable is unchanged. Each image keeps
        its container, so the ``Filename`` the SDK extracts it under still
        describes the bytes. The PNG level defaults low because the result is
        transport: the converter re-embeds it and the texture pass re-encodes
        it, so deflate effort spent here is paid twice and kept nowhere.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place (through a
                sibling ``.part`` and an atomic replace).
            max_size: Longest-edge ceiling in pixels. ``0`` resizes nothing.
            exempt: Image basenames to leave at their authored size.
            png_compress_level: zlib level for re-encoded PNGs (0-9).
            jpeg_quality: Quality for re-encoded JPEGs.
            workers: Decode/encode threads; ``None`` takes the shared encode cap
                (:meth:`ImgUtils.encode_workers`).

        Returns:
            ``{"images", "resized", "before", "after"}`` -- embedded image
            count, how many were rewritten, and the embedded bytes before and
            after. When nothing qualifies the file is not rewritten at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry
        from pythontk.img_utils._img_utils import ImgUtils

        exempt = {os.path.basename(str(name)) for name in exempt}
        registry = MapRegistry()

        def shrink(name: str, image: Any) -> Any:
            if not max_size or name in exempt or max(image.size) <= max_size:
                return None
            image.load()
            if image.mode in ("P", "1"):
                image = image.convert("RGBA" if "transparency" in image.info else "RGB")
            if image.mode not in cls.RESIZABLE_MODES:
                logger.debug(
                    "FbxMedia: %s left at %s (mode %s)", name, image.size, image.mode
                )
                return None
            target = ImgUtils.fit_within(image.size, max_size)
            # Only a filename here, no material slot: the registry classifies
            # it, and resize_image still declines a map whose texels are not
            # unit normals, so a misnamed one only costs the probe. A cutout
            # is a type whose layout puts Opacity in its alpha.
            map_type = registry.resolve_type_from_path(name)
            return ImgUtils.resize_image(
                image,
                *target,
                normal_map=map_type in MapRegistry.TANGENT_NORMAL_TYPES,
                alpha_is_transparency=MapRegistry.alpha_is_transparency(map_type),
            )

        return cls._rewrite_images(
            src,
            dst,
            shrink,
            count_key="resized",
            workers=workers,
            png_compress_level=png_compress_level,
            jpeg_quality=jpeg_quality,
            smaller_only=True,
        )

    @classmethod
    def expand_grayscale(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        png_compress_level: int = 1,
        jpeg_quality: int = 95,
        workers: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Re-encode every embedded grayscale PNG/JPEG with colour channels.

        Each channel of the result carries the image's own gray value, and an
        alpha channel is kept, so a reader of red, green or blue reads what the
        map meant. A 16-bit map is rescaled over its full range: Pillow's own
        conversion clips everything above 255 to white.

        Why it exists: FBX2glTF 0.13.1 packs a material's occlusion-roughness-
        metallic texture from each map's red, green and blue, and reads a
        channel the decoded image lacks as white. Measured on a Stingray PBS
        quad (roughness a 60..220 ramp, metallic 8): stored as RGB the packed
        texture carries both; stored grayscale -- L, LA, 16-bit or a grayscale
        JPEG -- green and blue are 255 on every texel, roughness 1 and metallic
        1, which renders black under a lightmap. The fault is per map (a
        grayscale roughness beside an RGB metallic whitens roughness alone),
        and it is the common case: Maya's ``GameShader`` splits a packed ORM
        into grayscale maps. The converter reads the embedded copies its SDK
        extracts, so rewriting the payload fixes an FBX from any producer.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            png_compress_level: zlib level for re-encoded PNGs (0-9), low for
                the reason :meth:`downsize` gives.
            jpeg_quality: Quality for re-encoded JPEGs -- high, since nothing
                is resized to hide the extra generation.
            workers: Decode/encode threads; ``None`` takes the shared encode cap
                (:meth:`ImgUtils.encode_workers`).

        Returns:
            ``{"images", "expanded", "before", "after"}`` -- embedded image
            count, how many were rewritten, and the embedded bytes before and
            after. When none is grayscale the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """

        def expand(_name: str, image: Any) -> Any:
            if image.mode not in cls.GRAYSCALE_MODES:
                return None
            image.load()
            if image.mode.startswith("I;16"):
                image = image.convert("I").point(lambda v: v / 257 + 0.5).convert("L")
            return image.convert("RGBA" if image.mode == "LA" else "RGB")

        return cls._rewrite_images(
            src,
            dst,
            expand,
            count_key="expanded",
            workers=workers,
            png_compress_level=png_compress_level,
            jpeg_quality=jpeg_quality,
        )

    @classmethod
    def _dependency_names(cls, roots: Iterable[_Record]) -> List[str]:
        """:meth:`dependencies` of an already-parsed file."""
        roots = list(roots)
        read = cls.reader_records(
            cls._carrier_channels(roots, [spec.key for spec in SceneRecords.with_files()]),
            nodes=[name for name, _record in cls._models(roots) if name],
        )
        return SceneRecords.named_files(read)

    @classmethod
    def reader_records(
        cls,
        channels: Iterable[Tuple[Optional[str], str, Any]],
        nodes: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Each scene record as a reader of the file applies it.

        A file carries the scene's own ``data_export`` at its root and, from
        an assembly export, one ``NS:data_export`` per referenced module (or a
        grouped module's ``data_export`` under its group): that module's
        records as it was last exported alone -- its whole bake, whatever the
        export set. A reader takes each record from the scene's own carrier
        (``SceneStoreBase.is_scene_carrier``), and a module's only where the
        scene's carries none, the first in file order (unitytk
        ``CarrierImport.Collect``,
        ``_Sidecar._data_export_carrier``; the precedence is
        ``SceneStoreBase.reader_values``), so a module's copy beside the
        scene's is never applied, and a module's ``handoff`` never: it
        describes that module, not the file. A module's copy read alone keeps only the
        entries whose node the file carries (``RecordSpec.narrowed``, by the
        record's ``nodes``: the name exactly, else its namespace-stripped leaf
        -- the appliers' match), and
        a copy with none of them left names nothing: no reader binds it, so
        neither its maps nor its probe belong to the file. The scene's own
        copy is taken as written: its producer scopes it to the export set.

        What the post-write embed ships and the verifier's
        ``fbx_dependencies`` gate expects: an assembly export that left a
        module's objects out embedded the module's maps, or failed the gate
        on them where they could not be found.

        Parameters:
            channels: ``(carrier name, record key, decoded payload)`` for each
                carrier's channel, in file order; a carrier under a group named
                with the nodes above it (``Module|data_export``,
                ``FbxFile.object_path``).
            nodes: The names of the nodes the file carries; ``None`` takes a
                module's copy whole.

        Returns:
            ``{record key: payload}`` -- a module's copy narrowed to the nodes
            the file carries, and left out when none is.
        """
        read = SceneStoreBase.reader_values(
            (carrier, True, key, payload) for carrier, key, payload in channels
        )
        nodes = None if nodes is None else [name for name in nodes if name]
        records: Dict[str, Any] = {}
        for key, (payload, own) in read.items():
            spec = SceneRecords.by_key(key, Scope.DELIVERABLE)
            if not own and nodes is not None and spec is not None:
                payload = spec.narrowed(payload, nodes)
                if payload is None:
                    continue
            records[key] = payload
        return records

    @classmethod
    def dependencies(cls, path: str) -> List[str]:
        """The file names the FBX's scene records name (``SceneRecords.named_files``).

        Read off the file's ``data_export`` carriers as a reader applies them
        (:meth:`reader_records`: the scene's own record wins, a referenced
        module's names only the nodes the file carries): the lightmaps and
        the reflection probe ``lightmaps`` names, the silhouette,
        atlas and horizon maps ``shadows`` names, and every map ``materials``
        names. In record order,
        each name once (compared without case); a name a manifest wrote with
        a folder (one published before 0.11.0) is its file name.

        Parameters:
            path: The FBX to read.

        Returns:
            The file names, folder-less; empty when no record names one.

        Raises:
            ValueError: *path* is not a binary FBX this writer can read.
        """
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = cls._load(buf)
            return cls._dependency_names(roots)

    @classmethod
    def audio_sounds(cls, path: str) -> List[str]:
        """The sounds the FBX's ``audio`` cues play, by the file names they
        are delivered under.

        A cue names its sound by the file the delivery carries
        (``SceneRecords.AUDIO``), so the host resolves each name to its source
        and hands it to :meth:`embed_dependencies` as ``files=[(name, path)]``
        -- the name the consumer matches the sound by. Read off the ONE
        carrier its readers take: the scene's own, else the first that
        carries the record (:meth:`reader_records`: the GLB applier's
        precedence, unitytk's ``CarrierImport.Collect``) -- the scene's own
        record is re-derived from the whole merged scene, so a module's or a
        stray ``data_export1``'s cues are stale and their sounds are not
        shipped. In cue order, each name once. A record of another version
        names nothing (a reader reads one version; the cure is a re-export),
        and says so.

        Parameters:
            path: The FBX to read.

        Returns:
            The sounds' file names; empty when the file carries no cue.

        Raises:
            ValueError: *path* is not a binary FBX this writer can read.
        """
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = cls._load(buf)
            key = SceneRecords.AUDIO.key
            # The carrier precedence alone: a cue names a sound and its clip,
            # never a node, so there is nothing to narrow it by.
            payload = cls.reader_records(cls._carrier_channels(roots, (key,))).get(key)
        if not isinstance(payload, Mapping):
            return []
        payload, refusal = SceneRecords.accepted(SceneRecords.AUDIO, payload, shape=False)
        if refusal:
            logger.warning("%s: %s", os.path.basename(path), refusal)
            return []
        from pythontk.audio_utils._audio_utils import AudioUtils

        return AudioUtils.cue_sounds(payload.get("cues"))

    @classmethod
    def audio_files(
        cls,
        path: str,
        track_files: Callable[[List[str]], Iterable[Tuple[str, str]]],
        log: Optional[logging.Logger] = None,
    ) -> List[Tuple[str, str]]:
        """``(file name, path)`` of each sound the FBX's cues play
        (:meth:`audio_sounds`), resolved by the host: what
        :meth:`embed_dependencies` takes as ``files``.

        A cue's sound is the file name its host delivers a track under -- the
        track's id with its file's extension -- so each name's stem is asked of
        *track_files*, the host's ``AudioUtils.track_files`` (track ids in,
        ``(track id + extension, path)`` out, a track with no file left out),
        and the file goes in under the record's own spelling, the join key. A
        sound no file answers is warned once and left out.

        Parameters:
            path: The FBX to read.
            track_files: The host's resolver of track ids to their files.
            log: Where the warning goes; this module's logger otherwise.

        Returns:
            ``[(sound, path), ...]`` in cue order.
        """
        from pythontk.audio_utils._audio_utils import AudioUtils

        found, missing = AudioUtils.sound_files(cls.audio_sounds(path), track_files)
        if missing:
            (log or logger).warning(
                "FBX dependencies: no audio file for sound(s) %s; the "
                "deliverable ships without them.",
                ", ".join(missing),
            )
        return found

    @classmethod
    def embed(
        cls, src: str, dst: Optional[str] = None, *, files: Iterable[Any]
    ) -> Dict[str, Any]:
        """Embed each of *files* in the FBX as media no material uses.

        Each file becomes a ``Video`` object holding its bytes under its FILE
        NAME (no folder: the deliverable names none) and wired to nothing, so
        every material imports as authored. That is the form Unity's FBX
        importer hands back: measured on 2022.3 and 6000.3 (2026-10-05),
        ``ModelImporter.ExtractTextures`` writes a bare ``Video``'s bytes out
        byte for byte under its file name -- EXR, HDR, 8- and 16-bit PNG
        alike -- while a Texture bound to a known material slot rebinds that
        slot. No form surfaces as a sub-asset of the model; extraction is the
        only way Unity holds embedded media. A sound goes into FBX's own slot
        for one, ``Audio``, placed where the file's ``audio`` record plays it
        (:meth:`_add_sounds`): an image's slot made it an empty image in a
        stock importer.

        A file name the FBX already embeds (a material's own map, or an
        earlier run) is left, compared without case, so embedding again
        changes nothing.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            files: The files to embed: paths, or ``(name, path)`` pairs to
                embed a file under another name.

        Returns:
            ``{"embedded", "present", "bytes"}`` -- the file names added and
            the ones already in the file, in *files*' order, and the bytes
            added. When nothing is added the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
            OSError: A file in *files* cannot be read.
        """
        entries = [cls._named(path) for path in files]
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            sections = {record.name: record for record in roots}
            hlen = cls._header_fmt(version >= 7500)[1]
            report = cls._add_media(sections, entries, hlen)
            if not report["embedded"]:
                return report
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return report

    @classmethod
    def record(cls, path: str, key: str) -> Optional[Any]:
        """The scene record *key* the FBX carries, as a reader applies it.

        Read off the file's ``data_export`` carriers: the scene's own (at the
        file's root), else a module's, the first in file order -- the copy
        :meth:`reader_records` takes (whole here, not narrowed to the nodes
        the file carries). ``None`` when no carrier holds one.

        Raises:
            ValueError: *path* is not a binary FBX this reader can parse.
        """
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = cls._load(buf)
            found = cls._applied_channel(roots, key)
        return found[1] if found else None

    @classmethod
    def records(
        cls, path: str, keys: Optional[Iterable[str]] = None
    ) -> Dict[str, Any]:
        """Every scene record the FBX carries, as a reader applies it
        (:meth:`record`'s copy of each, in one read of the file).

        Parameters:
            path: The FBX.
            keys: The records to read; every declared deliverable record
                (``SceneRecords.deliverable()``) when ``None``.

        Returns:
            ``{key: payload}`` for each of *keys* a carrier holds.

        Raises:
            ValueError: *path* is not a binary FBX this reader can parse.
        """
        if keys is None:
            keys = [spec.key for spec in SceneRecords.deliverable()]
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = cls._load(buf)
            found = cls._applied_channels(roots, keys)
        return {key: hit[1] for key, hit in found.items()}

    @classmethod
    def set_record(
        cls,
        src: str,
        key: str,
        payload: Any,
        dst: Optional[str] = None,
        *,
        files: Iterable[Any] = (),
    ) -> Dict[str, Any]:
        """Replace the scene record *key* the FBX carries, embedding *files* in the same write.

        The copy a reader applies (:meth:`record`) is rewritten, as JSON, in
        the carrier that holds it; *files* go in as :meth:`embed` puts them.
        One pass, so a record that starts naming a file is never written
        without it.

        Parameters:
            src: The FBX to read.
            key: The record (a ``SceneRecords`` key).
            payload: Its new decoded value.
            dst: Where to write; ``None`` rewrites *src* in place.
            files: Files to embed: paths, or ``(name, path)`` pairs.

        Returns:
            ``{"replaced", "embedded", "present", "bytes"}`` -- whether a
            record was replaced (``False``: the file carries no *key* record
            and is left as it was) and :meth:`embed`'s report.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
            OSError: A file in *files* cannot be read.
        """
        entries = [cls._named(path) for path in files]
        report: Dict[str, Any] = {
            "replaced": False,
            "embedded": [],
            "present": [],
            "bytes": 0,
        }
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            found = cls._applied_channel(roots, key)
            if found is None:
                return report
            cls._replace_prop(
                found[0], 4, cls._pack_string(json.dumps(payload).encode("utf-8"))
            )
            report["replaced"] = True
            sections = {record.name: record for record in roots}
            hlen = cls._header_fmt(version >= 7500)[1]
            report.update(cls._add_media(sections, entries, hlen))
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return report

    @staticmethod
    def _scene_info(roots: Iterable[_Record]) -> Optional[_Record]:
        """The ``Properties70`` of the header's ``SceneInfo`` -- the rows a
        writer states about the document (Maya's, Blender's: its application,
        its URLs) -- ``None`` where the header states none."""
        for root in roots:
            if root.name != b"FBXHeaderExtension":
                continue
            for info in root.children:
                if info.name != b"SceneInfo":
                    continue
                for block in info.children:
                    if block.name == b"Properties70":
                        return block
        return None

    @classmethod
    def _head_document(cls, roots: Iterable[_Record], key: str) -> Optional[Any]:
        """The JSON document the header's ``SceneInfo`` holds under *key*, parsed; ``None`` where it holds none."""
        props = cls._scene_info(roots)
        for row in props.children if props is not None else ():
            head = cls._scalars(row)
            if len(head) < 5 or head[0] != key.encode() or not isinstance(head[4], bytes):
                continue
            try:
                return json.loads(head[4].decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
        return None

    @classmethod
    def _put_head_document(cls, props: _Record, key: str, text: bytes, hlen: int) -> bool:
        """Hold *text* under *key* among the rows of ``SceneInfo`` (*props*), once; whether that changes them."""
        name = key.encode()
        rows = [r for r in props.children if cls._scalars(r)[:1] == [name]]
        held = cls._scalars(rows[0]) if len(rows) == 1 else []
        if len(held) >= 5 and held[4] == text:
            return False
        s = cls._pack_string
        props.children[:] = [r for r in props.children if r not in rows]
        props.children.append(
            cls._new_record(b"P", (s(name), s(b"KString"), s(b""), s(b"U"), s(text)), (), hlen)
        )
        return True

    @classmethod
    def document(cls, path: str, key: str) -> Optional[Any]:
        """The JSON document at the head of the FBX under *key* (:meth:`set_document`), parsed; ``None`` where it holds none.

        Raises:
            ValueError: *path* is not a binary FBX this reader can parse.
        """
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            return cls._head_document(cls._load(buf)[1], key)

    @classmethod
    def set_document(cls, src: str, key: str, data: Any, dst: Optional[str] = None) -> bool:
        """Write *data* as JSON text at the head of the FBX, under *key*: a
        property of the header's ``SceneInfo``, which an importer reads past
        (measured on three, with a 20 MB document), so nothing of it
        lands in a scene. Written only when that changes the file.

        Returns:
            False for a header that states no ``SceneInfo`` (the file is left
            as it was), else True.

        Raises:
            TypeError: *data* is no JSON value; nothing was written.
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        text = json.dumps(data).encode("utf-8")
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            props = cls._scene_info(roots)
            if props is None:
                return False
            changed = cls._put_head_document(props, key, text, cls._header_fmt(version >= 7500)[1])
            target = dst or src
            if not changed and target == src:
                return True
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return True

    @classmethod
    def note(cls, path: str) -> Optional[Dict[str, Any]]:
        """The note the FBX holds (``HandoffRecord``): the header's
        ``SceneInfo`` property of its name, else -- a file written before the
        note moved to the head -- the scene's own carrier's record of that
        name (:meth:`record`). ``None`` where it holds neither.

        Raises:
            ValueError: *path* is not a binary FBX this reader can parse.
        """
        key = SceneRecords.HANDOFF.key
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = cls._load(buf)
            found = cls._head_document(roots, key)
            if isinstance(found, dict):
                return found
            held = cls._applied_channel(roots, key)
        return held[1] if held is not None and isinstance(held[1], dict) else None

    @classmethod
    def report(cls, path: str) -> List[str]:
        """What a reader says of the FBX at *path*: its note (:meth:`note`)
        compared by name with the records it holds (:meth:`records` of
        ``HandoffRecord.sought``), ``HandoffRecord.report`` -- nothing where
        it holds every record its note names.

        Raises:
            ValueError: *path* is not a binary FBX this reader can parse.
        """
        note = cls.note(path)
        return HandoffRecord.report(note, cls.records(path, HandoffRecord.sought(note)))

    @classmethod
    def set_note(
        cls, src: str, note: Mapping[str, Any], dst: Optional[str] = None
    ) -> str:
        """Write *note* (``HandoffRecord.block("fbx", ...)``) at the head of
        the FBX: the header's ``SceneInfo`` property of its name, plain JSON
        text in the file's first bytes, which every importer reads past
        (measured: stock Maya, Blender and Unity build the same scene with
        and without it). The one note the file holds: each carrier's copy
        goes. A header stating no ``SceneInfo`` (a writer of ours always finds
        one) keeps it where a file written before holds it, the scene's own
        carrier's copy replaced. Written only when that changes the file.

        Returns:
            Where the note is: ``"header"``, ``"node"``, or ``""`` for a file
            with neither a ``SceneInfo`` nor a note to replace (left as it
            was).

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        key = SceneRecords.HANDOFF.key.encode()
        text = json.dumps(dict(note)).encode("utf-8")
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            props = cls._scene_info(roots)
            if props is None:
                found = cls._applied_channel(roots, SceneRecords.HANDOFF.key)
                if found is None:
                    return ""
                where = "node"
                changed = found[1] != json.loads(text)
                if changed:
                    cls._replace_prop(found[0], 4, cls._pack_string(text))
            else:
                where = "header"
                hlen = cls._header_fmt(version >= 7500)[1]
                changed = cls._put_head_document(props, SceneRecords.HANDOFF.key, text, hlen)
                for name, model in cls._models(roots):
                    if not SceneStoreBase.is_carrier(name):
                        continue
                    for block in model.children:
                        if block.name != b"Properties70":
                            continue
                        kept = [r for r in block.children if cls._scalars(r)[:1] != [key]]
                        if len(kept) != len(block.children):
                            block.children[:] = kept
                            changed = True
            if not changed:
                return where
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return where

    @classmethod
    def drop_records(cls, src: str, dst: Optional[str] = None) -> List[str]:
        """Take the scene's records out of the FBX: every ``data_export``
        carrier with what it alone owns, and the embedded files no texture
        samples, which only a record names. The note, where the file holds
        one, then names no record and says they were left out
        (``HandoffRecord.plain``). A carrier with content under it stays, its
        properties gone; the takes one held (:meth:`hold_takes`) another node
        holds, so each is still a clip.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            The keys of the records dropped, sorted. A file with no carrier is
            not written at all, nor is an ASCII one, which this writer cannot
            re-emit (a write that ships the node is binary).

        Raises:
            ValueError: *src* is a binary FBX this writer cannot re-emit.
        """
        with open(src, "rb") as fh:
            if fh.read(len(FBX_MAGIC)) != FBX_MAGIC:
                return []
        note = cls.note(src)
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None:
                return []
            graph = cls._model_graph(objects, sections.get(b"Connections"))
            carriers = {oid for oid, name in graph["names"].items() if SceneStoreBase.is_carrier(name)}
            if not carriers:
                return []
            keys = {spec.key.encode() for spec in SceneRecords.deliverable()}
            held = {key for oid in carriers for key in cls._user_properties(graph["records"][oid])} & keys
            # Deepest first: a carrier under a carrier is content of neither.
            gone: set = set()
            while True:
                bare = {
                    oid for oid in carriers - gone if not set(graph["children"].get(oid, ())) - gone
                }
                if not bare:
                    break
                gone |= bare
            for oid in carriers - gone:
                for block in graph["records"][oid].children:
                    if block.name == b"Properties70":
                        block.children[:] = [r for r in block.children if not keys & set(cls._scalars(r)[:1])]
            hlen = cls._header_fmt(version >= 7500)[1]
            takes = _TakeCurves(cls, roots, hlen)
            held_takes = {}
            for take, stack in takes.stacks.items():
                times = cls._named_times(takes.records[stack])
                if any(cls._moved(takes, take, oid) for oid in gone) and times.get(b"LocalStop", 0) > times.get(b"LocalStart", 0):
                    held_takes[take] = (times.get(b"LocalStart", 0), times[b"LocalStop"])
            removed = cls._owned_closure(graph, gone)
            # The SDK embeds a file once, in the first Video naming it, so one
            # nothing samples may hold the bytes of one a texture does.
            videos = {
                graph["id_of"][id(r)]: r for r in objects.children if r.name == b"Video" and id(r) in graph["id_of"]
            }
            loose = {oid for oid in videos if not graph["owners"].get(oid, set()) - {0}}
            sampled = {cls._video_file(r).casefold() for oid, r in videos.items() if oid not in loose}
            removed |= {oid for oid in loose if cls._video_file(videos[oid]).casefold() not in sampled}
            cls._remove_objects(
                sections,
                graph,
                removed,
                hlen,
                also=lambda record: record.name == b"Pose" and cls._drop_pose_nodes(record, removed),
            )
            if held_takes:
                cls._hold(roots, held_takes, hlen, carrier=False)
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        dropped = sorted(key.decode() for key in held - {HandoffRecord.KEY.encode()})
        if note is not None:
            cls.set_note(target, HandoffRecord.plain("fbx", note, dropped))
        return dropped

    @classmethod
    def split_pivot_instances(
        cls, src: str, dst: Optional[str] = None, *, tolerance: float = 1e-3
    ) -> Dict[str, Any]:
        """Give each pivot set among a geometry's instances a geometry of its own.

        An instanced mesh is one ``Geometry`` under several Models, and an
        engine's importer brings each node's pivots to its origin through the
        mesh: Unity's moves the shared mesh by ONE instance's pivots, so an
        instance whose pivots differ lands off by the difference. Measured on
        a production office (2026-10-19): ``WALL_D``, its rotate pivot
        131.44 cm below its row's, imported exactly 1.3144 m low, onto the
        wall under it -- where the GLB, whose converter places each node
        itself, put it right. Each further set of :attr:`GEOMETRY_PIVOTS`
        (equal within *tolerance*, in the file's units) gets a copy of the
        geometry wired to its Models; instances that agree stay one mesh. A
        geometry a deformer drives (a skin, blend shapes) is left shared: its
        copy would deform nothing.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            tolerance: How far two pivots may differ and still be one.

        Returns:
            ``{"models", "geometries", "deformed"}`` -- the Models moved onto
            a copy, how many copies were made, and the geometries left shared
            because a deformer drives them (both lists sorted). When nothing
            splits the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        report: Dict[str, Any] = {"models": [], "geometries": 0, "deformed": []}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            connections = sections.get(b"Connections")
            if objects is None or connections is None:
                return report
            graph = cls._model_graph(objects, connections)
            kinds, models = graph["kinds"], graph["records"]
            geometries = {
                graph["id_of"][id(record)]: record
                for record in objects.children
                if record.name == b"Geometry" and id(record) in graph["id_of"]
            }
            users: Dict[int, List[int]] = {}
            driven = set()
            for child, parent in graph["links"]:
                if child in geometries and parent in models:
                    users.setdefault(child, []).append(parent)
                elif parent in geometries and kinds.get(child) == b"Deformer":
                    driven.add(parent)
            taken = cls._taken_ids(roots, objects)
            moves: Dict[Tuple[int, int], int] = {}  # (geometry, model) -> its copy
            after: Dict[int, List[_Record]] = {}  # source record -> its copies
            for gid, owners in users.items():
                sets: List[Tuple[Tuple[Tuple[float, ...], ...], List[int]]] = []
                for mid in owners:
                    pivots = cls._pivot_set(models[mid])
                    for known, members in sets:
                        if all(
                            abs(a - b) <= tolerance
                            for mine, theirs in zip(pivots, known)
                            for a, b in zip(mine, theirs)
                        ):
                            members.append(mid)
                            break
                    else:
                        sets.append((pivots, [mid]))
                if len(sets) < 2:
                    continue
                source = geometries[gid]
                if gid in driven:
                    head = cls._scalars(source)
                    label = head[1] if len(head) > 1 and isinstance(head[1], bytes) else b""
                    report["deformed"].append(FbxFile.display_name(label) or str(gid))
                    continue
                raw = bytes(source.payload)
                start, end = cls._prop_span(raw, 0)
                for _pivots, members in sets[1:]:
                    oid = cls._media_id(f"pivot-split:{gid}:{members[0]}", taken)
                    taken.add(oid)
                    after.setdefault(id(source), []).append(
                        _Record(
                            source.name,
                            source.prop_count,
                            raw[:start] + cls._pack_long(oid) + raw[end:],
                            source.children,
                            source.tail,
                        )
                    )
                    for mid in members:
                        moves[(gid, mid)] = oid
                        report["models"].append(graph["names"][mid])
            report["deformed"].sort()
            if not moves:
                return report
            objects.children = [
                kept
                for record in objects.children
                for kept in (record, *after.get(id(record), ()))
            ]
            for record, row in graph["rows"]:
                if len(row) >= 3 and row[0] == b"OO" and (row[1], row[2]) in moves:
                    cls._replace_prop(record, 1, cls._pack_long(moves[(row[1], row[2])]))
            report["geometries"] = sum(len(copies) for copies in after.values())
            report["models"].sort()
            cls._shift_definitions(
                sections,
                {b"Geometry": report["geometries"]},
                cls._header_fmt(version >= 7500)[1],
            )
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return report

    #: The legacy ``Properties70`` rows :meth:`state_materials` writes, each
    #: with the type, label and flags Maya's FBX writer declares it under.
    LEGACY_MATERIAL_ROWS: Dict[str, Tuple[str, str, str]] = {
        "DiffuseColor": ("Color", "", "A"),
        "DiffuseFactor": ("Number", "", "A"),
        "EmissiveColor": ("Color", "", "A"),
        "EmissiveFactor": ("Number", "", "A"),
        "TransparentColor": ("Color", "", "A"),
        "TransparencyFactor": ("Number", "", "A"),
        "Opacity": ("double", "Number", ""),
        # The writer's computed products: set where it wrote them, never added.
        "Diffuse": ("Vector3D", "Vector", ""),
        "Emissive": ("Vector3D", "Vector", ""),
    }
    _COMPUTED_MATERIAL_ROWS = frozenset({"Diffuse", "Emissive"})

    @staticmethod
    def legacy_material_values(
        entry: Mapping[str, Any], record: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Tuple[float, ...]]:
        """A ``materials`` record material (one of *record*'s, a glTF
        material) in FBX's legacy terms -- what a stock reader of the file's
        own material reads: the base colour as ``DiffuseColor`` x
        ``DiffuseFactor`` (white times the factor's mean over a colour map,
        which the reader multiplies in), the emission likewise (the factor
        times its ``KHR_materials_emissive_strength``), and the alpha as Maya
        writes a transparent Lambert (``TransparentColor`` one minus it,
        ``TransparencyFactor`` 1, ``Opacity`` it). Read back through
        ``MaterialFamilies``' ``legacy`` family: the same colour, emission and
        alpha."""
        pbr = entry.get("pbrMetallicRoughness") or {}
        base = MaterialFamilies.as_floats(pbr.get("baseColorFactor"), 4, 1.0)
        glow = MaterialFamilies.emission(entry)
        files = MaterialFamilies.material_files(record, entry)
        def colour(rgb, mapped):
            if mapped:
                return (1.0, 1.0, 1.0), sum(rgb) / 3.0
            return tuple(rgb), 1.0

        diffuse, diffuse_factor = colour(base[:3], files.get("baseColorTexture"))
        emissive, emissive_factor = colour(glow, files.get("emissiveTexture"))
        alpha = min(1.0, max(0.0, base[3]))
        return {
            "DiffuseColor": diffuse,
            "DiffuseFactor": (diffuse_factor,),
            "Diffuse": tuple(c * diffuse_factor for c in diffuse),
            "EmissiveColor": emissive,
            "EmissiveFactor": (emissive_factor,),
            "Emissive": tuple(c * emissive_factor for c in emissive),
            "TransparentColor": (1.0 - alpha,) * 3,
            "TransparencyFactor": (1.0,),
            "Opacity": (alpha,),
        }

    @classmethod
    def state_materials(cls, src: str, dst: Optional[str] = None) -> Dict[str, Any]:
        """Write each ``materials`` record material onto its FBX material's legacy
        properties (:meth:`legacy_material_values`), so a reader that knows
        only the file's own materials -- an engine's stock FBX import -- sees
        the colour, emission and opacity the record states.

        Maya's FBX writer has no mapping for some surfaces: an openPBRSurface
        reaches the file as a gray Lambert placeholder, which a stock reader
        shows gray whatever the material was (measured 2026-10-05, Maya 2025
        -> Unity). The record (the file's own carrier's, else a referenced
        module's, as every reader takes it) names each material as the file
        does, namespace included; a material named only by its leaf joins by
        that. A post-write pass: the scene is not touched.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{"materials": [name, ...]}`` -- the materials stated. When the
            file carries no record, or names none of its materials, it is not
            written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        key = SceneRecords.MATERIALS.key
        stated: List[str] = []
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            record = cls.reader_records(cls._carrier_channels(roots, (key,))).get(key)
            record, refusal = SceneRecords.accepted(SceneRecords.MATERIALS, record)
            if refusal:
                # Another version (the flat version 1): a reader refuses it.
                logger.warning("FBX materials not stated: %s", refusal)
                return {"materials": stated}
            entries: Dict[str, Mapping[str, Any]] = {}
            for entry in (record or {}).get("materials") or ():
                if isinstance(entry, Mapping) and isinstance(entry.get("name"), str):
                    entries.setdefault(entry["name"], entry)
            if not entries:
                return {"materials": stated}
            leaves: Dict[str, Mapping[str, Any]] = {}
            for name, entry in entries.items():
                leaves.setdefault(name.rsplit(":", 1)[-1], entry)
            hlen = cls._header_fmt(version >= 7500)[1]
            for root in roots:
                if root.name != b"Objects":
                    continue
                for material in root.children:
                    if material.name != b"Material":
                        continue
                    head = cls._scalars(material)
                    name = FbxFile.display_name(head[1]) if len(head) > 1 else None
                    if not name:
                        continue
                    entry = entries.get(name) or leaves.get(name.rsplit(":", 1)[-1])
                    if entry is None:
                        continue
                    cls._set_material_rows(
                        material, cls.legacy_material_values(entry, record), hlen
                    )
                    stated.append(name)
            if not stated:
                return {"materials": stated}
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return {"materials": stated}

    @classmethod
    def state_presence(cls, src: str, dst: Optional[str] = None) -> Dict[str, Any]:
        """Write each object's presence, as the ``render_effects`` record states
        it, onto its own ``Visibility``, take by take.

        A reader that knows only FBX -- an engine's stock import, another
        DCC's -- plays that one property, and nothing but it says when an
        object is there: an opacity is a custom attribute, which it does not
        play. So it says what the record does (``EffectKeys.presence``, the
        rule a GLB's and a USD's presence is written by): shown from the
        instant a fade starts rising until it reaches 0. A host's own curve
        could not be trusted to: keyed at the opacity's own keys, a scene's
        mirror of a fade in is off until the fade ENDS, and the object stayed
        hidden through it in every importer (measured in Unity 6000.3,
        2026-12-06); Blender's writer writes none at all.

        A switch is written stepped, on whole frames, with a key at each end
        of the take; in every take once one hides the object, so none plays
        another's. An object no take hides gains nothing. A post-write pass:
        the scene is not touched.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{"models": [name, ...]}`` -- the objects whose ``Visibility``
            changed. With none the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        from pythontk.file_utils.mesh_convert._visibility import _Visibility

        spec = SceneRecords.VISIBILITY
        stated: Dict[str, None] = {}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            record = cls.reader_records(cls._carrier_channels(roots, (spec.key,))).get(spec.key)
            record, refusal = SceneRecords.accepted(spec, record)
            if refusal:
                logger.warning("FBX visibility not stated: %s", refusal)
                return {"models": []}
            curves = _Visibility.record_curves(record)
            if not any(channel in ("visibility", "opacity") for clip in curves.values() for _t, channel in clip):
                return {"models": []}
            hlen = cls._header_fmt(version >= 7500)[1]
            takes = _TakeCurves(cls, roots, hlen)
            windows: Dict[str, Tuple[int, int]] = {}
            for name, uid in takes.stacks.items():
                times = cls._named_times(takes.records[uid])
                lo, hi = times.get(b"LocalStart", 0), times.get(b"LocalStop", 0)
                if hi > lo:
                    windows[name] = (lo, hi)
            _current, fps = cls._takes_settings(takes.sections)
            ids, paths = cls._model_paths(roots)
            prop, component = "Visibility", "d|Visibility"
            runs: Dict[str, Dict[str, List[Tuple[float, int]]]] = {}
            for clip, channels in _Visibility.in_takes(curves, windows).items():
                for target in dict.fromkeys(t for t, c in channels if c in ("visibility", "opacity")):
                    stated_by = (channels.get((target, "visibility")), channels.get((target, "opacity")))
                    runs.setdefault(target, {})[clip] = EffectKeys.presence(*stated_by)
            for target, clips in runs.items():
                clips = {clip: r for clip, r in clips.items() if clip in windows}
                nodes, status = SceneRecords.TRANSPORT.join(target, paths)
                if not nodes:
                    if clips:
                        logger.warning("FBX visibility: %s's presence plays on no one object (%s).", target, status)
                    continue
                hidden = any(not on for r in clips.values() for _t, on in r)
                for index in nodes:
                    for clip, found in clips.items():
                        lo, hi = windows[clip]
                        curve = takes.find(clip, ids[index], prop, component)
                        if curve is None and not hidden:
                            continue
                        keys = cls._switch_keys(found, lo, hi, fps)
                        if curve is not None and cls._says_switch(curve, keys):
                            continue
                        if curve is None:
                            curve = takes.curve(clip, ids[index], prop, component, prop, {component: 1.0})
                        cls._write_curve(
                            curve,
                            [t for t, _v in keys],
                            [v for _t, v in keys],
                            [FbxFile._CONSTANT],
                            [(0.0, 0.0, 0.0, 0.0)],
                            [len(keys)],
                            hlen,
                        )
                        stated[paths[index].rsplit("|", 1)[-1]] = None
            if not stated:
                return {"models": []}
            takes.close()
            target_path = dst or src
            part = cls._write_part(target_path, version, roots, footer_id, magic)
        cls._promote(part, target_path)
        return {"models": list(stated)}

    @staticmethod
    def _switch_keys(
        runs: Sequence[Tuple[float, int]], lo: int, hi: int, fps: float
    ) -> List[Tuple[int, float]]:
        """*runs* (seconds from a take's start) as stepped ``(ticks, 0|1)`` keys
        over ``lo..hi``, a key at each end. A record's seconds are rounded: a
        time within a thousandth of a frame is that frame, to the tick."""
        rate = FbxFile.TICKS_PER_SECOND
        keys: Dict[int, float] = {}
        for seconds, on in runs:
            frames = seconds * fps
            whole = round(frames)
            at = round(whole * rate / fps) if abs(frames - whole) < 1e-3 else round(seconds * rate)
            keys[min(max(lo + at, lo), hi)] = float(on)
        keys.setdefault(hi, keys[max(keys)])
        return sorted(keys.items())

    @classmethod
    def _says_switch(cls, curve: _Record, keys: Sequence[Tuple[int, float]]) -> bool:
        """Whether *curve* already is the stepped *keys*."""
        wanted = (b"KeyTime", b"KeyValueFloat", b"KeyAttrFlags")
        arrays = {c.name: cls._decoded(c)[0] for c in curve.children if c.name in wanted}
        times, values, flags = (list(arrays.get(name) or ()) for name in wanted)
        held = FbxFile._INTERPOLATION | FbxFile._CONSTANT_NEXT
        return list(zip(times, values)) == list(keys) and {f & held for f in flags} == {FbxFile._CONSTANT}

    @classmethod
    def _set_material_rows(
        cls, material: _Record, values: Mapping[str, Tuple[float, ...]], hlen: int
    ) -> None:
        """Set *values* on *material*'s ``Properties70`` rows, as their
        declared type (:attr:`LEGACY_MATERIAL_ROWS`), adding the rows it lacks
        but the writer's computed products."""
        block = cls._properties(material, hlen)
        s = cls._pack_string
        pending = {name.encode("utf-8"): tuple(v) for name, v in values.items()}

        def doubles(numbers):
            return [b"D" + struct.pack("<d", float(n)) for n in numbers]

        for prop in block.children:
            head = cls._scalars(prop)
            if len(head) < 4 or head[0] not in pending:
                continue
            numbers = pending.pop(head[0])
            prop.replaced = b"".join(s(h) for h in head[:4]) + b"".join(doubles(numbers))
            prop.prop_count = 4 + len(numbers)
        for name, numbers in pending.items():
            label = name.decode("utf-8")
            if label in cls._COMPUTED_MATERIAL_ROWS:
                continue
            kind, sub, flags = cls.LEGACY_MATERIAL_ROWS[label]
            block.children.append(
                cls._new_record(
                    b"P",
                    [s(name), s(kind.encode()), s(sub.encode()), s(flags.encode())]
                    + doubles(numbers),
                    (),
                    hlen,
                )
            )

    @classmethod
    def drop_redundant_properties(
        cls, src: str, markers: Iterable[str] = (), dst: Optional[str] = None
    ) -> Dict[str, int]:
        """Remove the user properties a delivered FBX carries that state
        nothing its records do not.

        Two kinds, both the export's own: each of *markers* on every model --
        a per-object property a record restates whole (the lightmap bake's
        ``lightmapInfo`` repeats its ``lightmaps`` entry) -- and every
        empty string on a ``data_export`` carrier, a record cleared in the
        scene whose attribute the FBX writer still ships as a channel holding
        nothing. Anything else a model carries -- another program's
        properties, an artist's own attribute -- stays.

        Parameters:
            src: The FBX to read.
            markers: The user-property names to drop from every model.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{"markers", "empty"}`` -- how many of each went. When none
            qualifies the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        names = {name.encode("utf-8") for name in markers}
        report = {"markers": 0, "empty": 0}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            for name, model in cls._models(roots):
                carrier = SceneStoreBase.is_carrier(name)
                for child in model.children:
                    if child.name != b"Properties70":
                        continue
                    kept = []
                    for prop in child.children:
                        head = cls._scalars(prop)
                        user = len(head) >= 4 and b"U" in bytes(head[3] or b"")
                        if user and head[0] in names:
                            report["markers"] += 1
                            continue
                        if (
                            user
                            and carrier
                            and len(head) >= 5
                            and head[1] == b"KString"
                            and not head[4]
                        ):
                            report["empty"] += 1
                            continue
                        kept.append(prop)
                    child.children = kept
            if not (report["markers"] or report["empty"]):
                return report
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return report

    @staticmethod
    def lod_heights(fbx: Any) -> Dict[str, List[float]]:
        """``{group node name: heights}`` for every LodGroup attribute *fbx*
        states in percent (a distance threshold cannot become a screen height,
        so such a group is left out); each list ends with a cull of 0.

        The reader of :meth:`set_lod_thresholds`' rows (and a DCC's own).

        Parameters:
            fbx: A path, or an :class:`FbxFile` already parsed (the conversion
                hands its one parse of the input: a production FBX takes
                seconds to parse).
        """
        from pythontk.file_utils.lod_chain import LodChain

        if not isinstance(fbx, FbxFile):
            fbx = FbxFile.load(fbx)
        attributes: Dict[int, List[float]] = {}
        names: Dict[int, str] = {}
        for record in fbx.iter_objects():
            props = record.get("props") or []
            if not props or not isinstance(props[0], int):
                continue
            if record["name"] == "Model":
                names[props[0]] = fbx.object_name(record) or ""
                continue
            kind = props[2] if len(props) > 2 else b""
            if record["name"] != "NodeAttribute" or kind not in (b"LodGroup", "LodGroup"):
                continue
            percent, thresholds = False, {}
            for child in record.get("children") or []:
                if child["name"] != "Properties70":
                    continue
                for entry in child.get("children") or []:
                    values = entry.get("props") or []
                    key = values[0].decode("latin-1") if isinstance(values[0], bytes) else str(values[0])
                    if key == "ThresholdsUsedAsPercentage" and len(values) > 4:
                        percent = bool(values[4])
                    elif key.startswith("Thresholds|Level") and len(values) > 4:
                        try:
                            thresholds[int(key.rsplit("Level", 1)[-1])] = float(values[4])
                        except ValueError:
                            continue
            if percent and thresholds:
                attributes[props[0]] = LodChain.from_fbx_thresholds(
                    [thresholds[i] for i in sorted(thresholds)]
                )
        heights: Dict[str, List[float]] = {}
        for _kind, child, parent, *_rest in fbx.connections():
            if child in attributes and parent in names:
                heights[names[parent]] = attributes[child]
        return heights

    @staticmethod
    def lod_group_rows(heights: Sequence[float]) -> List[Tuple[Any, ...]]:
        """The ``Properties70`` rows of a LodGroup attribute stating *heights*
        (one per level, the cull last), as a DCC's own LodGroup writer spells
        them (measured 2026-11-10): ``ThresholdsUsedAsPercentage``,
        ``WorldSpace``, one ``Thresholds|Level<i>`` in percent per switch and a
        ``DisplayLevels|Level<i>`` row each -- ``(name, type, label, flags,
        value[, unit])``, the one table every writer here emits."""
        from pythontk.file_utils.lod_chain import LodChain

        thresholds = LodChain.to_fbx_thresholds(heights)
        rows: List[Tuple[Any, ...]] = [
            ("ThresholdsUsedAsPercentage", "bool", "", "", 1),
            ("WorldSpace", "bool", "", "", 1),
        ]
        rows += [(f"Thresholds|Level{i}", "Distance", "", "", float(t), "cm") for i, t in enumerate(thresholds)]
        rows += [(f"DisplayLevels|Level{i}", "enum", "", "", 0) for i in range(len(thresholds))]
        return rows

    @classmethod
    def set_lod_thresholds(
        cls,
        src: str,
        heights: Mapping[str, Sequence[float]],
        dst: Optional[str] = None,
    ) -> List[str]:
        """State each LOD group's switch heights on the LodGroup attribute a
        writer left without them.

        A DCC's own LodGroup writer states ``ThresholdsUsedAsPercentage``, one
        ``Thresholds|Level<i>`` per switch in percent and a ``DisplayLevels``
        row each (measured); a writer that states the node type alone (an
        Empty typed ``LodGroup``) leaves the block empty, so every reader of
        the attribute switches at its own defaults. This writes the rows the
        same way; an attribute already stating thresholds keeps its own.

        Parameters:
            src: The FBX to read.
            heights: ``{group node name: heights}`` -- one per level, the cull
                last (``LodChain``); a group of fewer than two is left alone.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            The groups stated, in file order. When none needs it the file is
            not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit, or a
                group's heights do not fall level by level within 0..1.
        """
        from pythontk.file_utils.lod_chain import LodChain

        for wanted in heights.values():
            if len(wanted) >= 2:
                LodChain.check_heights(wanted)
        stated: List[str] = []
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            hlen = cls._header_fmt(version >= 7500)[1]
            names: Dict[int, str] = {}
            attributes: Dict[int, _Record] = {}
            for root in roots:
                if root.name != b"Objects":
                    continue
                for record in root.children:
                    head = cls._scalars(record)
                    if record.name == b"Model" and len(head) > 1:
                        names[head[0]] = FbxFile.display_name(head[1]) or ""
                    elif record.name == b"NodeAttribute" and len(head) > 2 and head[2] == b"LodGroup":
                        attributes[head[0]] = record
            s, d = cls._pack_string, (lambda value: b"D" + struct.pack("<d", float(value)))
            for root in roots:
                if root.name != b"Connections":
                    continue
                for connection in root.children:
                    row = cls._scalars(connection)
                    if len(row) < 3 or row[0] != b"OO" or row[1] not in attributes or row[2] not in names:
                        continue
                    name = names[row[2]]
                    wanted = heights.get(name)
                    if not wanted or len(wanted) < 2:
                        continue
                    block = cls._properties(attributes[row[1]], hlen)
                    if any(
                        bytes((cls._scalars(p) or [b""])[0] or b"").startswith(b"Thresholds|")
                        for p in block.children
                    ):
                        continue
                    rows = [
                        [s(v.encode()) if isinstance(v, str) else d(v) if isinstance(v, float) else cls._pack_int(v) for v in row]
                        for row in cls.lod_group_rows(wanted)
                    ]
                    block.children.extend(cls._new_record(b"P", props, (), hlen) for props in rows)
                    stated.append(name)
            if not stated:
                return stated
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return stated

    #: The per-corner vector layers a mesh carries, by the array holding them.
    _VECTOR_LAYERS = {
        b"LayerElementNormal": b"Normals",
        b"LayerElementBinormal": b"Binormals",
        b"LayerElementTangent": b"Tangents",
    }

    @classmethod
    def repair_null_normals(cls, src: str, dst: Optional[str] = None) -> Dict[str, int]:
        """Fill the zero-length normals, binormals and tangents a written FBX carries.

        Maya writes a ``(0, 0, 0)`` normal for each corner of a zero-area face
        (a hard-edged extrude that never moved), and Substance Painter's FBX
        reader (Assimp) then throws that mesh's WHOLE normal layer away and
        recomputes smooth normals, losing every hard edge (measured 2026-10-31;
        Painter's USD reader keeps them). Each null vector takes the vector of
        another corner on the same vertex that has one, else a unit vector: a
        zero-area face draws nothing, so the value only has to be valid.
        Nothing else in the file changes.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{mesh name: vectors filled}`` -- the name of the model the
            geometry is wired to, where there is one. When nothing is null the
            file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        report: Dict[str, int] = {}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None:
                return report
            graph = cls._model_graph(objects, sections.get(b"Connections"))
            model_of: Dict[int, str] = {}
            for child, parent in graph["links"]:
                if parent in graph["names"]:
                    model_of.setdefault(child, graph["names"][parent])
            for record in objects.children:
                if record.name != b"Geometry":
                    continue
                filled = cls._fill_null_vectors(record)
                if filled:
                    gid = graph["id_of"].get(id(record))
                    head = cls._scalars(record)
                    name = (
                        model_of.get(gid)
                        or (FbxFile.display_name(head[1]) if len(head) > 1 else "")
                        or f"Geometry {gid}"
                    )
                    report[name] = report.get(name, 0) + filled
            if not report:
                return report
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return report

    @classmethod
    def _fill_null_vectors(cls, geometry: _Record) -> int:
        """:meth:`repair_null_normals` for one ``Geometry``; how many it filled."""

        def text(record):
            value = cls._decoded(record)[0] if record is not None else b""
            return value.encode() if isinstance(value, str) else bytes(value or b"")

        parts = {child.name: child for child in geometry.children}
        index = parts.get(b"PolygonVertexIndex")
        corners = (
            [i if i >= 0 else ~i for i in cls._decoded(index)[0]]
            if index is not None
            else []
        )
        filled = 0
        for layer in geometry.children:
            array_name = cls._VECTOR_LAYERS.get(layer.name)
            if array_name is None:
                continue
            fields = {child.name: child for child in layer.children}
            array = fields.get(array_name)
            if array is None:
                continue
            values = list(cls._decoded(array)[0])
            vectors = [values[i : i + 3] for i in range(0, len(values) - len(values) % 3, 3)]
            nulls = [k for k, vector in enumerate(vectors) if not any(vector)]
            if not nulls:
                continue
            # The vertex each vector belongs to, where the layer says: another
            # corner on that vertex lends its vector.
            owner = None
            mapping = text(fields.get(b"MappingInformationType"))
            if (
                mapping == b"ByPolygonVertex"
                and text(fields.get(b"ReferenceInformationType")) == b"Direct"
                and len(vectors) == len(corners)
            ):
                owner = corners
            donors: Dict[int, List[float]] = {}
            if owner is not None:
                for k, vector in enumerate(vectors):
                    if any(vector):
                        donors.setdefault(owner[k], vector)
            for k in nulls:
                vectors[k] = donors.get(owner[k]) if owner is not None else None
                vectors[k] = vectors[k] or [0.0, 0.0, 1.0]
            flat = [c for vector in vectors for c in vector] + values[len(vectors) * 3 :]
            code = bytes(array.payload)[:1].decode("ascii")
            cls._replace_prop(array, 0, cls._pack_array(code, flat))
            filled += len(nulls)
        return filled

    @classmethod
    def _sole_media(
        cls, roots: List[_Record], graph: Mapping[str, Any], textures: set
    ) -> Tuple[set, List[str]]:
        """The ``Video`` objects only *textures* sample, and the file names of
        those holding bytes (sorted): what leaves with them.

        The SDK embeds a file's bytes once, in the first ``Video`` naming it: a
        file a kept ``Video`` names (another texture's) or a record names (a
        probe plugged into a slot) may ride here alone, so its ``Video`` stays,
        wired to nothing.
        """
        owners = graph["owners"]
        videos = {
            graph["id_of"][id(record)]: record
            for root in roots
            if root.name == b"Objects"
            for record in root.children
            if record.name == b"Video" and id(record) in graph["id_of"]
        }
        sole = {oid for oid in videos if owners.get(oid) and owners[oid] <= textures}
        held = {name.casefold() for name in cls._dependency_names(roots)}
        held |= {
            cls._video_file(record).casefold()
            for oid, record in videos.items()
            if oid not in sole
        }
        held.discard("")
        media = {oid for oid in sole if cls._video_file(videos[oid]).casefold() not in held}
        going = {id(child) for oid in media for child in videos[oid].children}
        names = sorted(
            name for name, content in cls._video_records(roots) if id(content) in going
        )
        return media, names

    @classmethod
    def drop_host_lighting_media(
        cls, src: str, dst: Optional[str] = None
    ) -> Dict[str, Any]:
        """Remove the textures only :attr:`HOST_LIGHTING_SLOTS` sample, with their media.

        An embedded-media export carries every file a material samples, and
        Maya's StingrayPBS samples Autodesk's own environment cubes and BRDF
        table in every material: a production office's FBX shipped
        ``specular_cube.png``, ``diffuse_cube.png`` and ``ibl_brdf_lut.png``
        once per material, and Unity extracted them beside the model, where
        nothing reads them (2026-10-19; the GLB build already sweeps them,
        :meth:`MeshConvert.prune_glb_unreferenced_textures`). A texture any
        other slot samples stays, and so does a file another ``Video`` or a
        scene record names (the SDK embeds a file's bytes once, in the first
        ``Video`` naming it), its media left wired to nothing. The slots
        themselves stay on the material, sampling nothing.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{"textures", "media"}`` -- how many textures went and the file
            names of the media that went with them (sorted). When none
            qualifies the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        report: Dict[str, Any] = {"textures": 0, "media": []}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            connections = sections.get(b"Connections")
            if objects is None or connections is None:
                return report
            graph = cls._model_graph(objects, connections)
            kinds = graph["kinds"]
            slots: Dict[int, List[Optional[bytes]]] = {}
            for _record, row in graph["rows"]:
                if len(row) >= 3 and kinds.get(row[1]) == b"Texture":
                    slot = row[3] if row[0] == b"OP" and len(row) > 3 else None
                    slots.setdefault(row[1], []).append(slot)
            doomed = {
                texture
                for texture, used in slots.items()
                if all(slot in cls.HOST_LIGHTING_SLOTS for slot in used)
            }
            if not doomed:
                return report
            media, report["media"] = cls._sole_media(roots, graph, doomed)
            counts = cls._remove_objects(
                sections, graph, doomed | media, cls._header_fmt(version >= 7500)[1]
            )
            report["textures"] = counts.get(b"Texture", 0)
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return report

    #: The objects a material is made of beside its textures: a hardware
    #: shader's binding to its effect (what a DCC writes for a shader of its own).
    SHADER_OBJECTS = (b"Implementation", b"BindingTable", b"BindingOperator")

    @classmethod
    def drop_materials(cls, src: str, dst: Optional[str] = None) -> Dict[str, Any]:
        """Remove every material, with what only materials use: the geometry alone.

        For a producer whose FBX writer cannot leave materials out: it exports
        the objects themselves, so each keeps the name the scene's records join
        it by, and this takes the shading out of the file. Each material goes
        with its textures, its shader's bindings, the curves that animate any
        of them and the media nothing else names (:meth:`_sole_media`: a
        lightmap a record names stays); each mesh loses its polygons' material
        indices, which name nothing now; and the carriers lose their
        ``materials`` record. A texture something else wears (a light's
        projection) stays.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{"materials", "textures", "media"}`` -- how many of each went,
            the media by file name (sorted). When the file has no shading at
            all it is not written.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        report: Dict[str, Any] = {"materials": 0, "textures": 0, "media": []}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None:
                return report
            graph = cls._model_graph(objects, sections.get(b"Connections"))
            kinds, owners = graph["kinds"], graph["owners"]
            layers = (b"Texture", b"LayeredTexture")
            shading = {oid for oid, kind in kinds.items() if kind == b"Material"}
            shading |= {oid for oid, kind in kinds.items() if kind in cls.SHADER_OBJECTS}
            # A texture sits under its material, or under a layered one that does.
            grew = True
            while grew:
                grew = False
                for oid, kind in kinds.items():
                    if kind in layers and oid not in shading and owners.get(oid, set()) <= shading:
                        shading.add(oid)
                        grew = True
            indices = sum(
                cls._drop_layer_element(record, b"LayerElementMaterial")
                for record in objects.children
                if record.name == b"Geometry"
            )
            stated = cls._drop_channel(roots, SceneRecords.MATERIALS.key)
            if not (shading or indices or stated):
                return report
            media, report["media"] = cls._sole_media(
                roots, graph, {oid for oid in shading if kinds[oid] in layers}
            )
            counts = cls._remove_objects(
                sections,
                graph,
                cls._owned_closure(graph, shading) | media,
                cls._header_fmt(version >= 7500)[1],
            )
            report["materials"] = counts.get(b"Material", 0)
            report["textures"] = counts.get(b"Texture", 0)
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return report

    @classmethod
    def rename_materials(cls, src: str, names: Mapping[str, str], dst: Optional[str] = None) -> int:
        """Give each material *names* lists (``{its name: the new one}``) its new name.

        For a host that keeps a material of its own under a name and hangs a
        file's material of that name on it. Only the material objects change: a
        scene record that names one still names it as the scene does.

        Parameters:
            src: The FBX to read.
            names: ``{name in the file: new name}``; one the file lacks is passed over.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            How many were renamed. At none the file is not written.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        renamed = 0
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            for record in (child for root in roots if root.name == b"Objects" for child in root.children):
                if record.name != b"Material":
                    continue
                head = cls._scalars(record)
                old = FbxFile.display_name(head[1]) if len(head) > 1 else None
                if old in names and names[old] != old:
                    cls._rename_object(record, old, names[old], b"Material")
                    renamed += record.replaced is not None
            if not renamed:
                return 0
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return renamed

    @classmethod
    def _drop_layer_element(cls, geometry: _Record, kind: bytes) -> bool:
        """Remove *geometry*'s *kind* layer elements and its layers' entries
        naming them; whether it had any."""
        kept = [child for child in geometry.children if child.name != kind]
        if len(kept) == len(geometry.children):
            return False
        geometry.children = kept

        def names_it(entry: _Record) -> bool:
            return entry.name == b"LayerElement" and any(
                child.name == b"Type" and cls._scalars(child)[:1] == [kind]
                for child in entry.children
            )

        for layer in kept:
            if layer.name == b"Layer":
                layer.children = [entry for entry in layer.children if not names_it(entry)]
        return True

    @classmethod
    def _drop_channel(cls, roots: Iterable[_Record], key: str) -> bool:
        """Remove the *key* record from every ``data_export`` carrier; whether
        one held it."""
        wanted, found = key.encode("utf-8"), False
        for name, model in cls._models(roots):
            if not SceneStoreBase.is_carrier(name):
                continue
            for props in (c for c in model.children if c.name == b"Properties70"):
                kept = [prop for prop in props.children if cls._scalars(prop)[:1] != [wanted]]
                found = found or len(kept) != len(props.children)
                props.children = kept
        return found

    # ---- machine paths ----------------------------------------------------

    #: The fields naming a ``Video``'s file, and its ``Properties70`` rows that do.
    _VIDEO_FIELDS = (b"Filename", b"RelativeFilename")
    _VIDEO_ROWS = (b"Path", b"RelPath")
    #: The fields naming a ``Texture``'s file.
    _TEXTURE_FIELDS = (b"FileName", b"RelativeFilename")

    @classmethod
    def drop_sounds(cls, src: str, dst: Optional[str] = None) -> int:
        """Remove the FBX's own sounds (:attr:`SOUND_CHAIN`'s ``Audio`` clips and
        their layers) with every connection naming one, the records as they are.

        For a reader that cannot open them: FBX2glTF 0.13.1 crashes on any
        ``Audio`` object, the FBX SDK's own included (measured on Maya 2025's
        export, 2026-12-06). The GLB takes its sounds from the delivery itself.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            How many clips went. With none, and no layer, the file is not
            written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        kinds = cls.SOUND_CHAIN[1:]
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None or not any(r.name in kinds for r in objects.children):
                return 0
            graph = cls._model_graph(objects, sections.get(b"Connections"))
            hlen = cls._header_fmt(version >= 7500)[1]
            gone = cls._remove_objects(sections, graph, set(), hlen, also=lambda record: record.name in kinds)
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return gone.get(b"Audio", 0)

    @classmethod
    def strip_machine_paths(
        cls, src: str, dst: Optional[str] = None
    ) -> Dict[str, List[str]]:
        """Remove the folders of the machine that wrote an FBX from a delivery.

        A writer stamps where it ran: Maya the staging file's path in the
        header's document URLs, its project folder and each map's absolute
        source; Blender its source ``.blend``. A delivery then carries its
        producer's user name and folders to whoever opens it (measured on
        Maya 2025's and Blender 5.1's writes, 2026-11-08). No reader needs
        them: Unity's importer and FBX2glTF read an embedded map from its
        ``Content``. So each absolute path in the header's ``SceneInfo`` is
        blanked, and every field naming an embedded map's file -- its
        ``Video`` (``Filename``, ``RelativeFilename``, ``Path``, ``RelPath``),
        the SDK's content-less second ``Video`` for a file it embedded once,
        and the ``Texture`` each is wired under -- names the bare file name,
        the spelling :meth:`embed_dependencies` writes and Unity extracts
        under; so is each ``Audio`` clip of a sound the file carries. A map the
        file does not carry keeps its path: it is how a reader finds the file.
        A sound it does not carry is found by its ``RelPath``, so its absolute
        ``Path`` is blanked. A binary FBX is rewritten through its records,
        an ASCII one (a Maya preset can write it) as text, line endings kept.

        Weighed: the writers' own path settings -- each governs how a host
        names its map references, never the header's document URLs, and a
        delivery's rule has to hold for every host's file alike; the FBX
        SDK's own property edits, Autodesk's native binding, a dependency
        pythontk cannot take; and a general FBX library -- none maintained
        reads and re-emits a binary FBX in pure Python. So the paths are
        rewritten by the record reader and writer the other post-write passes
        use (:meth:`embed_dependencies`, :meth:`drop_takes`), and an ASCII
        file, which has no maintained parser either, as text.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{"document", "media", "kept", "audio"}`` -- the header rows
            blanked, the embedded files' names whose fields changed, the
            maps the file only references, whose absolute paths stay, and the
            sounds it only references, whose absolute ``Path`` was blanked
            (each sorted). When
            nothing changes the file is not written at all.

        Raises:
            ValueError: *src* is neither a binary FBX this writer can re-emit
                nor an ASCII FBX.
        """
        report: Dict[str, Any] = {"document": set(), "media": set(), "kept": set(), "audio": set()}
        target = dst or src
        if not FbxFile.is_fbx(src):
            with open(src, "rb") as fh:
                data = fh.read()
            text = data.decode("utf-8", "surrogateescape")
            if not text.lstrip("\ufeff").startswith("; FBX"):
                raise ValueError("not an FBX")
            stripped = cls._strip_ascii(text, report)
            if stripped != text:
                encoded = stripped.encode("utf-8", "surrogateescape")

                def write(part: str) -> None:
                    with open(part, "wb") as out:
                        out.write(encoded)

                FileUtils.atomic_write(target, write)
            return {key: sorted(names) for key, names in report.items()}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            if not cls._strip_records(roots, report):
                return {key: sorted(names) for key, names in report.items()}
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return {key: sorted(names) for key, names in report.items()}

    @staticmethod
    def _is_absolute(text: str) -> bool:
        """Whether *text* is an absolute path on any system (``C:\\``, a UNC
        share, ``/home``), whichever system reads it."""
        return bool(text) and (ntpath.isabs(text) or posixpath.isabs(text))

    @staticmethod
    def _carried(files: Mapping[Any, str], content: Iterable[Any]) -> Dict[Any, str]:
        """``{media id: bare file name}`` of the media whose file the FBX
        carries: its own ``Content``, or another ``Video``'s naming the same
        file (the SDK embeds a file's bytes once, in the first naming it)."""

        def key(text: str) -> str:
            return text.replace("\\", "/").casefold()

        content = set(content)
        held = {key(files[oid]) for oid in content if files.get(oid)}
        return {
            oid: FileDependencies.file_name(text)
            for oid, text in files.items()
            if FileDependencies.file_name(text) and (oid in content or key(text) in held)
        }

    @classmethod
    def _strip_records(cls, roots: List[_Record], report: Dict[str, set]) -> bool:
        """:meth:`strip_machine_paths` over a binary FBX's *roots*, in place;
        whether anything changed."""
        changed = False
        sections = {record.name: record for record in roots}
        header = sections.get(b"FBXHeaderExtension")
        for info in header.children if header is not None else ():
            if info.name != b"SceneInfo":
                continue
            for block in info.children:
                if block.name != b"Properties70":
                    continue
                for row in block.children:
                    head = cls._scalars(row)
                    value = head[4] if len(head) >= 5 else None
                    if isinstance(value, bytes) and cls._is_absolute(
                        value.decode("utf-8", "replace")
                    ):
                        cls._replace_prop(row, 4, cls._pack_string(b""))
                        report["document"].add(head[0].decode("utf-8", "replace"))
                        changed = True
        objects = sections.get(b"Objects")
        records: Dict[bytes, Dict[int, _Record]] = {b"Video": {}, b"Texture": {}, b"Audio": {}}
        for record in objects.children if objects is not None else ():
            if record.name in records:
                head = cls._scalars(record)
                if head and isinstance(head[0], int):
                    records[record.name][head[0]] = record

        def text(record: _Record, index: int = 0) -> str:
            head = cls._scalars(record)
            value = head[index] if len(head) > index else None
            return value.decode("utf-8", "replace") if isinstance(value, bytes) else ""

        def fields(record: _Record, names, rows=()) -> List[Tuple[_Record, int]]:
            """``(record, property index)`` of each field naming a file."""
            found = [(child, 0) for child in record.children if child.name in names]
            for child in record.children:
                if child.name == b"Properties70":
                    found += [
                        (row, 4)
                        for row in child.children
                        if cls._scalars(row)[:1] and cls._scalars(row)[0] in rows
                    ]
            return found

        videos = records[b"Video"]
        files = {
            oid: next((text(c) for c in video.children if c.name == b"Filename"), "")
            for oid, video in videos.items()
        }
        content = [
            oid
            for oid, video in videos.items()
            if any(
                child.name == b"Content"
                and bytes(child.payload[:1]) == b"R"
                and struct.unpack_from("<I", bytes(child.payload), 1)[0] > 0
                for child in video.children
                if len(child.payload) >= 5
            )
        ]
        carried = cls._carried(files, content)

        def rename(found, name: str) -> bool:
            renamed = False
            for record, index in found:
                value = text(record, index)
                if value and value != name:
                    cls._replace_prop(record, index, cls._pack_string(name.encode("utf-8")))
                    renamed = True
            return renamed

        for oid, video in videos.items():
            found = fields(video, cls._VIDEO_FIELDS, cls._VIDEO_ROWS)
            if oid in carried:
                if rename(found, carried[oid]):
                    report["media"].add(carried[oid])
                    changed = True
            elif any(cls._is_absolute(text(record, index)) for record, index in found):
                report["kept"].add(FileDependencies.file_name(files[oid]))
        # A sound the file carries is named as its maps are; one it only names
        # is a timeline clip a reader finds beside the file, by its RelPath.
        clips = records[b"Audio"]
        paths = {oid: cls._audio_path(clip) for oid, clip in clips.items()}
        contents = {oid: cls._audio_content(clip) for oid, clip in clips.items()}
        inside = cls._carried(paths, [oid for oid, c in contents.items() if c is not None and len(c.payload) > 5])
        for oid, clip in clips.items():
            rows = cls._audio_rows(clip)
            if oid in inside:
                if rename([(row, 4) for row in rows.values()], inside[oid]):
                    report["media"].add(inside[oid])
                    changed = True
            elif b"Path" in rows and cls._is_absolute(text(rows[b"Path"], 4)):
                report["audio"].add(FileDependencies.file_name(text(rows[b"Path"], 4)))
                cls._replace_prop(rows[b"Path"], 4, cls._pack_string(b""))
                changed = True
        connections = sections.get(b"Connections")
        for row in connections.children if connections is not None else ():
            link = cls._scalars(row)
            if len(link) >= 3 and link[0] == b"OO" and link[1] in carried:
                texture = records[b"Texture"].get(link[2])
                if texture is not None and rename(
                    fields(texture, cls._TEXTURE_FIELDS), carried[link[1]]
                ):
                    report["media"].add(carried[link[1]])
                    changed = True
        return changed

    #: An ASCII FBX line opening a block (``Video: 101, "Video::wood", "Clip" {``),
    #: a ``C: "OO",child,parent`` connection, and a quoted value.
    _ASCII_OPEN = re.compile(r'^\s*([\w|]+):\s*(-?\d+)?')
    _ASCII_LINK = re.compile(r'^\s*C:\s*"OO"\s*,\s*(-?\d+)\s*,\s*(-?\d+)')
    _ASCII_QUOTED = re.compile(r'"([^"]*)"')

    @classmethod
    def _strip_ascii(cls, text: str, report: Dict[str, set]) -> str:
        """:meth:`strip_machine_paths` over an ASCII FBX's *text*."""
        lines = text.splitlines(keepends=True)

        def quoted(index: int) -> List[Any]:
            return list(cls._ASCII_QUOTED.finditer(lines[index]))

        def put(index: int, nth: int, value: str) -> None:
            match = quoted(index)[nth]
            line = lines[index]
            lines[index] = line[: match.start(1)] + value + line[match.end(1) :]

        stack: List[str] = []
        objects: Dict[str, Dict[int, Dict[str, Any]]] = {"Video": {}, "Texture": {}, "Audio": {}}
        current: Optional[Dict[str, Any]] = None
        links: List[Tuple[int, int]] = []
        awaiting = None  # the object whose ``Content:`` value may be on the next line
        for index, line in enumerate(lines):
            body = line.rstrip("\r\n")
            bare = cls._ASCII_QUOTED.sub('""', body).strip()
            head = cls._ASCII_OPEN.match(body)
            field = head.group(1) if head else None
            if awaiting is not None:
                if bare.startswith('""') and any(m.group(1) for m in quoted(index)):
                    awaiting["content"] = True
                awaiting = None
            if bare.endswith("{"):
                if (
                    stack == ["Objects"]
                    and field in objects
                    and head.group(2) is not None
                ):
                    current = {"fields": [], "content": False, "file": ""}
                    objects[field][int(head.group(2))] = current
                stack.append(field or "")
                continue
            if bare == "}":
                if stack:
                    stack.pop()
                if len(stack) < 2:
                    current = None
                continue
            if stack[-3:] == ["FBXHeaderExtension", "SceneInfo", "Properties70"] and field == "P":
                values = quoted(index)
                if len(values) >= 5 and cls._is_absolute(values[4].group(1)):
                    put(index, 4, "")
                    report["document"].add(values[0].group(1))
                continue
            link = cls._ASCII_LINK.match(body)
            if link:
                links.append((int(link.group(1)), int(link.group(2))))
                continue
            if current is None or field is None:
                continue
            values = quoted(index)
            if field in ("Filename", "FileName", "RelativeFilename") and values:
                current["fields"].append((index, 0))
                if field in ("Filename", "FileName"):
                    current["file"] = values[0].group(1)
            elif field == "P" and len(values) >= 5 and values[0].group(1) in ("Path", "RelPath"):
                current["fields"].append((index, 4))
                current["file"] = current["file"] or values[4].group(1)
            elif field == "Content":
                if any(m.group(1) for m in values):
                    current["content"] = True
                else:
                    awaiting = current

        videos = objects["Video"]
        carried = cls._carried(
            {oid: video["file"] for oid, video in videos.items()},
            [oid for oid, video in videos.items() if video["content"]],
        )

        def rename(record: Dict[str, Any], name: str) -> bool:
            renamed = False
            for index, nth in record["fields"]:
                value = quoted(index)[nth].group(1)
                if value and value != name:
                    put(index, nth, name)
                    renamed = True
            return renamed

        for oid, video in videos.items():
            if oid in carried:
                if rename(video, carried[oid]):
                    report["media"].add(carried[oid])
            elif any(
                cls._is_absolute(quoted(index)[nth].group(1)) for index, nth in video["fields"]
            ):
                report["kept"].add(FileDependencies.file_name(video["file"]))
        for child, parent in links:
            texture = objects["Texture"].get(parent)
            if child in carried and texture is not None and rename(texture, carried[child]):
                report["media"].add(carried[child])
        clips = objects["Audio"]
        inside = cls._carried(
            {oid: clip["file"] for oid, clip in clips.items()},
            [oid for oid, clip in clips.items() if clip["content"]],
        )
        for oid, clip in clips.items():
            if oid in inside:
                if rename(clip, inside[oid]):
                    report["media"].add(inside[oid])
                continue
            for index, nth in clip["fields"]:  # a reader finds it by its RelPath
                values = quoted(index)
                if values[0].group(1) == "Path" and cls._is_absolute(values[nth].group(1)):
                    report["audio"].add(FileDependencies.file_name(values[nth].group(1)))
                    put(index, nth, "")
        return "".join(lines)

    @classmethod
    def embed_dependencies(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        search_dirs: Sequence[str] = (),
        walk_root: str = "",
        files: Iterable[Any] = (),
        logger: Any = None,
    ) -> Dict[str, Any]:
        """Embed every file the FBX's scene records name, so nothing ships beside it.

        The post-write step both Scene Exporters and the Unity hand-off run on
        an FBX deliverable. The records name their files by FILE NAME --
        ``lightmaps`` its maps and its reflection probe,
        ``shadows`` its silhouette, atlas and horizon maps, ``materials``
        each material's maps (:meth:`dependencies`) -- and a lighting-only
        bake leaves its maps on no material, so the FBX used to carry none of
        them: the consumer copied them in by hand, or imported unlit with a
        silhouette shadow. A material's own map is usually inside already
        (left as it is); one its slots cannot carry -- an openPBRSurface's --
        goes in here.
        The ``audio`` record then states what went in: its ``media`` is the
        SHA-256 of each audio file the FBX now carries, by the cue's 'sound'
        that names it (:meth:`AudioUtils.media_digests
        <pythontk.AudioUtils.media_digests>`), the bytes Unity compares a
        same-named sound against before it reuses one; a digest of a file no
        longer inside is dropped. Only this pass knows what was embedded, so a
        write without it carries no digest -- a raw export reads as one from
        before them, and Unity binds its clips as it did.
        Each name is resolved the way the GLB appliers resolve it: a packed
        metal / roughness image the export's ``materials`` producer wrote
        into the pack store (``MaterialFamilies.packed_file``), else the first
        of *search_dirs* holding that file (the host's own answer to where
        its maps live), then the FBX's own folder, then -- for what those miss
        -- anywhere under *walk_root* (:meth:`FileDependencies.find_files`; a
        unique hit, never a guess between same-named copies), and goes in as
        :meth:`embed` puts a file -- under the record's own spelling of the
        name, the join key. A name the FBX already embeds is left as it is;
        one found nowhere is reported and warned, naming *walk_root* (the
        folders tried go to DEBUG, the run log's detail).

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            search_dirs: Folders to resolve the names against, in priority
                order (a DCC's ``LightmapRecords.search_dirs``).
            walk_root: The folder a name those miss is searched for under,
                recursively -- the project's texture root; ``""`` for none.
            files: Further files to embed, for a host whose records name
                their files by something other than a file name: a path (it
                goes in under its file name) or a ``(name, path)`` pair -- an
                audio cue names its sound by the file the delivery carries,
                which the host resolves to its source (:meth:`audio_sounds`).
            logger: Where the outcome goes; this module's logger otherwise.

        Returns:
            ``{"named", "embedded", "present", "missing", "bytes"}`` -- the
            names the records give, the file names added, the ones already
            in the file, the named files found nowhere, and the bytes added.
            When nothing is added the file is not written at all. A file
            without the binary-FBX magic (an ASCII FBX, another format) is
            no file this pass can carry anything in: it is left as it is and
            the report is empty, so a caller handing every delivered file
            here needs no gate of its own.

        Raises:
            ValueError: *src* has the binary-FBX magic but this writer cannot
                re-emit it (truncated, corrupt).
            OSError: *src*, or a file found or named, cannot be read.
        """
        log = logger or logging.getLogger(__name__)
        report: Dict[str, Any] = {
            "named": [],
            "embedded": [],
            "present": [],
            "missing": [],
            "bytes": 0,
        }
        with open(src, "rb") as fh:
            if fh.read(len(FBX_MAGIC)) != FBX_MAGIC:
                log.debug("FBX dependencies: %s is not a binary FBX; left as it is.", src)
                return report
        dirs = [d for d in search_dirs if d]
        dirs.append(os.path.dirname(os.path.abspath(src)))
        walk_root = walk_root if walk_root and os.path.isdir(walk_root) else ""
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            sections = {record.name: record for record in roots}
            report["named"] = cls._dependency_names(roots)
            inside = {name.casefold() for name, _r in cls._media_records(roots)}
            report["present"] = [n for n in report["named"] if n.casefold() in inside]
            extra = [cls._named(path) for path in files]
            handed = inside | {name.casefold() for name, _path in extra}
            located, report["missing"], twins = MaterialFamilies.locate(
                [n for n in report["named"] if n.casefold() not in handed], dirs, walk_root
            )
            found: List[Tuple[str, str]] = list(located.items())
            hlen = cls._header_fmt(version >= 7500)[1]
            added = cls._add_media(sections, [*found, *extra], hlen)
            report["embedded"] = added["embedded"]
            report["bytes"] = added["bytes"]
            report["present"] += [
                n for n in added["present"] if n not in report["present"]
            ]
            digested = cls._digest_audio(roots)
            if report["embedded"] or digested:
                target = dst or src
                part = cls._write_part(target, version, roots, footer_id, magic)
        if report["embedded"] or digested:
            cls._promote(part, target)
            log.info(
                "FBX dependencies: embedded %d file(s), %.1f MB: %s.",
                len(report["embedded"]),
                report["bytes"] / 1e6,
                ", ".join(report["embedded"]),
            )
        if report["missing"]:
            log.debug(
                "FBX dependencies: looked in %s%s.",
                ", ".join(dirs),
                f", then under {walk_root}" if walk_root else "",
            )
            where = (
                f"{walk_root} or any of its subfolders"
                if walk_root
                else f"the {len(dirs)} folder(s) searched"
            )
            names = [
                f"{n} ({twins[n]} same-named files, none guessed)" if n in twins else n
                for n in report["missing"]
            ]
            log.warning(
                "FBX dependencies: not found in %s, so the FBX ships without: %s.",
                where,
                ", ".join(names),
            )
        return report

    @classmethod
    def _digest_audio(cls, roots: List[_Record]) -> bool:
        """Set the applied ``audio`` record's ``media`` to the digests of the
        audio files *roots* embed (:meth:`AudioUtils.media_digests
        <pythontk.AudioUtils.media_digests>`), in memory; ``True`` when that
        changed the record. One with no digest to state carries no ``media``."""
        from pythontk.audio_utils._audio_utils import AudioUtils

        found = cls._applied_channel(roots, SceneRecords.AUDIO.key)
        if found is None or not isinstance(found[1], dict):
            return False
        prop, payload = found
        if not SceneRecords.AUDIO.is_current(payload):
            return False
        files = {
            name: cls._raw(record)
            for name, record in cls._media_records(roots)
            if os.path.splitext(name)[1].lower() in AudioUtils.SOURCE_EXTENSIONS
        }
        updated = AudioUtils.with_media(payload, files)
        if updated == payload:
            return False
        cls._replace_prop(prop, 4, cls._pack_string(json.dumps(updated).encode("utf-8")))
        return True

    @classmethod
    def extract_dependencies(cls, src: str, dst_dir: str) -> Dict[str, str]:
        """Write each file the FBX's records name AND embeds into *dst_dir*.

        The reverse of :meth:`embed_dependencies`, for a reader of a DELIVERED
        FBX that joins the records' names against folders -- the GLB build's
        lightmap and shadow appliers. Each file goes out byte for byte under
        the record's spelling of its name; a name the FBX does not embed is
        left out, and so is media no record names (a material's own map is
        the converter's to read).

        Parameters:
            src: The FBX to read.
            dst_dir: An existing folder; same-named files there are replaced.

        Returns:
            ``{file name: path written}``, in record order; empty when the
            records name nothing the file embeds.

        Raises:
            ValueError: *src* is not a binary FBX this writer can read.
            OSError: A file could not be written.
        """
        return cls.extract(src, dst_dir)

    @classmethod
    def extract(
        cls, src: str, dst_dir: str, names: Optional[Iterable[str]] = None
    ) -> Dict[str, str]:
        """Write each of *names* the FBX embeds into *dst_dir*, byte for byte.

        The general form of :meth:`extract_dependencies` (which is this with
        *names* ``None``: the files the records name): a reader that joins
        names against folders -- the GLB build binding a materials record's
        maps -- takes the deliverable's own bytes rather than whatever a disk
        holds under the name. Each file goes out under the spelling asked for,
        matched without case; a name the FBX does not embed is left out.

        Parameters:
            src: The FBX to read.
            dst_dir: An existing folder; same-named files there are replaced.
            names: The file names to write; ``None`` takes the records'.

        Returns:
            ``{file name: path written}``, in *names*' order.

        Raises:
            ValueError: *src* is not a binary FBX this writer can read.
            OSError: A file could not be written.
        """
        written: Dict[str, str] = {}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = cls._load(buf)
            wanted = cls._dependency_names(roots) if names is None else list(names)
            if not wanted:
                return written
            media: Dict[str, _Record] = {}
            for name, record in cls._media_records(roots):
                media.setdefault(name.casefold(), record)
            for name in wanted:
                record = media.get(str(name).casefold())
                if record is None or name in written:
                    continue
                path = os.path.join(dst_dir, name)
                with open(path, "wb") as out:
                    out.write(cls._raw(record))
                written[name] = path
        return written

    @classmethod
    def drop_takes(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        names: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Remove the named animation takes, and everything only they own.

        Each named ``AnimationStack`` goes with every layer, curve node and
        curve reachable ONLY through dropped owners (an object another take
        still reaches is kept), every connection naming a removed object, its
        ``Takes`` entry, and the removed objects' ``Definitions`` counts. A
        ``Takes/Current`` that named a dropped take points at the first take
        left. Geometry, materials, media and the surviving takes are copied
        byte for byte.

        Why it exists: a file of shots ships one take per shot and no other,
        but a DCC's take split can write its whole-timeline take beside the
        shots' takes, so the exporters drop it after the write -- and
        FBX2glTF bakes EVERY node
        at EVERY frame of EVERY take, so a take left in costs the GLB build
        the whole performance a second time (measured on a production
        assembly, 18 shots, 3723 exported nodes: 1377 s -> 537 s of
        conversion, 491 MB -> 385 MB of converter input).

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            names: Take (``AnimationStack`` display) names to drop. Names the
                file does not carry are ignored. ``None`` drops every take:
                the scene at rest, for a build that reads only that
                (:meth:`MeshConvert.embed_fbx_highlight_probes`).

        Returns:
            ``{"takes", "objects", "connections"}`` -- the take names dropped
            (file order), ``{record name: count}`` removed, and the number of
            connections removed. When no named take is present the file is not
            written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        wanted = None if names is None else {str(name) for name in names}
        report: Dict[str, Any] = {"takes": [], "objects": {}, "connections": 0}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            sections = {record.name: record for record in roots}
            if sections.get(b"Objects") is None:
                return report
            stacks = {
                uid: name
                for uid, name in cls._stacks(sections).items()
                if wanted is None or name in wanted
            }
            if not stacks:
                return report
            report = cls._drop_stacks(sections, stacks)
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return report

    @classmethod
    def keep_takes(
        cls,
        path: str,
        names: Iterable[str],
        logger: Any = None,
    ) -> Optional[Dict[str, Any]]:
        """Leave the written FBX at *path* only the takes *names* declares.

        A file of shots ships one take per shot and no other, but a DCC's
        take split can write its whole-timeline take beside them (Maya's
        ``Take 001``); every take *names* does not hold (case aside) is dropped, in place
        (:meth:`drop_takes`). Run right after the write and before anything
        reads the file -- a GLB is converted from its takes. Nothing is
        dropped when *names* is empty (a scene with no shots: its one
        whole-timeline take ships), when every take is declared, or when
        none is (a file the split never reached keeps the one take it has).
        Never raises: the file is already written, and a take left in it is
        the file as written, not a broken one (``ExportVerifier``'s
        ``check_fbx_takes`` names it).

        Weighed: asking the writer not to write the take -- Maya's FBX plug-in
        writes its whole-timeline take beside every split and has no switch
        for it (``FBXExportSplitAnimationIntoTakes`` adds takes, never
        removes that one); the FBX SDK's own take removal
        (``FbxScene.RemoveAnimStack``), Autodesk's native binding, a
        dependency pythontk cannot take; and leaving it for each reader to
        skip -- Unity's importer and FBX2glTF make a clip of every take, the
        GLB build paying for it in time and size (:meth:`drop_takes`). So the
        take is dropped from the written file by the binary writer the other
        post-write passes use.

        Parameters:
            path: The FBX just written.
            names: The declared take names: one per shot.
            logger: Where the outcome goes; this module's logger otherwise.

        Returns:
            The :meth:`drop_takes` report, or ``None`` when nothing was
            dropped.
        """
        log = logger or logging.getLogger(__name__)
        # The shot/take join ignores case, as every reader of it does.
        declared = {str(name).casefold() for name in names or ()}
        if not declared or not os.path.isfile(path or ""):
            return None
        try:
            present = FbxFile.load(path, raw_payloads=False).take_names()
            drop = [name for name in present if name.casefold() not in declared]
            if not drop or len(drop) == len(present):
                return None
            report = cls.drop_takes(path, names=drop)
        except Exception:  # noqa: BLE001 - the write already happened
            log.warning(
                "The takes no shot names could not be dropped; the FBX ships "
                "them beside the shot takes.",
                exc_info=True,
            )
            return None
        shipped = len(present) - len(report["takes"])
        log.info(
            f"Dropped {', '.join(report['takes'])} from the FBX: it ships "
            f"{shipped} {'take' if shipped == 1 else 'takes'}, the ones its shots hold."
        )
        return report

    @classmethod
    def fit_take_windows(
        cls, path: str, logger: Any = None
    ) -> Dict[str, Tuple[float, float]]:
        """Make each take of the written FBX at *path* declare exactly the keys
        it holds, in place.

        A take declares its window twice -- its ``Takes`` entry's
        ``LocalTime`` / ``ReferenceTime`` and its ``AnimationStack``'s
        ``LocalStart`` / ``LocalStop`` / ``ReferenceStart`` /
        ``ReferenceStop`` -- and holds its curves' keys
        (:meth:`FbxFile.take_ticks`). Readers disagree on which they follow:
        Unity's model importer cuts a take's clip by the declared window, a
        GLB converted from the file (FBX2glTF) runs over the keys. Maya's
        writer declares a take with no shots over the playback range whatever
        it holds (measured on Maya 2025 / FBX 2020.3.6, 2026-11-05: keys
        10-100 under a 1-120 playback range, the bake on or off, declared
        1-120; a resampled -10-130 bake held -10-130), so one file gave Unity
        and the GLB two clips. Every declared time is set to the take's key
        extent, measured off the file itself: whatever the writer was asked,
        the file is the account of what it holds (an ancestor the writer
        carried along, keys a bake widened). A take with no keys keeps the
        window it declares; a file whose windows already fit is not
        rewritten. Run on a file whose takes are meant to span what they hold:
        a file of shots declares each shot's own range and is left alone.

        Weighed: moving the host's playback range around the write so its
        writer declares the span itself (a host's retired take fit) is a
        suspend / restore of the artist's scene (CODE_STANDARD section 13),
        and it had to PREDICT the span before the write -- it missed the
        ancestors the plug-in carries along and modeled only keyed curves.
        The FBX SDK's own take API (``FbxAnimStack.SetLocalTimeSpan``) is
        Autodesk's native binding, a dependency pythontk cannot take. A take
        split over a predicted extent (``FBXExportSplitAnimationIntoTakes``)
        predicts as well, and bakes. Unity's ``ModelImporter`` clip settings
        would make Unity the authority and leave every other reader of the
        file wrong. So the file is rewritten by the binary writer the other
        post-write passes use (:meth:`keep_takes`, :meth:`drop_takes`). Never
        raises: the file is already written, and a take still declaring its
        writer's window is the file as written, warned.

        Parameters:
            path: The FBX just written.
            logger: Where a failure is warned; this module's logger otherwise.

        Returns:
            ``{take: (start, end)}`` in SECONDS, the window each take declares
            once the pass has run; ``{}`` when *path* is missing or cannot be
            read (an ASCII FBX).
        """
        log = logger or logging.getLogger(__name__)
        if not os.path.isfile(path or ""):
            return {}
        rate = FbxFile.TICKS_PER_SECOND
        try:
            fbx = FbxFile.load(path, raw_payloads=False, span_arrays=("KeyTime",))
            held = fbx.take_ticks()
            windows = dict(fbx.take_windows())
            part = None
            with (
                open(path, "rb") as fh,
                mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
            ):
                version, roots, footer_id, magic = cls._load(buf)
                sections = {record.name: record for record in roots}
                hlen = cls._header_fmt(version >= 7500)[1]
                objects = sections.get(b"Objects")
                changed = False
                for record in objects.children if objects is not None else ():
                    if record.name != b"AnimationStack":
                        continue
                    head = cls._scalars(record)
                    name = FbxFile.display_name(head[1]) if len(head) > 1 else None
                    if name not in held:
                        continue
                    lo, hi = held[name]
                    windows[name] = (lo / rate, hi / rate)
                    times = {
                        b"LocalStart": lo,
                        b"LocalStop": hi,
                        b"ReferenceStart": lo,
                        b"ReferenceStop": hi,
                    }
                    if cls._named_times(record) != times:
                        cls._set_times(record, times, hlen)
                        changed = True
                    entry = cls._take_entry(sections, name)
                    if entry is None:
                        continue
                    stated = {
                        child.name: list(cls._scalars(child)[:2])
                        for child in entry.children
                    }
                    if any(
                        stated.get(tag) != [lo, hi]
                        for tag in (b"LocalTime", b"ReferenceTime")
                    ):
                        span = [cls._pack_long(lo), cls._pack_long(hi)]
                        cls._set_entry_fields(
                            entry, {b"LocalTime": span, b"ReferenceTime": span}, hlen
                        )
                        changed = True
                if changed:
                    part = cls._write_part(path, version, roots, footer_id, magic)
            if part is not None:
                cls._promote(part, path)
        except Exception:  # noqa: BLE001 - the write already happened
            log.warning(
                "The FBX's takes could not be fitted to what they hold; each "
                "ships the window its writer declared.",
                exc_info=True,
            )
            return {}
        return windows

    #: The channels every importer of a take reads as motion: what one of them
    #: holds, an engine plays as a clip.
    TRANSFORM_CHANNELS = ("Lcl Translation", "Lcl Rotation", "Lcl Scaling")

    @classmethod
    def hold_takes(
        cls,
        path: str,
        takes: Optional[Mapping[str, Tuple[float, float]]] = None,
        *,
        shotless: bool = False,
        logger: Any = None,
    ) -> Dict[str, Tuple[float, float]]:
        """Make each take of the written FBX at *path* a clip every reader
        makes, in place: the ``data_export`` carrier holds still over its window.

        A shot that only fades, glows or speaks moves no node. What it plays is
        in the file's records -- ``render_effects``' curves, ``audio``'s cues,
        in seconds from the take's start -- and they need a clip to play on.
        Measured in Unity 6000.3 (2026-12-06): a file whose takes key only
        custom attributes, or nothing, imports with no clip at all, and one
        constant transform curve makes every take arrive, its length its
        window's. Blender's writer leaves out a take that moves nothing; a GLB
        has had its still clips held since the takes became its clips
        (``MeshConvert``'s take spans). So a take no transform curve plays
        across its window is held: one curve on the carrier's translation, at
        its rest, a key at each end -- on the carrier because nothing is drawn
        there and no one moves it. Where one take needs it every take has it:
        a channel one take animates and another does not plays its rest there
        (``ExportVerifier``'s ``check_fbx_take_channels``).

        Weighed: keying the carrier in the scene for the write (a suspend /
        restore of the artist's scene, and Blender's writer drops a constant
        curve); and asking each importer to build the clips from the record
        (every reader of the file but ours would still find none).

        Never raises: the file is already written, and a take left as it was
        is the file as its writer left it, warned. A file with no carrier
        carries no record to play and is left alone.

        Parameters:
            path: The FBX just written.
            takes: ``{take: (start, end)}`` in SECONDS: the window each is to
                play. A take the file lacks is added; one declaring another
                window declares this one. ``None`` takes the file's own.
            shotless: *takes* is the one take of a scene with no shots, which
                is held only where a record plays on it: a prop with nothing
                to play keeps no clip.
            logger: Where the outcome goes; this module's logger otherwise.

        Returns:
            ``{take: (start, end)}`` in seconds of the takes held; ``{}`` when
            none needed it.
        """
        log = logger or logging.getLogger(__name__)
        if not os.path.isfile(path or ""):
            return {}
        rate = FbxFile.TICKS_PER_SECOND

        def ticks(spans: Mapping[str, Tuple[float, float]]) -> Dict[str, Tuple[int, int]]:
            return {str(n): (round(s * rate), round(e * rate)) for n, (s, e) in spans.items()}

        try:
            fbx = FbxFile.load(path, raw_payloads=False, span_arrays=("KeyTime",))
            present = fbx.take_names()
            declared = ticks(fbx.take_windows())
            windows = {name: declared[name] for name in present if name in declared}
            windows.update(ticks(takes or {}))
            windows = {name: span for name, span in windows.items() if span[1] > span[0]}
            curves = fbx.take_curves()

            def plays(name: str) -> bool:
                lo, hi = windows[name]
                return declared.get(name) == (lo, hi) and any(
                    prop in cls.TRANSFORM_CHANNELS and first is not None and first <= lo + 1 and last >= hi - 1
                    for (_target, prop, _channel), (first, last, _count) in curves.get(name, {}).items()
                )

            if all(name in present and plays(name) for name in windows):
                return {}
            with (
                open(path, "rb") as fh,
                mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
            ):
                version, roots, footer_id, magic = cls._load(buf)
                if shotless and not cls._plays_records(roots):
                    return {}
                if not cls._hold(roots, windows, cls._header_fmt(version >= 7500)[1]):
                    return {}
                part = cls._write_part(path, version, roots, footer_id, magic)
            cls._promote(part, path)
        except Exception:  # noqa: BLE001 - the write already happened
            log.warning(
                "The FBX's takes could not be held: a take that moves nothing "
                "may import as no clip.",
                exc_info=True,
            )
            return {}
        log.debug(f"Held {', '.join(windows)} over {'its window' if len(windows) == 1 else 'their windows'}.")
        return {name: (lo / rate, hi / rate) for name, (lo, hi) in windows.items()}

    #: The name :meth:`merge_takes` gives the one take it leaves: the take an
    #: unsplit export carries, so an importer meets the plain one-take file
    #: the merge has made of it (Blender names each action ``<object>|Take
    #: 001``, as for any Maya file).
    MERGED_TAKE = "Take 001"

    @classmethod
    def merge_takes(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        takes: Optional[Iterable[str]] = None,
        name: Optional[str] = MERGED_TAKE,
        tolerance: float = 1e-4,
        keep: Iterable[str] = (),
    ) -> Dict[str, Any]:
        """Rewrite the file's animation as ONE take: the union of *takes*.

        The import half of :meth:`FbxFile.take_layout`. No DCC merges takes on
        import, and none can be made to: Maya plays the one take
        ``FBXImportSetTake`` names (sequential merge imports REPLACE a curve,
        and a per-take namespace import pasted back lost 63 of 1735 channels
        on a production file), Blender assigns each object the first stack's
        action. So the file is made a one-take file first, and imported once.

        Every key of every merged take stays at its stored time with its
        stored value, flags and slopes (a computed tangent beside a boundary
        aside, below); a time two takes both key (a gap-0
        seam) is kept once. Each channel lands on the kept take's curve -- the
        file's current take when it is merged, else the first merged take --
        and a channel, curve node or layer only a later take has is re-wired
        onto the kept take's layer (curve node, stack). The kept stack's
        ``LocalStart`` / ``LocalStop`` (and ``Reference*``) and its ``Takes``
        entry widen to the union, it becomes ``Takes/Current``, and every
        other stack goes with everything only it owns (:meth:`drop_takes`).
        Geometry, materials and media are copied byte for byte. Between two
        takes' keys -- frames no take keys -- the curve interpolates as the
        earlier take's last key says. A key whose tangent the importer
        computes from its neighbors (Maya's spline, clamped, auto) and whose
        neighbors the merge changed -- a take's end key, the next take's
        first beside it -- is written as a user tangent carrying the slopes
        it plays in its own take (broken at a seam whose sides differ), so
        each take plays as it does alone, between frames too.

        A single-take or covered file needs no merge (``take_layout`` says
        so); merging one take only renames it -- its layer too, where the
        layer bears the take's name (Blender names each layer after its take,
        and its importer names an action ``<object>|<take>|<layer>`` once the
        two differ).

        *keep* leaves takes in the file whole, each its own stack beside the
        merged one: the ``stash`` of a layout, so ONE import carries both what
        plays and the alternatives an importer parks (Blender's makes an
        action per stack and object -- a second import of the same objects
        could only duplicate them).

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            takes: Take names to merge, in any order; ``None`` merges the
                layout's ``live`` takes.
            name: The merged take's name; ``None`` keeps the kept take's own.
            tolerance: As :meth:`FbxFile.take_layout` judges agreement.
            keep: Take names left as they are -- not merged, not dropped. None
                of them may be merged, be named *name*, or share an animation
                object (curve, curve node, layer) with a merged take.

        Returns:
            ``{"path", "take", "takes", "dropped", "channels", "keys",
            "seams", "rewired", "objects", "connections"}`` -- the file
            written, the merged take's name, the takes merged and the takes
            left out (file order; every stack but the kept one and *keep*'s
            goes), the channels written, their keys in all,
            the keys a shared time collapsed, the connections added to re-wire
            what only a dropped take held, ``{record name: count}`` removed
            and the connections removed. With nothing to merge the file is not
            written at all (``path`` ``None``).

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit (a
                cut or corrupt record included), a named take is not in it,
                two of *takes* disagree -- the message names both takes, the
                channel and the frame -- or a *keep* take is merged, named
                *name* or shares an animation object with a merged take.
            OSError: The merged file could not be written or put in place.
        """
        report: Dict[str, Any] = {
            "path": None,
            "take": None,
            "takes": [],
            "dropped": [],
            "channels": 0,
            "keys": 0,
            "seams": 0,
            "rewired": 0,
            "objects": {},
            "connections": 0,
        }
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None:
                return report
            connections = sections.get(b"Connections")
            if connections is None:  # nothing is wired, so nothing is keyed
                return report
            hlen = cls._header_fmt(version >= 7500)[1]
            model = FbxFile._build_take_model(*cls._take_rows(objects, connections))
            current, fps = cls._takes_settings(sections)
            known = [take["name"] for take in model["takes"]]
            parked = [str(take) for take in keep]
            if takes is None:
                wanted = FbxFile._layout(model, current, tolerance, fps)["live"]
                named = list(parked)
            else:
                wanted = [str(take) for take in takes]
                named = wanted + parked
            missing = [take for take in named if take not in known]
            if missing:
                raise ValueError(
                    f"FBX {src!r} has no take {', '.join(map(repr, missing))}; "
                    f"it has {', '.join(map(repr, known)) or 'none'}"
                )
            both = [take for take in parked if take in wanted]
            if both:
                raise ValueError(
                    f"FBX takes {', '.join(map(repr, both))} cannot be both merged "
                    "and kept"
                )
            chosen = [take for take in model["takes"] if take["name"] in wanted]
            if not chosen:
                return report
            for i, take in enumerate(chosen[1:], 1):
                reason = FbxFile._first_conflict(
                    take, chosen[:i], model["labels"], tolerance, fps
                )
                if reason is not None:
                    raise ValueError(
                        f"FBX takes cannot merge: {reason} -- merge only takes "
                        "that agree (FbxFile.take_layout()['live'])"
                    )
            kept = next((t for t in chosen if t["name"] == current), chosen[0])
            final = name or kept["name"]
            if final in parked:
                raise ValueError(
                    f"FBX merged take name {final!r} is a kept take's; pass another "
                    "name"
                )

            def owned(take: Mapping[str, Any]) -> set:
                """The animation objects *take* reaches: layers, nodes, curves."""
                found = set(take["layers"]) | set(take["nodes"].values())
                for channel in take["channels"].values():
                    found.update((channel["node"], channel["id"]))
                return found

            held = [t for t in model["takes"] if t["name"] in parked]
            if held:
                # A kept take sharing an object with a merged one would be
                # rewritten by the merge (a curve's keys, a node's components).
                merging = set().union(*(owned(t) for t in chosen))
                for take in held:
                    if owned(take) & merging:
                        raise ValueError(
                            f"FBX take {take['name']!r} shares animation objects "
                            "with a merged take; it cannot be kept beside the merge"
                        )

            records: Dict[int, _Record] = {}
            for record in objects.children:
                head = cls._scalars(record)
                if head and isinstance(head[0], int):
                    records[head[0]] = record
            components: Dict[int, Dict[str, int]] = {}
            for take in model["takes"]:
                for key, channel in take["channels"].items():
                    components.setdefault(channel["node"], {}).setdefault(
                        key[2], channel["id"]
                    )
            layers = list(kept["layers"])
            nodes = dict(kept["nodes"])

            def wire(child: int, parent: int, prop: Optional[str] = None) -> None:
                connections.children.append(cls._connection(child, parent, prop, hlen))
                report["rewired"] += 1

            order: Dict[Tuple[Any, ...], None] = {}
            for take in chosen:
                order.update(dict.fromkeys(take["channels"]))
            first = last = None
            for key in order:
                target, prop, component, index = key
                sources = [take for take in chosen if key in take["channels"]]
                while len(layers) <= index:  # a layer the kept take lacks
                    donor = next(t for t in chosen if len(t["layers"]) > len(layers))
                    layer = donor["layers"][len(layers)]
                    wire(layer, kept["stack"])
                    layers.append(layer)
                    for (t, p, i), node in donor["nodes"].items():
                        if i == len(layers) - 1:
                            nodes.setdefault((t, p, i), node)
                node = nodes.get((target, prop, index))
                if node is None:  # a property the kept take does not animate
                    node = sources[0]["channels"][key]["node"]
                    wire(node, layers[index])
                    nodes[(target, prop, index)] = node
                curve_id = components.setdefault(node, {}).get(component)
                if curve_id is None:  # a component the kept node lacks
                    donor = sources[0]["channels"][key]
                    curve_id = donor["id"]
                    wire(curve_id, node, component)
                    components[node][component] = curve_id
                    cls._declare_component(
                        records[node], records.get(donor["node"]), component, hlen
                    )
                curves = [take["channels"][key]["curve"] for take in sources]
                times, values, *runs, seams = FbxFile._union_curves(curves)
                report["channels"] += 1
                report["keys"] += len(times)
                report["seams"] += seams
                if times:
                    first = times[0] if first is None else min(first, times[0])
                    last = times[-1] if last is None else max(last, times[-1])
                stored = next(
                    (
                        t["channels"][key]["curve"]
                        for t in sources
                        if t["channels"][key]["id"] == curve_id
                    ),
                    None,
                )
                unchanged = stored is not None and (
                    stored.times,
                    stored.values,
                    stored.flags,
                    stored.data,
                    [
                        b - a
                        for a, b in zip(stored.starts, stored.starts[1:] + [len(times)])
                    ],
                ) == (times, values, *runs)
                if not unchanged:
                    cls._write_curve(records[curve_id], times, values, *runs, hlen)

            # The union's span: every merged stack's declared times, every key.
            span = [
                t for take in chosen for t in cls._stack_times(records[take["stack"]])
            ]
            span += [t for t in (first, last) if t is not None]
            if span:
                lo, hi = min(span), max(span)
                cls._set_times(
                    records[kept["stack"]],
                    {
                        b"LocalStart": lo,
                        b"LocalStop": hi,
                        b"ReferenceStart": lo,
                        b"ReferenceStop": hi,
                    },
                    hlen,
                )

            # A merged take's sounds play on in the kept one, at the times
            # they state on the file's one timeline.
            audio = {uid for uid, r in records.items() if r.name == b"AudioLayer"}
            merged = {take["stack"] for take in chosen if take is not kept}
            for link in [cls._scalars(row) for row in connections.children]:
                if len(link) >= 3 and link[1] in audio and link[2] in merged:
                    wire(link[1], kept["stack"])

            stacks = {
                take["stack"]: take["name"]
                for take in model["takes"]
                if take is not kept and take["name"] not in parked
            }
            dropped = cls._drop_stacks(sections, stacks) if stacks else {}
            cls._rename_take(
                sections, records[kept["stack"]], kept["name"], final, span, hlen
            )
            for layer in kept["layers"]:  # a layer named after its take (Blender)
                if layer in records:
                    cls._rename_object(
                        records[layer], kept["name"], final, b"AnimLayer"
                    )

            report.update(
                take=final,
                takes=[take["name"] for take in chosen],
                dropped=[
                    t["name"]
                    for t in model["takes"]
                    if t not in chosen and t["name"] not in parked
                ],
                objects=dropped.get("objects", {}),
                connections=dropped.get("connections", 0),
            )
            target = dst or src
            report["path"] = target
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return report

    #: Model classes that draw nothing and bind nothing by themselves -- a
    #: group or locator (``Null``), a joint (``LimbNode``, and the older
    #: ``Limb`` / ``Root``) and a curve (``Line`` is how Maya writes a NURBS
    #: curve). Only these may go: a mesh, a camera, a light -- or a class this
    #: writer does not know -- is content, and keeps every ancestor holding it.
    INERT_MODEL_CLASSES = (
        b"Null",
        b"LimbNode",
        b"Limb",
        b"Root",
        b"Line",
        b"NurbsCurve",
    )
    #: What a removed Model takes with it once every one of their owners has
    #: gone: its attribute, its curve geometry with that geometry's deformers,
    #: and the animation driving any of them. No other object type is ever
    #: removed, and a Model wired to one is kept.
    OWNED_OBJECTS = (
        b"NodeAttribute",
        b"Geometry",
        b"Deformer",
        b"AnimationCurveNode",
        b"AnimationCurve",
    )

    @classmethod
    def drop_apparatus(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        section: Mapping[str, str],
        separator: str = "|",
    ) -> Dict[str, Any]:
        """Remove the rig apparatus *section* names, and everything only it owns.

        The consumer half of :class:`~pythontk.RigMachinery`, run on the file
        instead of on a scene: *section* is what the producer's census named
        (``RigMachinery.classify``, made unambiguous), matched against the
        Models by leaf name, and :meth:`RigMachinery.select` decides with THIS
        file's own facts as the net -- a named node whose subtree holds a mesh
        or other content, an influence of a skin that survives, a carrier of
        in-band data (a scene record, a curve proxy) or an object this writer
        does not own is refused, by name. Each Model that goes takes its whole
        subtree, its attribute, its curve geometry and that geometry's
        deformers, and every animation curve node and curve only it drove;
        every connection naming a removed object, its bind-pose entries (and
        a bind pose they leave empty) and the removed objects' ``Definitions``
        counts go with it. Everything else is copied byte for byte.

        Why it exists: a carrier ships every node of a scene, so a baked rig
        arrives twice -- its motion on the joints, and the controls, IK and
        helper groups that used to make it, each still animated. FBX2glTF bakes
        every node at every frame, so they cost conversion time as well as
        bytes. Measured on a production assembly: ~600 of ~2480 nodes, and half
        its animation data, drove nothing a skin references and held no mesh.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            section: ``{producer path: kind}`` -- the apparatus, as
                ``RigMachinery.classify`` / ``unambiguous`` returned it.
            separator: The hierarchy separator of *section*'s paths.

        Returns:
            ``{"models", "kinds", "refused", "objects", "connections"}`` -- how
            many Models were removed, ``{kind: count}`` over them, the named
            nodes kept (sorted), ``{record name: count}`` of every object
            removed (Models included) and how many connections went. When
            nothing qualifies the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        from pythontk.core_utils.engines.rig_graph.rig_machinery import (
            RigMachinery,
        )

        report: Dict[str, Any] = {
            "models": 0,
            "kinds": {},
            "refused": [],
            "objects": {},
            "connections": 0,
        }
        if not section:
            return report
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None:
                return report
            connections = sections.get(b"Connections")
            graph = cls._model_graph(objects, connections)
            doomed, refused = RigMachinery.select(
                section,
                cls._families(graph, section, separator),
                protected=cls._load_bearing(graph, section, separator),
                separator=separator,
            )
            names = graph["names"]
            children = graph["children"]
            skinned = cls._skinned(graph)
            dropped = {oid for oid, name in names.items() if name in doomed}
            # A Model only goes with its whole subtree -- one that left a
            # survivor behind would re-root it at the scene origin -- and an
            # influence only with every Model its skin deforms, or that skin's
            # cluster would dangle. What stays re-checks its own parent on the
            # next pass.
            kept = set()
            while True:
                keep = {
                    oid
                    for oid in dropped
                    if any(child not in dropped for child in children.get(oid, ()))
                    or any(
                        not graph["owners"].get(g, set()) <= dropped
                        for g in skinned.get(oid, ())
                    )
                }
                if not keep:
                    break
                dropped -= keep
                kept |= keep
            report["refused"] = sorted(set(refused) | {names[oid] for oid in kept})
            if not dropped:
                return report

            removed = cls._owned_closure(graph, dropped)
            before = len(connections.children) if connections is not None else 0
            # A bind pose whose every member went describes nothing, and
            # Maya's importer, handed one, binds the skins that stayed at the
            # wrong pose: 6 of 7 production wire looms 97-327 cm off, exact
            # once the 7 emptied poses were gone.
            counts = cls._remove_objects(
                sections,
                graph,
                removed,
                cls._header_fmt(version >= 7500)[1],
                also=lambda record: record.name == b"Pose"
                and cls._drop_pose_nodes(record, removed),
            )
            if connections is not None:
                report["connections"] = before - len(connections.children)

            report["models"] = len(dropped)
            report["kinds"] = RigMachinery.tally(
                {oid: doomed[names[oid]] for oid in dropped}
            )
            report["objects"] = {k.decode(): v for k, v in counts.items()}
            target = dst or src
            part = cls._write_part(target, version, roots, footer_id, magic)
        cls._promote(part, target)
        return report

    @classmethod
    def _model_graph(
        cls, objects: _Record, connections: Optional[_Record]
    ) -> Dict[str, Any]:
        """The file's object table and Model hierarchy, as plain lookups.

        ``kinds`` (id -> record name), ``classes`` (id -> the object's class,
        ``b"Mesh"`` / ``b"Cluster"`` ...), ``id_of`` (record identity -> id),
        ``names`` / ``records`` for Models, ``parent`` / ``children`` of the
        Model hierarchy, ``owners`` (id -> every object it is wired UNDER),
        ``links`` (every connection as ``(child, parent)``) and ``rows`` (each
        connection record with its decoded head).
        """
        kinds: Dict[int, bytes] = {}
        classes: Dict[int, bytes] = {}
        id_of: Dict[int, int] = {}
        names: Dict[int, str] = {}
        records: Dict[int, _Record] = {}
        for record in objects.children:
            head = cls._scalars(record)
            if not head or not isinstance(head[0], int):
                continue
            oid = head[0]
            kinds[oid] = record.name
            id_of[id(record)] = oid
            if len(head) > 2 and isinstance(head[2], bytes):
                classes[oid] = head[2]
            if record.name == b"Model":
                label = head[1] if len(head) > 1 and isinstance(head[1], bytes) else b""
                names[oid] = FbxFile.display_name(label) or ""
                records[oid] = record
        rows = [
            (record, cls._scalars(record))
            for record in (connections.children if connections else [])
        ]
        links: List[Tuple[int, int]] = []
        parent: Dict[int, int] = {}
        children: Dict[int, List[int]] = {}
        owners: Dict[int, set] = {}
        for _record, row in rows:
            if (
                len(row) < 3
                or not isinstance(row[1], int)
                or not isinstance(row[2], int)
            ):
                continue
            links.append((row[1], row[2]))
            owners.setdefault(row[1], set()).add(row[2])
            if row[1] in names and row[2] in names:
                parent[row[1]] = row[2]
                children.setdefault(row[2], []).append(row[1])
        return {
            "kinds": kinds,
            "classes": classes,
            "id_of": id_of,
            "names": names,
            "records": records,
            "parent": parent,
            "children": children,
            "owners": owners,
            "links": links,
            "rows": rows,
        }

    @staticmethod
    def _skinned(graph: Dict[str, Any]) -> Dict[int, List[int]]:
        """``{influence Model: [geometry its skins deform]}``.

        A skin binds through its sub-deformers: each ``Cluster`` is wired
        under its ``Skin``, the Skin under the geometry it deforms, and the
        influence Model under the Cluster.
        """
        kinds, classes, owners = graph["kinds"], graph["classes"], graph["owners"]
        skinned: Dict[int, List[int]] = {}
        for child, parent in graph["links"]:
            if child not in graph["names"] or classes.get(parent) != b"Cluster":
                continue
            for skin in owners.get(parent, ()):
                if kinds.get(skin) == b"Deformer":
                    skinned.setdefault(child, []).extend(owners.get(skin, ()))
        return skinned

    @staticmethod
    def _families(
        graph: Dict[str, Any], section: Mapping[str, str], separator: str
    ) -> Dict[str, List[str]]:
        """``{name: [that Model and its descendants' names]}`` for every Model
        *section* could name -- the ``subtrees`` :meth:`RigMachinery.select`
        judges. A name several Models share collects all their subtrees, so a
        refusal of one is a refusal of the name."""
        leaves = {str(path).rsplit(separator, 1)[-1] for path in section}
        names, children = graph["names"], graph["children"]
        families: Dict[str, List[str]] = {}
        for oid, name in names.items():
            if name not in leaves and name.rsplit(".", 1)[0] not in leaves:
                continue
            family = families.setdefault(name, [])
            stack = [oid]
            while stack:
                node = stack.pop()
                family.append(names[node])
                stack.extend(children.get(node, ()))
        return families

    @classmethod
    def _load_bearing(
        cls, graph: Dict[str, Any], section: Mapping[str, str], separator: str
    ) -> set:
        """The Model names this file says must survive, whatever *section* says.

        Content (a Model class outside :attr:`INERT_MODEL_CLASSES`); every
        influence of a skin that stays -- one deforming content geometry, or a
        curve whose own Model is not being dropped (its sub-deformer would
        dangle); a carrier of in-band data (a scene-record channel), whose loss would silently cost the deliverable its
        records; and a Model wired to an object this writer does not own.
        """
        from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords

        kinds, classes, names = graph["kinds"], graph["classes"], graph["names"]
        owners = graph["owners"]
        leaves = {str(path).rsplit(separator, 1)[-1] for path in section}
        channels = {spec.key.encode("utf-8") for spec in SceneRecords.all()}
        partners = set(cls.OWNED_OBJECTS) | {b"Model"}

        protected = set()
        for oid, name in names.items():
            if classes.get(oid, b"") not in cls.INERT_MODEL_CLASSES:
                protected.add(name)
            elif cls._user_properties(graph["records"][oid]) & channels:
                protected.add(name)
        for child, parent in graph["links"]:
            for mine, other in ((child, parent), (parent, child)):
                if mine in names and other and kinds.get(other) not in partners:
                    protected.add(names[mine])

        def survives(geometry: int) -> bool:
            if classes.get(geometry) not in cls.INERT_MODEL_CLASSES:
                return True  # a mesh (or anything but a curve) is content
            return any(
                names[model] not in leaves
                for model in owners.get(geometry, ())
                if model in names
            )

        for influence, geometry in cls._skinned(graph).items():
            if any(survives(g) for g in geometry):
                protected.add(names[influence])
        return protected

    @classmethod
    def _owned_closure(cls, graph: Dict[str, Any], models: set) -> set:
        """*models* plus every object only they (and what goes with them) own.

        Ownership follows the wiring UP: an attribute, geometry or curve node
        is owned by the object it is connected under, a deformer by its
        geometry, a curve by its curve node. A curve node's animation layer is
        not an owner -- it holds curve nodes of every object -- so a curve node
        goes once everything it animates has.
        """
        kinds = graph["kinds"]
        owners: Dict[int, set] = {}
        for child, parent in graph["links"]:
            if not parent or kinds.get(child) not in cls.OWNED_OBJECTS:
                continue
            if kinds.get(parent) == b"AnimationLayer":
                continue
            owners.setdefault(child, set()).add(parent)
        removed = set(models)
        grew = True
        while grew:
            grew = False
            for oid, parents in owners.items():
                if oid not in removed and parents <= removed:
                    removed.add(oid)
                    grew = True
        return removed

    @classmethod
    def _user_properties(cls, record: _Record) -> set:
        """The names of *record*'s user-flagged ``Properties70`` entries."""
        found = set()
        for child in record.children:
            if child.name != b"Properties70":
                continue
            for prop in child.children:
                head = cls._scalars(prop)
                if len(head) >= 4 and isinstance(head[3], bytes) and b"U" in head[3]:
                    found.add(head[0])
        return found

    @classmethod
    def _drop_pose_nodes(cls, pose: _Record, removed: set) -> bool:
        """Remove *pose*'s entries for *removed* nodes and recount it; True
        when that took every entry it had (a pose already empty is not this
        drop's to remove)."""
        entries = [child for child in pose.children if child.name == b"PoseNode"]
        gone = []
        for entry in entries:
            for child in entry.children:
                if child.name != b"Node":
                    continue
                head = cls._scalars(child)
                if head and head[0] in removed:
                    gone.append(entry)
                break
        if not gone:
            return False
        pose.children = [child for child in pose.children if child not in gone]
        cls._shift_count(pose, -len(gone), b"NbPoseNodes")
        return len(gone) == len(entries)

    @classmethod
    def rewrite(cls, src: str, dst: str) -> None:
        """Re-serialize *src* to *dst* unchanged -- the writer's own round trip.

        With nothing replaced every offset lands where it was, so the output
        is byte-identical to the input; that is the invariant a test pins,
        and what makes any later difference attributable to the edit alone.
        """
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            with open(dst, "wb") as out:
                cls._write(out, version, roots, footer_id, magic)

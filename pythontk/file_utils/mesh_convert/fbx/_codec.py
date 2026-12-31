# !/usr/bin/python
# coding=utf-8
"""The binary FBX container: its records parsed, measured and written, and the
helpers every job of :class:`FbxMedia` edits it through.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import zlib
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

from pythontk.core_utils.engines.scene_export.record_ids import RecordIds
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.file_dependencies import FileDependencies
from pythontk.file_utils.mesh_convert.fbx_file import FBX_MAGIC, FbxFile

#: The public module's log name: every part logs under it, as the one module did.
LOG_NAME = "pythontk.file_utils.mesh_convert.fbx_media"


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
            prop = (
                row[3].decode("utf-8", "replace")
                if len(row) > 3 and isinstance(row[3], bytes)
                else ""
            )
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
                    self._curves.setdefault(
                        (owner[node], target, prop, component), curve
                    )
        self._taken = media._taken_ids(roots, self._objects)

    def _add(
        self, kind: bytes, label: str, key: str, children: Sequence["_Record"] = ()
    ) -> int:
        media, s = self._media, self._media._pack_string
        uid = media._media_id(f"{kind.decode()}:{key}", self._taken)
        text = label.encode("utf-8") + b"\x00\x01" + kind.replace(b"Animation", b"Anim")
        record = media._new_record(
            kind, [media._pack_long(uid), s(text), s(b"")], children, self._hlen
        )
        # The FBX SDK reads a layer as a block even when it is empty: one
        # with no closing NULL drops the file's every take (measured in
        # an engine's importer, 2026-12-06; a DCC's writer special-cases it too).
        record.tail = record.tail or b"\0" * (self._hlen + 1)
        return self.adopt(kind, uid, record)

    def adopt(self, kind: bytes, uid: int, record: "_Record") -> int:
        """Take *record*, an object of *kind* built elsewhere, into the file as
        *uid*; counted with what :meth:`close` declares."""
        self._taken.add(uid)
        self._objects.children.append(record)
        self.records[uid] = record
        self._added[kind] = self._added.get(kind, 0) + 1
        return uid

    def _wire(self, child: int, parent: int, prop: Optional[str] = None) -> None:
        self._connections.children.append(
            self._media._connection(child, parent, prop, self._hlen)
        )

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

    def find(
        self, take: str, model: int, prop: str, component: str
    ) -> Optional["_Record"]:
        """The curve of *model*'s *prop* ``component`` in *take*; ``None`` when
        its base layer has none."""
        layers = self._layers.get(self.stacks.get(take, 0)) or (0,)
        return self.records.get(
            self._curves.get((layers[0], model, prop, component), 0)
        )

    def of(self, prop: str) -> Iterator[Tuple[int, "_Record"]]:
        """``(model, curve)`` of every curve of a *prop*, in any layer of any take."""
        for (_layer, model, held, _component), curve in self._curves.items():
            if held == prop:
                yield model, self.records[curve]

    def curve(
        self,
        take: str,
        model: int,
        prop: str,
        component: str,
        label: str,
        rest: Mapping[str, float],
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
        rows = [
            media._new_record(b"P", [s(c.encode()), *number, real(v)], (), hlen)
            for c, v in rest.items()
        ]
        key = f"{take}:{model}:{prop}"
        node = self._add(
            b"AnimationCurveNode",
            label,
            key,
            [media._new_record(b"Properties70", (), rows, hlen)],
        )
        default = media._new_record(b"Default", [real(rest[component])], (), hlen)
        version = media._new_record(b"KeyVer", [media._pack_int(4009)], (), hlen)
        curve = self._add(
            b"AnimationCurve", "", f"{key}:{component}", [default, version]
        )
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

    _FOOTER_TAIL = 4 + 4 + 120 + 16  # zeros, version, zeros, magic

    #: The oldest version read: FBX 2011's. One before it (an exporter's "FBX
    #: 2010" writes 6.1) names its objects where a newer one numbers them, keeps
    #: their channels in its takes, and ends in another footer.
    _OLDEST = 7000

    #: The sounds an animation take owns, owner first: a stack holds audio
    #: layers, a layer the clips playing on it.
    SOUND_CHAIN = (b"AnimationStack", b"AudioLayer", b"Audio")

    #: The ``Properties70`` rows naming a ``Video``'s file (an ``Audio``'s too).
    _VIDEO_ROWS = (b"Path", b"RelPath")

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
    def _is_read(cls, buf) -> bool:
        """Whether *buf* starts as a binary FBX of a version read here."""
        head = bytes(buf[: len(FBX_MAGIC) + 4])
        if len(head) < len(FBX_MAGIC) + 4 or not head.startswith(FBX_MAGIC):
            return False
        return struct.unpack_from("<I", head, len(FBX_MAGIC))[0] >= cls._OLDEST

    @classmethod
    def _load(cls, buf) -> Tuple[int, List[_Record], bytes, bytes]:
        """``(version, roots, footer_id, footer_magic)`` of a binary FBX buffer.

        Raises:
            ValueError: Not a binary FBX, one of FBX 2010 or older, a
                truncated or corrupt one, or a footer this writer cannot
                re-emit faithfully (the caller then leaves the file alone).
        """
        if bytes(buf[: len(FBX_MAGIC)]) != FBX_MAGIC:
            raise ValueError("not a binary FBX")
        if not cls._is_read(buf):
            raise ValueError("a file of FBX 2010 or older; write it as FBX 2011 or newer")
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
            raise ValueError("unrecognized FBX footer")
        tail = footer[-cls._FOOTER_TAIL :]
        stated = struct.unpack_from("<I", tail, 4)[0]
        if tail[:4] != b"\0" * 4 or stated != version or tail[8:128] != b"\0" * 120:
            raise ValueError("unrecognized FBX footer")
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
            if (
                len(head) >= 5
                and head[0] in cls._VIDEO_ROWS
                and isinstance(head[4], bytes)
            ):
                rows[head[0]] = row
        return rows

    @classmethod
    def _audio_path(cls, audio: _Record) -> str:
        """The source file an ``Audio`` record locates, as it names it: its
        ``Path``, else its ``RelPath``; ``""`` when it names none. It tells
        which clips share one sound; the name a reader binds the file by is
        :meth:`_audio_name`."""
        rows = cls._audio_rows(audio)
        texts = [
            cls._scalars(rows[key])[4].decode("utf-8", "replace")
            for key in cls._VIDEO_ROWS
            if key in rows
        ]
        return next((text for text in texts if text), "")

    @classmethod
    def _audio_name(cls, audio: _Record) -> str:
        """The name a reader binds an ``Audio`` record's file by (the format
        guide): its ``RelPath``'s last segment; ``""`` when it names none."""
        row = cls._audio_rows(audio).get(b"RelPath")
        path = "" if row is None else cls._scalars(row)[4].decode("utf-8", "replace")
        return FileDependencies.file_name(path)

    @staticmethod
    def _field_file(record: _Record, field: bytes) -> str:
        """The file name *record*'s *field* names, folder-less; ``""`` when
        it names none."""
        path = ""
        for child in record.children:
            if child.name == field and len(child.props) > 5:
                path = bytes(child.props[5:]).decode("utf-8", "replace")
        return FileDependencies.file_name(path)

    @classmethod
    def _video_file(cls, video: _Record) -> str:
        """The source file a ``Video`` record's ``Filename`` locates,
        folder-less; ``""`` when it names none. It tells which Videos share
        one file; the name a reader binds the file by is :meth:`_video_name`."""
        return cls._field_file(video, b"Filename")

    @classmethod
    def _video_name(cls, video: _Record) -> str:
        """The name a reader binds a ``Video`` record's file by (the format
        guide): its ``RelativeFilename``'s last segment; ``""`` when it names
        none."""
        return cls._field_file(video, b"RelativeFilename")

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
    def _pack_double(value: float) -> bytes:
        return b"D" + struct.pack("<d", value)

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

    @staticmethod
    def _named(entry: Any) -> Tuple[str, str]:
        """``(file name, path)`` -- one entry of the files embedded as media: a
        path goes in under its own file name, a ``(name, path)`` pair under
        *name*."""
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
        the materials reader (``MeshConvert._carried_record``) and an engine's
        importer take carriers alone. One wired under another Model is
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
                    parents[row[1]] = names[row[2]] or str(
                        row[2]
                    )  # unnamed: still a parent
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

    @classmethod
    def _record_ids(cls, graph: Mapping[str, Any]) -> Tuple[List[int], RecordIds]:
        """The ids of the Models of *graph* (:meth:`_model_graph`), in file order, and
        those Models as a record points at them, by the same order."""
        uids = list(graph["records"])
        at = {uid: index for index, uid in enumerate(uids)}

        def held(model: _Record) -> Optional[str]:
            block = cls._find_properties(model)
            for head in map(cls._scalars, block.children if block is not None else ()):
                if len(head) >= 5 and head[0] == RecordIds.KEY.encode() and isinstance(head[4], bytes):
                    return head[4].decode("utf-8", "replace")
            return None

        return uids, RecordIds.of_tree(
            (graph["names"][uid], at.get(graph["parent"].get(uid)), held(model), graph["classes"].get(uid) == b"LimbNode")
            for uid, model in graph["records"].items()
        )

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

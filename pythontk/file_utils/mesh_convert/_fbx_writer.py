# !/usr/bin/python
# coding=utf-8
"""Zero-dependency binary-FBX writer: the encoding half of :class:`FbxFile`.

:class:`FbxFile` reads Kaydara's binary container; this writes one. A document
is a tree of :class:`FbxNode` records -- a name, typed properties, children --
serialized in the 7.4 layout (32-bit record offsets), which every importer the
ecosystem feeds reads: the DCCs' importers, an engine's, FBX2glTF.

Typing is explicit where Python's is ambiguous. A bare ``bool`` is ``C``, an
``int`` is ``I`` (``L`` past 32 bits), a ``float`` ``D``, a ``str`` ``S`` and
``bytes`` ``R``; everything else is spelled through a constructor
(:meth:`FbxWriter.i64`, :meth:`FbxWriter.array` ...). Object ids are 64-bit by
format, so they are always spelled :meth:`FbxWriter.i64`, even when small.

The fixed header and footer bytes (``FileId``, ``CreationTime``, the footer id
and magic) are copied from a Blender 5.1 export (measured 2026-10-09), a set
Maya's importer reads without complaint.
"""

import struct
import sys
import zlib
from array import array
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pythontk.file_utils.mesh_convert.fbx_file import FBX_MAGIC, FbxFile

#: The record layout written: 7.4, 32-bit offsets (7.5 widened them to 64).
FBX_VERSION = 7400

#: FBX time units per second (``FbxTime``'s tick rate): the reader's, so the
#: two never disagree.
FBX_TICKS_PER_SECOND = FbxFile.TICKS_PER_SECOND

#: The 13-byte null record that closes a nested list (and the top level).
_SENTINEL = b"\x00" * 13
_FILE_ID = bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1")
_CREATION_TIME = "1970-01-01 10:00:00:000"
_FOOT_ID = bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e")
_FOOT_MAGIC = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
#: Records that close with a null record even when they hold no children --
#: the readers this targets expect it of an animation stack and layer.
_ALWAYS_SENTINEL = frozenset({"AnimationStack", "AnimationLayer"})
#: Arrays at least this many bytes long are zlib-compressed (encoding 1).
_COMPRESS_MIN = 128

#: The rate of a file whose maker names none: both Maya and Blender default to it.
_DEFAULT_FPS = 24.0
#: How a key's span runs, and what its sides state (``FbxAnimCurveDef``).
_KEY_CONSTANT, _KEY_LINEAR = 0x02, 0x04
#: One key's slopes and packed weights where nothing eases: a handle of a third of its span.
_KEY_DATA = (0.0, 0.0, struct.unpack("<f", struct.pack("<HH", 3333, 3333))[0], 0.0)

_SCALAR_FORMATS = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}
#: FBX array type -> :mod:`array` typecode of the same width.
_ARRAY_TYPECODES = {"f": "f", "d": "d", "l": "q", "i": "i", "b": "b"}


class _Typed(object):
    """One property value with its FBX type code fixed."""

    __slots__ = ("code", "value")

    def __init__(self, code: str, value: Any):
        self.code = code
        self.value = value


class FbxNode(object):
    """One record: ``name``, its properties, and its child records.

    Example:
        >>> geo = FbxNode("Geometry", FbxWriter.i64(1), "Cube\\x00\\x01Geometry")
        >>> geo.add("Vertices", FbxWriter.array("d", [0.0, 0.0, 0.0]))
    """

    __slots__ = ("name", "props", "children")

    def __init__(self, name: str, *props: Any):
        self.name = name
        self.props = list(props)
        self.children: List["FbxNode"] = []

    def add(self, name: str, *props: Any) -> "FbxNode":
        """Append a child record and return it."""
        node = FbxNode(name, *props)
        self.children.append(node)
        return node

    def p(self, name: str, kind: str, label: str, flags: str, *values: Any) -> None:
        """Append one ``P`` entry -- the shape of every ``Properties70`` row."""
        self.add("P", name, kind, label, flags, *values)


class FbxWriter(object):
    """Serialize :class:`FbxNode` trees as binary FBX 7.4.

    Example:
        >>> root = FbxNode("Objects")
        >>> FbxWriter.write("out.fbx", FbxWriter.header_records("me") + [root])
    """

    VERSION = FBX_VERSION
    TICKS_PER_SECOND = FBX_TICKS_PER_SECOND
    #: The width, in the file's units, of an orthographic view whose
    #: ``OrthoZoom`` is 1: the FBX SDK's.
    ZOOM_WIDTH = 30.0

    # ------------------------------------------------------------ typed values
    @staticmethod
    def i64(value: int) -> _Typed:
        """*value* as ``L`` -- object ids, ``KTime``."""
        return _Typed("L", int(value))

    @staticmethod
    def i32(value: int) -> _Typed:
        """*value* as ``I``."""
        return _Typed("I", int(value))

    @staticmethod
    def i16(value: int) -> _Typed:
        """*value* as ``Y``."""
        return _Typed("Y", int(value))

    @staticmethod
    def f32(value: float) -> _Typed:
        """*value* as ``F``."""
        return _Typed("F", float(value))

    @staticmethod
    def raw(value: bytes) -> _Typed:
        """*value* as ``R`` (raw bytes)."""
        return _Typed("R", bytes(value))

    @staticmethod
    def array(code: str, values: Sequence[Any]) -> _Typed:
        """*values* as an FBX array of type *code* (``f d l i b``).

        Raises:
            ValueError: *code* is not an FBX array type.
        """
        if code not in _ARRAY_TYPECODES:
            raise ValueError(f"Not an FBX array type: {code!r}")
        return _Typed(code, values)

    # ------------------------------------------------------------ document
    @classmethod
    def header_records(cls, creator: str) -> List[FbxNode]:
        """The records every FBX file opens with, ahead of ``GlobalSettings``."""
        ext = FbxNode("FBXHeaderExtension")
        ext.add("FBXHeaderVersion", 1003)
        ext.add("FBXVersion", cls.VERSION)
        ext.add("EncryptionType", 0)
        stamp = ext.add("CreationTimeStamp")
        for key, value in (
            ("Version", 1000),
            ("Year", 1970),
            ("Month", 1),
            ("Day", 1),
            ("Hour", 10),
            ("Minute", 0),
            ("Second", 0),
            ("Millisecond", 0),
        ):
            stamp.add(key, value)
        ext.add("Creator", creator)
        info = ext.add("SceneInfo", "GlobalInfo\x00\x01SceneInfo", "UserData")
        info.add("Type", "UserData")
        info.add("Version", 100)
        info.add("Properties70").p("Original|ApplicationName", "KString", "", "", creator)
        return [
            ext,
            FbxNode("FileId", cls.raw(_FILE_ID)),
            FbxNode("CreationTime", _CREATION_TIME),
            FbxNode("Creator", creator),
        ]

    @classmethod
    def encode(cls, records: Sequence[FbxNode]) -> bytes:
        """The complete file for top-level *records*.

        Raises:
            ValueError: The document outgrows the 7.4 layout's 32-bit offsets.
        """
        buf = bytearray(FBX_MAGIC)
        buf += struct.pack("<I", cls.VERSION)
        for i, record in enumerate(records):
            cls._write_record(buf, record, i == len(records) - 1)
        buf += _SENTINEL
        buf += _FOOT_ID
        buf += b"\x00" * 4
        pad = (16 - len(buf) % 16) or 16
        buf += b"\x00" * pad
        buf += struct.pack("<I", cls.VERSION)
        buf += b"\x00" * 120
        buf += _FOOT_MAGIC
        return bytes(buf)

    @classmethod
    def write(cls, path: str, records: Sequence[FbxNode]) -> str:
        """Encode *records* to *path* atomically.

        A reader sees the previous file or the complete new one, never a
        half-written FBX that would import as a truncated scene; a failed
        write leaves no partial file behind (:meth:`FileUtils.atomic_write`).

        Parameters:
            path: The FBX to produce or replace; its directory must exist.
            records: The top-level records, header first.

        Returns:
            *path*.

        Raises:
            ValueError: The document outgrows the 7.4 layout's 32-bit offsets.
            OSError: The file could not be written or promoted -- *path*
                unchanged.
        """
        from pythontk.file_utils._file_utils import FileUtils

        data = cls.encode(records)
        return FileUtils.atomic_write(path, lambda part: Path(part).write_bytes(data))

    # ------------------------------------------------------------ encoding
    @classmethod
    def _write_record(cls, buf: bytearray, node: FbxNode, is_last: bool) -> None:
        start = len(buf)
        buf += b"\x00" * 12  # end offset, property count, property bytes
        name = node.name.encode("ascii")
        buf.append(len(name))
        buf += name
        props_start = len(buf)
        for value in node.props:
            cls._write_property(buf, cls._typed(value))
        props_len = len(buf) - props_start
        if node.children:
            for i, child in enumerate(node.children):
                cls._write_record(buf, child, i == len(node.children) - 1)
            buf += _SENTINEL
        elif (not node.props and not is_last) or node.name in _ALWAYS_SENTINEL:
            buf += _SENTINEL
        if len(buf) > 0xFFFFFFFF:
            raise ValueError("FBX document exceeds the 7.4 layout's 4 GB limit.")
        struct.pack_into("<III", buf, start, len(buf), len(node.props), props_len)

    @staticmethod
    def _typed(value: Any) -> _Typed:
        if isinstance(value, _Typed):
            return value
        if isinstance(value, bool):
            return _Typed("C", value)
        if isinstance(value, int):
            return _Typed("I" if -(2**31) <= value < 2**31 else "L", value)
        if isinstance(value, float):
            return _Typed("D", value)
        if isinstance(value, str):
            return _Typed("S", value)
        if isinstance(value, (bytes, bytearray)):
            return _Typed("R", bytes(value))
        raise TypeError(f"No FBX type for {type(value).__name__}: {value!r}")

    @staticmethod
    def _write_property(buf: bytearray, prop: _Typed) -> None:
        code, value = prop.code, prop.value
        buf += code.encode("ascii")
        if code in _SCALAR_FORMATS:
            buf += struct.pack(_SCALAR_FORMATS[code], value)
        elif code in ("S", "R"):
            data = value.encode("utf-8") if isinstance(value, str) else value
            buf += struct.pack("<I", len(data))
            buf += data
        else:
            packed = array(_ARRAY_TYPECODES[code], value)
            if sys.byteorder != "little":
                packed.byteswap()
            data = packed.tobytes()
            encoding = 0
            if len(data) >= _COMPRESS_MIN:
                data, encoding = zlib.compress(data), 1
            buf += struct.pack("<III", len(packed), encoding, len(data))
            buf += data


class FbxDocument(object):
    """A scene file under construction: its objects, how they are linked, and its takes.

    A converter adds what it read and :meth:`records` states the whole file around it.

    Example:
        >>> doc = FbxDocument(fps=24)
        >>> uid = doc.new_id()
        >>> doc.add_object(FbxNode("Model", FbxWriter.i64(uid), "Cube\\x00\\x01Model", "Null"), "Model")
        >>> doc.link(uid, 0)
        >>> FbxWriter.write("out.fbx", doc.records("a converter"))
    """

    #: ``GlobalSettings.TimeMode`` for the rates FBX names; anything else is custom.
    TIME_MODES = {
        120: 1, 100: 2, 60: 3, 50: 4, 48: 5, 30: 6, 29.97: 9, 25: 10, 24: 11, 23.976: 13, 96: 15, 72: 16, 59.94: 17,
    }  # fmt: skip
    TIME_MODE_CUSTOM = 14
    #: ``(UpAxis, its sign, FrontAxis, its sign)`` of a scene whose X is across.
    AXES = {"y": (1, 1, 2, 1), "z": (2, 1, 1, -1)}

    def __init__(self, fps: Optional[float] = None, up_axis: str = "y") -> None:
        self.fps, self.up_axis = fps, up_axis
        self._next_id = 1000000
        self.objects: List[FbxNode] = []
        self.links: List[Tuple[Any, ...]] = []
        self.counts: Dict[str, int] = {}
        #: ``(name, first second, last second)`` of each take, the current one first.
        self.takes: List[Tuple[str, float, float]] = []

    def new_id(self) -> int:
        """An object id nothing here has."""
        self._next_id += 1
        return self._next_id

    def add_object(self, record: FbxNode, kind: str) -> FbxNode:
        """Put *record* among the objects, counted as a *kind*; returns it."""
        self.objects.append(record)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return record

    def link(self, child: int, parent: int, prop: Optional[str] = None) -> None:
        """Hang *child* on *parent* (0: the scene), or on its property *prop*."""
        self.links.append((child, parent, prop))

    # ------------------------------------------------------------ animation
    def take(self, name: str, start: float, stop: float) -> int:
        """A take from second *start* to *stop*; returns its one layer's id. The
        caller adds it to :attr:`takes`, once it knows what the take spans."""
        stack_id, layer_id = self.new_id(), self.new_id()
        stack = self.add_object(
            FbxNode("AnimationStack", FbxWriter.i64(stack_id), f"{name}\x00\x01AnimStack", ""), "AnimationStack"
        )
        props = stack.add("Properties70")
        for key, seconds in (
            ("LocalStart", start),
            ("ReferenceStart", start),
            ("LocalStop", stop),
            ("ReferenceStop", stop),
        ):
            props.p(key, "KTime", "Time", "", FbxWriter.i64(round(seconds * FBX_TICKS_PER_SECOND)))
        self.add_object(
            FbxNode("AnimationLayer", FbxWriter.i64(layer_id), "BaseLayer\x00\x01AnimLayer", ""), "AnimationLayer"
        )
        self.link(layer_id, stack_id)
        return layer_id

    def key_channels(
        self, layer_id: int, owner: int, prop: str, short: str, labels: Sequence[str], times, rows, constant: bool
    ) -> int:
        """Key *owner*'s *prop*, a curve per component of *labels*, *rows* the values at
        each of *times* (seconds), stepped where *constant*, else straight between.
        Returns the key count."""
        node_id = self.new_id()
        node = self.add_object(
            FbxNode("AnimationCurveNode", FbxWriter.i64(node_id), f"{short}\x00\x01AnimCurveNode", ""),
            "AnimationCurveNode",
        )
        props = node.add("Properties70")
        for label, value in zip(labels, rows[0]):
            props.p(label, "Number", "", "A", float(value))
        self.link(node_id, layer_id)
        self.link(node_id, owner, prop)
        for axis, label in enumerate(labels):
            values = [row[axis] for row in rows]
            curve_id = self.new_id()
            curve = self.add_object(
                FbxNode("AnimationCurve", FbxWriter.i64(curve_id), "\x00\x01AnimCurve", ""), "AnimationCurve"
            )
            curve.add("Default", float(values[0]))
            curve.add("KeyVer", 4009)
            curve.add("KeyTime", FbxWriter.array("l", [round(t * FBX_TICKS_PER_SECOND) for t in times]))
            curve.add("KeyValueFloat", FbxWriter.array("f", values))
            curve.add("KeyAttrFlags", FbxWriter.array("i", [_KEY_CONSTANT if constant else _KEY_LINEAR]))
            curve.add("KeyAttrDataFloat", FbxWriter.array("f", _KEY_DATA))
            curve.add("KeyAttrRefCount", FbxWriter.array("i", [len(times)]))
            self.link(curve_id, node_id, label)
        return len(times)

    # ------------------------------------------------------------ document
    def records(self, creator: str) -> List[FbxNode]:
        """The whole file, header to takes, as :meth:`FbxWriter.write` takes it."""
        fps = self.fps or _DEFAULT_FPS
        current, start, stop = self.takes[0] if self.takes else ("", 0.0, 1.0)
        settings = FbxNode("GlobalSettings")
        settings.add("Version", 1000)
        p = settings.add("Properties70")
        up, up_sign, front, front_sign = self.AXES[self.up_axis]
        for key, value in (
            ("UpAxis", up),
            ("UpAxisSign", up_sign),
            ("FrontAxis", front),
            ("FrontAxisSign", front_sign),
            ("CoordAxis", 0),
            ("CoordAxisSign", 1),
            ("OriginalUpAxis", up),
            ("OriginalUpAxisSign", up_sign),
        ):
            p.p(key, "int", "Integer", "", value)
        p.p("UnitScaleFactor", "double", "Number", "", 1.0)
        p.p("OriginalUnitScaleFactor", "double", "Number", "", 1.0)
        p.p("AmbientColor", "ColorRGB", "Color", "", 0.0, 0.0, 0.0)
        p.p("DefaultCamera", "KString", "", "", "Producer Perspective")
        mode = next(
            (m for rate, m in self.TIME_MODES.items() if abs(rate - fps) < 1e-3),
            self.TIME_MODE_CUSTOM,
        )
        p.p("TimeMode", "enum", "", "", mode)
        p.p(
            "TimeSpanStart",
            "KTime",
            "Time",
            "",
            FbxWriter.i64(round(start * FBX_TICKS_PER_SECOND)),
        )
        p.p(
            "TimeSpanStop",
            "KTime",
            "Time",
            "",
            FbxWriter.i64(round(stop * FBX_TICKS_PER_SECOND)),
        )
        p.p("CustomFrameRate", "double", "Number", "", float(fps))

        documents = FbxNode("Documents")
        documents.add("Count", 1)
        document = documents.add(
            "Document", FbxWriter.i64(self.new_id()), "Scene", "Scene"
        )
        dp = document.add("Properties70")
        dp.p("SourceObject", "object", "", "")
        dp.p("ActiveAnimStackName", "KString", "", "", current)
        document.add("RootNode", FbxWriter.i64(0))

        definitions = FbxNode("Definitions")
        definitions.add("Version", 100)
        definitions.add("Count", 1 + sum(self.counts.values()))
        definitions.add("ObjectType", "GlobalSettings").add("Count", 1)
        for kind, count in self.counts.items():
            definitions.add("ObjectType", kind).add("Count", count)

        objects = FbxNode("Objects")
        objects.children = self.objects
        connections = FbxNode("Connections")
        for child, parent, prop in self.links:
            if prop is None:
                connections.add("C", "OO", FbxWriter.i64(child), FbxWriter.i64(parent))
            else:
                connections.add(
                    "C", "OP", FbxWriter.i64(child), FbxWriter.i64(parent), prop
                )

        takes = FbxNode("Takes")
        takes.add("Current", current)
        for name, start, stop in self.takes:
            take = takes.add("Take", name)
            take.add("FileName", f"{name}.tak")
            span = (
                FbxWriter.i64(round(start * FBX_TICKS_PER_SECOND)),
                FbxWriter.i64(round(stop * FBX_TICKS_PER_SECOND)),
            )
            take.add("LocalTime", *span)
            take.add("ReferenceTime", *span)
        return FbxWriter.header_records(creator) + [
            settings,
            documents,
            FbxNode("References"),
            definitions,
            objects,
            connections,
            takes,
        ]


__all__ = ["FbxDocument", "FbxNode", "FbxWriter", "FBX_VERSION", "FBX_TICKS_PER_SECOND"]

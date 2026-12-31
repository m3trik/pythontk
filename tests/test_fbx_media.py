# !/usr/bin/python
# coding=utf-8
"""Unit tests for :class:`pythontk.FbxMedia` -- the binary-FBX payload writer.

The fixture is a synthetic 7700 FBX built the way the SDK lays one out
(64-bit records, nested NULL sentinels, the 16-byte footer id, 16-byte
alignment padding, version echo, magic). The round-trip identity that pins
the writer here was also checked by hand against two Maya-written files
(a 21 MB rigged prop and a 366 MB production assembly): both re-serialized
byte for byte.
"""

import hashlib
import io
import json
import logging
import os
import re
import struct
import sys
import unittest
from unittest import mock

from conftest import placed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pythontk.core_utils.engines.scene_export.scene_records import (  # noqa: E402
    SceneRecords,
    Scope,
)
from pythontk.core_utils.engines.scene_export.scene_store import (  # noqa: E402
    SceneStoreBase,
)
from pythontk.file_utils.mesh_convert.fbx_file import FBX_MAGIC, FbxFile  # noqa: E402
from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia  # noqa: E402
from pythontk.file_utils.temp_artifacts import TempArtifacts  # noqa: E402

MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
FOOTER_ID = bytes(range(16))
FOOT_MAGIC = b"\xf8\x5a\x8c\x6a\xde\xf5\xd9\x7e\xec\xe9\x0c\xe3\x75\x8f\x29\x0b"


class Raw(bytes):
    """A property written with the ``R`` (raw binary) tag rather than ``S``."""


class I32(int):
    """A property written with the ``I`` (int32) tag rather than ``L``."""


class F32(float):
    """A property written with the ``F`` (float32) tag rather than ``D``."""


class Packed(bytes):
    """A property given whole, its tag with it."""


class Doubles(list):
    """An array property written with the ``d`` (float64 array) tag."""


class Ints(list):
    """An array property written with the ``i`` (int32 array) tag."""


def _prop(value) -> bytes:
    if isinstance(value, Packed):
        return bytes(value)
    if isinstance(value, Raw):
        return b"R" + struct.pack("<I", len(value)) + value
    if isinstance(value, bytes):
        return b"S" + struct.pack("<I", len(value)) + value
    if isinstance(value, bool):  # before int, which it is
        return b"C" + struct.pack("<?", value)
    if isinstance(value, I32):
        return b"I" + struct.pack("<i", value)
    if isinstance(value, int):
        return b"L" + struct.pack("<q", value)
    if isinstance(value, F32):
        return b"F" + struct.pack("<f", value)
    if isinstance(value, float):
        return b"D" + struct.pack("<d", value)
    if isinstance(value, (Doubles, Ints)):
        tag = "d" if isinstance(value, Doubles) else "i"
        data = struct.pack(f"<{len(value)}{tag}", *value)
        return tag.encode() + struct.pack("<III", len(value), 0, len(data)) + data
    raise TypeError(type(value))


def _record(name: str, props, children, offset: int) -> bytes:
    prop_bytes = b"".join(_prop(p) for p in props)
    name_bytes = name.encode("ascii")
    header_len = 24 + 1 + len(name_bytes)
    body = b""
    child_offset = offset + header_len + len(prop_bytes)
    for child in children:
        chunk = _record(child[0], child[1], child[2], child_offset)
        body += chunk
        child_offset += len(chunk)
    if children:
        body += b"\x00" * 25
    end = offset + header_len + len(prop_bytes) + len(body)
    return (
        struct.pack("<QQQB", end, len(props), len(prop_bytes), len(name_bytes))
        + name_bytes
        + prop_bytes
        + body
    )


def png_bytes(size, mode="RGB") -> bytes:
    from PIL import Image

    image = Image.new(mode, size)
    # A gradient, so a resize changes the pixels rather than the header only.
    image.putdata(
        [
            (x % 256, y % 256, (x * y) % 256)[: len(mode)] if len(mode) > 1 else x % 256
            for y in range(size[1])
            for x in range(size[0])
        ]
    )
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def jpeg_bytes(size) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", size, (200, 40, 40)).save(out, format="JPEG", quality=95)
    return out.getvalue()


def _media_records(media):
    """``(objects, connections)`` embedding *media* ``{name: bytes}``: empty
    bytes a Video with no ``Content`` value, ``Raw(b"")`` one with an empty
    one."""
    objects, connections = [], []
    for index, (name, payload) in enumerate(media.items()):
        video_id, texture_id = 5001 + index, 6001 + index
        objects.append(
            (
                "Video",
                [video_id, name.encode() + b"\x00\x01Video", b"Clip"],
                [
                    ("Type", [b"Clip"], []),
                    ("Filename", [("C:/tex/" + name).encode()], []),
                    ("RelativeFilename", [name.encode()], []),
                    ("Content", [Raw(payload)] if payload or isinstance(payload, Raw) else [], []),
                ],
            )
        )
        objects.append(
            ("Texture", [texture_id, name.encode() + b"\x00\x01Texture", b""], [])
        )
        connections.append(("C", [b"OO", video_id, texture_id], []))
    return objects, connections


def _takes_section(takes):
    """The ``Takes`` section the SDK writes for ``{name: (start, end)}``."""
    return (
        "Takes",
        [],
        [("Current", [next(iter(takes)).encode()], [])]
        + [
            (
                "Take",
                [name.encode()],
                [
                    ("FileName", [name.replace(" ", "_").encode() + b".tak"], []),
                    ("LocalTime", [start, end], []),
                    ("ReferenceTime", [start, end], []),
                ],
            )
            for name, (start, end) in takes.items()
        ],
    )


def _write_fbx(path: str, roots, footer_id: bytes = FOOTER_ID) -> str:
    body = b""
    offset = len(MAGIC) + 4
    for name, props, children in roots:
        chunk = _record(name, props, children, offset)
        body += chunk
        offset += len(chunk)
    body += b"\x00" * 25
    body += footer_id
    at = offset + 25 + 16
    pad = ((at + 15) & ~15) - at or 16
    body += (
        b"\x00" * pad
        + b"\x00" * 4
        + struct.pack("<I", 7700)
        + b"\x00" * 120
        + FOOT_MAGIC
    )
    with open(path, "wb") as handle:
        handle.write(MAGIC + struct.pack("<I", 7700) + body)
    return path


#: The ``FileId`` / ``CreationTime`` / footer id Blender's exporter writes. The
#: FBX SDK reads NOTHING from a file whose header lacks the first two
#: (measured: FBX2glTF converts it to an empty scene and exits 0), so a fixture
#: the converter has to read carries this set.
SDK_IDS = (
    b"\x28\xb3\x2a\xeb\xb6\x24\xcc\xc2\xbf\xc8\xb0\x2a\xa9\x2b\xfc\xf1",
    b"1970-01-01 10:00:00:000",
    b"\xfa\xbc\xab\x09\xd0\xc8\xd4\x66\xb1\x76\xfb\x83\x1c\xf7\x26\x7e",
)


def _scene_info(rows):
    """The ``SceneInfo`` a writer puts in ``FBXHeaderExtension``, its
    ``Properties70`` *rows* ``{name: text}`` (``KString`` each, a ``*Url`` one
    labeled ``Url``, as Maya writes them)."""
    props = [
        ("P", [key.encode(), b"KString", b"Url" if key.endswith("Url") else b"", b"", value.encode()], [])
        for key, value in rows.items()
    ]
    return (
        "SceneInfo",
        [b"GlobalInfo\x00\x01SceneInfo", b"UserData"],
        [("Type", [b"UserData"], []), ("Version", [I32(100)], []), ("Properties70", [], props)],
    )


def build_stingray_fbx(
    path: str, maps, records=None, props=None, shading=None, name="orm", scene_info=None
) -> str:
    """A quad with a Stingray PBS material the FBX SDK -- so FBX2glTF -- binds.

    *maps* ``{"color" | "roughness" | "metallic" | "emissive" | "ao" |
    "normal": (file name, image bytes)}`` embeds each image and wires it to
    ``Maya|TEX_<slot>_map`` with its ``use_<slot>_map`` on, as Maya writes a
    ``GameShader`` network; a key naming a whole slot (``"TEX_brdf_lut"``,
    ``"opacity"``) is wired to ``Maya|<slot>``. *records* ``{record key:
    payload}`` ride a ``data_export`` carrier. *props* ``{property: value}``
    adds or replaces the material's ``Maya|<property>`` rows (a tuple is a
    vector, a float a scalar); *shading* replaces the whole row list with
    ``[(property, type, values...)]`` -- a legacy model's -- and *name* is the
    material's. Beyond what :func:`build_fbx` writes, the SDK needs the
    :data:`SDK_IDS` header, a ``Definitions`` count per object type and the
    ``Texture`` / ``Video`` records' own properties: without those it finds
    the images and binds none ("could not find a image file for texture").
    *scene_info* ``{name: text}`` adds the header's ``SceneInfo`` rows (the
    document URLs a writer stamps).
    """

    def p(*values):
        return ("P", list(values), [])

    def layer_element(kind, version, name, mapping, reference, data):
        head = [
            ("Version", [I32(version)], []),
            ("Name", [name], []),
            ("MappingInformationType", [mapping], []),
            ("ReferenceInformationType", [reference], []),
        ]
        return (kind, [I32(0)], head + data)

    geometry, model, material = 2001, 2002, 2003
    corners = [-0.5, 0, 0.5, 0.5, 0, 0.5, -0.5, 0, -0.5, 0.5, 0, -0.5]
    layer = [("Version", [I32(100)], [])] + [
        ("LayerElement", [], [("Type", [kind], []), ("TypedIndex", [I32(0)], [])])
        for kind in (b"LayerElementNormal", b"LayerElementMaterial", b"LayerElementUV")
    ]
    objects = [
        (
            "Geometry",
            [geometry, b"\x00\x01Geometry", b"Mesh"],
            [
                ("Vertices", [Doubles(corners)], []),
                ("PolygonVertexIndex", [Ints([0, 1, 3, -3])], []),
                ("GeometryVersion", [I32(124)], []),
                layer_element(
                    "LayerElementNormal",
                    102,
                    b"",
                    b"ByPolygonVertex",
                    b"Direct",
                    [("Normals", [Doubles([0, 1, 0] * 4)], [])],
                ),
                layer_element(
                    "LayerElementUV",
                    101,
                    b"map1",
                    b"ByPolygonVertex",
                    b"IndexToDirect",
                    [
                        ("UV", [Doubles([0, 0, 1, 0, 0, 1, 1, 1])], []),
                        ("UVIndex", [Ints([0, 1, 3, 2])], []),
                    ],
                ),
                layer_element(
                    "LayerElementMaterial",
                    101,
                    b"",
                    b"AllSame",
                    b"IndexToDirect",
                    [("Materials", [Ints([0])], [])],
                ),
                ("Layer", [I32(0)], layer),
            ],
        ),
        (
            "Model",
            [model, b"plane\x00\x01Model", b"Mesh"],
            [
                ("Version", [I32(232)], []),
                (
                    "Properties70",
                    [],
                    [p(b"DefaultAttributeIndex", b"int", b"Integer", b"", I32(0))],
                ),
                ("Shading", [True], []),
                ("Culling", [b"CullingOff"], []),
            ],
        ),
    ]
    shader = [
        p(b"Maya", b"Compound", b"", b""),
        p(b"Maya|TypeId", b"int", b"Integer", b"", I32(1166017)),  # Stingray PBS
    ]
    slots = ["color", "metallic", "roughness"]
    slots += [s for s in maps if s not in slots and not s.startswith("TEX_") and s != "opacity"]
    for slot in slots:
        use = F32(1.0 if slot in maps else 0.0)
        shader.append(p(f"Maya|use_{slot}_map".encode(), b"float", b"", b"", use))
        shader.append(
            p(
                f"Maya|TEX_{slot}_map".encode(),
                b"Vector3D",
                b"Vector",
                b"",
                0.0,
                0.0,
                0.0,
            )
        )
    stated = {"metallic": 0.0, "roughness": 0.33, **(props or {})}
    for key, value in stated.items():
        label = f"Maya|{key}".encode()
        shader = [row for row in shader if row[1][0] != label]
        if isinstance(value, (tuple, list)):
            shader.append(p(label, b"Vector3D", b"Vector", b"", *[float(v) for v in value]))
        else:
            shader.append(p(label, b"float", b"", b"", F32(float(value))))
    model_name = b"unknown"
    if shading is not None:
        model_name, rows = shading
        shader = [
            p(key.encode(), kind.encode(), b"", b"A", *[float(v) for v in values])
            for key, kind, *values in rows
        ]
        model_name = model_name.encode()
    objects.append(
        (
            "Material",
            [material, name.encode() + b"\x00\x01Material", b""],
            [
                ("Version", [I32(102)], []),
                ("ShadingModel", [model_name], []),
                ("MultiLayer", [I32(0)], []),
                ("Properties70", [], shader),
            ],
        )
    )
    connections = [
        ("C", [b"OO", model, 0], []),
        ("C", [b"OO", geometry, model], []),
        ("C", [b"OO", material, model], []),
    ]
    for index, (slot, (name, payload)) in enumerate(maps.items()):
        video, texture = 3001 + index, 4001 + index
        stem = name.rsplit(".", 1)[0].encode()
        filename = b"C:/tex/" + name.encode()
        paths = [
            p(b"Path", b"KString", b"XRefUrl", b"", filename),
            p(b"RelPath", b"KString", b"XRefUrl", b"", name.encode()),
        ]
        objects.append(
            (
                "Video",
                [video, stem + b"\x00\x01Video", b"Clip"],
                [
                    ("Type", [b"Clip"], []),
                    ("Properties70", [], paths),
                    ("UseMipMap", [I32(0)], []),
                    ("Filename", [filename], []),
                    ("RelativeFilename", [name.encode()], []),
                    ("Content", [Raw(payload)], []),
                ],
            )
        )
        objects.append(
            (
                "Texture",
                [texture, stem + b"\x00\x01Texture", b""],
                [
                    ("Type", [b"TextureVideoClip"], []),
                    ("Version", [I32(202)], []),
                    ("TextureName", [stem + b"\x00\x01Texture"], []),
                    (
                        "Properties70",
                        [],
                        [p(b"UseMaterial", b"bool", b"", b"", I32(1))],
                    ),
                    ("Media", [stem + b"\x00\x01Video"], []),
                    ("FileName", [filename], []),
                    ("RelativeFilename", [name.encode()], []),
                    ("ModelUVTranslation", [0.0, 0.0], []),
                    ("ModelUVScaling", [1.0, 1.0], []),
                    ("Texture_Alpha_Source", [b"None"], []),
                    ("Cropping", [I32(0)] * 4, []),
                ],
            )
        )
        if shading is not None:
            prop = slot  # a legacy model's own slot name (DiffuseColor ...)
        elif slot.startswith("TEX_") or slot == "opacity":
            prop = f"Maya|{slot}"
        else:
            prop = f"Maya|TEX_{slot}_map"
        connections += [
            ("C", [b"OP", texture, material, prop.encode()], []),
            ("C", [b"OO", video, texture], []),
        ]
    if records:
        held = [
            p(key.encode(), b"KString", b"", b"U", json.dumps(value).encode())
            for key, value in records.items()
        ]
        label = b"data_export\x00\x01Model"
        objects.append(("Model", [2004, label, b"Null"], [("Properties70", [], held)]))
        connections.append(("C", [b"OO", 2004, 0], []))
    counts = {}
    for kind, _props, _children in objects:
        counts[kind] = counts.get(kind, 0) + 1
    definitions = [
        ("Version", [I32(100)], []),
        ("Count", [I32(sum(counts.values()))], []),
    ] + [
        ("ObjectType", [kind.encode()], [("Count", [I32(n)], [])])
        for kind, n in counts.items()
    ]
    file_id, created, footer_id = SDK_IDS
    header = [("FBXHeaderVersion", [I32(1003)], []), ("FBXVersion", [I32(7700)], [])]
    if scene_info:
        header.append(_scene_info(scene_info))
    roots = [
        ("FBXHeaderExtension", [], header),
        ("FileId", [Raw(file_id)], []),
        ("CreationTime", [created], []),
        ("Definitions", [], definitions),
        ("Objects", [], objects),
        ("Connections", [], connections),
    ]
    return _write_fbx(path, roots, footer_id=footer_id)


def build_instanced_fbx(path: str, instances, deformed: bool = False) -> str:
    """One ``Geometry`` under one Model per entry of *instances* -- each
    ``{property: (x, y, z)}``, its ``Properties70`` vectors -- as Maya writes
    an instanced mesh; the Models are ``WALL_A``, ``WALL_B`` ... *deformed*
    wires a ``Skin`` under the geometry."""
    geometry = 2001
    objects = [
        (
            "Geometry",
            [geometry, b"wallShape\x00\x01Geometry", b"Mesh"],
            [
                ("Vertices", [Doubles([0, 0, 0, 1, 0, 0, 0, 1, 0])], []),
                ("PolygonVertexIndex", [Ints([0, 1, -3])], []),
            ],
        )
    ]
    connections = []
    for index, props in enumerate(instances):
        model = 3001 + index
        vectors = [
            ("P", [name.encode(), b"Vector3D", b"Vector", b"", *map(float, xyz)], [])
            for name, xyz in props.items()
        ]
        label = f"WALL_{chr(65 + index)}\x00\x01Model".encode()
        objects.append(("Model", [model, label, b"Mesh"], [("Properties70", [], vectors)]))
        connections += [("C", [b"OO", model, 0], []), ("C", [b"OO", geometry, model], [])]
    if deformed:
        objects.append(("Deformer", [4001, b"skin\x00\x01Deformer", b"Skin"], []))
        connections.append(("C", [b"OO", 4001, geometry], []))
    counts = {}
    for kind, _props, _children in objects:
        counts[kind] = counts.get(kind, 0) + 1
    definitions = [
        ("Version", [I32(100)], []),
        ("Count", [I32(sum(counts.values()))], []),
    ] + [
        ("ObjectType", [kind.encode()], [("Count", [I32(n)], [])])
        for kind, n in counts.items()
    ]
    roots = [
        ("Definitions", [], definitions),
        ("Objects", [], objects),
        ("Connections", [], connections),
    ]
    return _write_fbx(path, roots)


def build_fbx(path: str, media, models: int = 1, takes=None) -> str:
    """Write a binary FBX whose ``Video`` objects embed *media* ``{name: bytes}``.

    *models* ``Model`` records are written, and *takes* -- ``{name: (start,
    end)}`` in FBX ticks -- becomes the ``Takes`` section the SDK writes.
    """
    objects = [
        ("Model", [1001 + i, f"cube{i}\x00\x01Model".encode(), b"Mesh"], [])
        for i in range(models)
    ]
    media_objects, connections = _media_records(media)
    roots = [("Objects", [], objects + media_objects), ("Connections", [], connections)]
    if takes:
        roots.append(_takes_section(takes))
    return _write_fbx(path, roots)


def _named_models(names, first=6001):
    """A ``Model`` of each of *names*, at the file's root, and their connections."""
    models = [("Model", [first + i, name.encode() + b"\x00\x01Model", b"Mesh"], []) for i, name in enumerate(names)]
    return models, [("C", [b"OO", first + i, 0], []) for i in range(len(names))]


def build_animated_fbx(path: str, takes, declared=None, media=None, channels=None, others=()) -> str:
    """An FBX shaped like a Maya take split: one stack per take in *takes*.

    Each take owns a layer, a curve node (wired to the model's translation)
    and a curve. One extra curve node + curve is SHARED between the first two
    takes' layers, so a drop must keep it while either owner survives. The
    ``Definitions`` counts match the objects. *declared* take names are
    published the way the exporters do -- each a clip of the ``animation``
    record on a ``data_export`` model, with its range -- and *channels*
    ``{record key: payload}`` ride the same carrier. *others* names further models.
    """
    objects = [("Model", [1001, b"cube0\x00\x01Model", b"Mesh"], [])]
    connections = []
    for i, name in enumerate(takes):
        stack, layer, node, curve = 100 + i, 200 + i, 300 + i, 400 + i
        objects += [
            ("AnimationStack", [stack, name.encode() + b"\x00\x01AnimStack", b""], []),
            ("AnimationLayer", [layer, b"BaseLayer\x00\x01AnimLayer", b""], []),
            ("AnimationCurveNode", [node, b"T\x00\x01AnimCurveNode", b""], []),
            ("AnimationCurve", [curve, b"\x00\x01AnimCurve", b""], []),
        ]
        connections += [
            ("C", [b"OO", layer, stack], []),
            ("C", [b"OO", node, layer], []),
            ("C", [b"OP", node, 1001, b"Lcl Translation"], []),
            ("C", [b"OP", curve, node, b"d|X"], []),
        ]
    objects += [
        ("AnimationCurveNode", [399, b"S\x00\x01AnimCurveNode", b""], []),
        ("AnimationCurve", [499, b"\x00\x01AnimCurve", b""], []),
    ]
    connections += [
        ("C", [b"OO", 399, 200], []),
        ("C", [b"OO", 399, 201], []),
        ("C", [b"OP", 499, 399, b"d|X"], []),
    ]
    held = dict(channels or {})
    if declared is not None:
        held[SceneRecords.SHOTS.key] = {
            "version": SceneRecords.SHOTS.version,
            "shots": [{"clip": n, "start": 0, "end": 10} for n in declared],
        }
    if held:
        props = [
            ("P", [k.encode(), b"KString", b"", b"U", json.dumps(v).encode()], [])
            for k, v in held.items()
        ]
        objects.append(
            (
                "Model",
                [1002, b"data_export\x00\x01Model", b"Null"],
                [("Properties70", [], props)],
            )
        )
    media_objects, media_connections = _media_records(media or {})
    models, wires = _named_models(others)
    objects += media_objects + models
    connections += media_connections + wires
    counts = {
        b"Model": 1 + bool(held) + len(models),
        b"AnimationStack": len(takes),
        b"AnimationLayer": len(takes),
        b"AnimationCurveNode": len(takes) + 1,
        b"AnimationCurve": len(takes) + 1,
    }
    definitions = (
        "Definitions",
        [],
        [("Version", [I32(100)], []), ("Count", [I32(sum(counts.values()))], [])]
        + [
            ("ObjectType", [kind], [("Count", [I32(n)], [])])
            for kind, n in counts.items()
        ],
    )
    roots = [
        definitions,
        ("Objects", [], objects),
        ("Connections", [], connections),
        _takes_section({name: (0, 46186158000) for name in takes}),
    ]
    return _write_fbx(path, roots)


#: FBX ticks per frame at the curve fixtures' 30 fps.
FRAME = 46186158000 // 30
#: ``KeyAttrFlags`` the curve fixtures spell: interpolation, tangent mode,
#: weights (the FBX SDK's ``FbxAnimCurveDef`` bits).
CONSTANT, LINEAR, CUBIC = 0x2, 0x4, 0x8
CONSTANT_NEXT, AUTO, USER, BREAK = 0x100, 0x100, 0x400, 0x800
TIME_INDEPENDENT, CLAMP, CLAMP_PROGRESSIVE = 0x2000, 0x1000, 0x4000
WEIGHTED_RIGHT, WEIGHTED_NEXT_LEFT = 0x01000000, 0x02000000


def packed_weights(right: float = 1 / 3, next_left: float = 1 / 3) -> float:
    """A key's two tangent weights as ``KeyAttrDataFloat`` stores them: two
    16-bit fractions of 9999 in one float's bits (right weight low)."""
    word = struct.pack("<HH", int(right * 9999), int(next_left * 9999))
    return struct.unpack("<f", word)[0]


def build_curve_fbx(
    path: str,
    takes,
    current=None,
    layers=None,
    base_layer=lambda take: "BaseLayer",
    user=(),
    poses=None,
    parents=None,
    axes=None,
    windows=None,
    records=None,
) -> str:
    """An FBX whose takes animate real curves, written by :class:`FbxWriter`.

    *takes* is ``{take: {channel: keys}}`` in file order. A channel is
    ``(model, property, component)``, or ``(model, property, component,
    layer)`` to key it on that layer index of the take (0, ``BaseLayer``, by
    default). Its keys are ``[(frame, value), ...]`` -- linear, as Maya writes
    a linear tangent -- or ``{"keys": [...], "flags": [...], "data": [...]}``
    spelling each key's ``KeyAttrFlags`` and four ``KeyAttrDataFloat``
    values. Every take has a stack, its layers, a curve node per (model,
    property, layer) declaring ``d|X`` / ``d|Y`` / ``d|Z``, and a curve per
    channel; each declares its key extent as its span. ``Takes/Current``
    names *current* (default: the first take); *layers* ``{take: count}``
    gives a take extra, empty layers; *base_layer* names a take's first layer
    (Maya's ``BaseLayer``; Blender names it after the take); *user* names
    the user properties (``A+U``, a DCC's custom attributes) every model
    declares -- at 0, or, as ``{prop: {model: value}}``, at each model's own. *poses* ``{model: {property: value}}`` gives a model its own
    transform properties (``Lcl Scaling``, ``RotationOrder``,
    ``PreRotation`` ...), a model no take keys among them -- the FBX SDK
    reads no model without one, so a file FBX2glTF converts poses each;
    *parents* ``{model: parent model}`` parents one under another (the root,
    by default); *axes*
    ``{property: int}`` declares the axis system (``UpAxis``, ``UpAxisSign``
    ...). 30 fps (``TimeMode`` 6). Each take declares its key extent as its
    window, unless *windows* ``{take: (first frame, last frame)}`` declares
    another (Maya's writer declares the playback range). *records* ``{key:
    payload}`` ride a ``data_export`` carrier at the root.
    """
    from pythontk.file_utils.mesh_convert._fbx_writer import FbxNode, FbxWriter

    w = FbxWriter
    uid = iter(range(10_000, 1_000_000))
    models = {}
    objects = FbxNode("Objects")
    connections = FbxNode("Connections")
    counts = {}

    def obj(kind, oid, name, cls=""):
        counts[kind] = counts.get(kind, 0) + 1
        return objects.add(kind, w.i64(oid), f"{name}\x00\x01{cls}", "")

    def link(child, parent, prop=None):
        row = ["OO" if prop is None else "OP", w.i64(child), w.i64(parent)]
        connections.add("C", *row, *([] if prop is None else [prop]))

    kinds = {"RotationOrder": "enum", "RotationActive": "bool"}
    named = [model for channels in takes.values() for model, *_rest in channels]
    for model in dict.fromkeys([*named, *(poses or {}), *(parents or {})]):
        models[model] = next(uid)
        record = obj("Model", models[model], model, "Model")
        record.props[2] = "Null"
        own = (poses or {}).get(model, {})
        if user or own:
            declared = record.add("Properties70")
            for prop, value in own.items():
                if prop in kinds:
                    declared.p(prop, kinds[prop], "", "", value)
                elif prop.startswith("Lcl "):
                    declared.p(prop, prop, "", "A", *map(float, value))
                else:
                    declared.p(prop, "Vector3D", "Vector", "", *map(float, value))
            # A name declares the property at 0; a mapping gives each model
            # its value, ``{prop: {model: value}}`` (0 for a model it skips).
            for prop in user:
                value = user[prop].get(model, 0) if isinstance(user, dict) else 0
                declared.p(prop, "Number", "", "A+U", float(value))
    if records is not None:
        models["data_export"] = next(uid)
        record = obj("Model", models["data_export"], "data_export", "Model")
        record.props[2] = "Null"
        declared = record.add("Properties70")
        declared.p("Lcl Translation", "Lcl Translation", "", "A", 1.5, 0.0, 0.0)
        for key, payload in records.items():
            declared.p(key, "KString", "", "U", json.dumps(payload))
    for model, oid in models.items():
        link(oid, models[parents[model]] if model in (parents or {}) else 0)

    spans = {}
    for take, channels in takes.items():
        stack = next(uid)
        stack_record = obj("AnimationStack", stack, take, "AnimStack")
        wanted = max(
            [(layers or {}).get(take, 1)]
            + [key[3] + 1 for key in channels if len(key) > 3]
        )
        layer_ids = []
        for index in range(wanted):
            layer_ids.append(next(uid))
            name = base_layer(take) if index == 0 else f"{take}_Layer{index}"
            obj("AnimationLayer", layer_ids[-1], name, "AnimLayer")
            link(layer_ids[-1], stack)
        nodes = {}
        first = last = None
        for key, spec in channels.items():
            model, prop, comp = key[:3]
            layer = key[3] if len(key) > 3 else 0
            if isinstance(spec, dict):
                keys, flags, data = spec["keys"], spec["flags"], spec["data"]
            else:
                keys = spec
                flags = [LINEAR | USER] * len(keys)
                data = [(0.0, 0.0, packed_weights(), 0.0)] * len(keys)
            node_key = (model, prop, layer)
            if node_key not in nodes:
                nodes[node_key] = next(uid)
                short = {"Lcl Translation": "T", "Lcl Rotation": "R"}.get(prop, "S")
                node = obj(
                    "AnimationCurveNode", nodes[node_key], short, "AnimCurveNode"
                )
                props = node.add("Properties70")
                for axis in ("d|X", "d|Y", "d|Z"):
                    props.p(axis, "Number", "", "A", 0.0)
                link(nodes[node_key], layer_ids[layer])
                link(nodes[node_key], models[model], prop)
            curve = next(uid)
            record = obj("AnimationCurve", curve, "", "AnimCurve")
            record.add("Default", 0.0)
            record.add("KeyVer", 4009)
            record.add("KeyTime", w.array("l", [round(f * FRAME) for f, _ in keys]))
            record.add("KeyValueFloat", w.array("f", [v for _, v in keys]))
            record.add("KeyAttrFlags", w.array("i", flags))
            record.add("KeyAttrDataFloat", w.array("f", [x for d in data for x in d]))
            record.add("KeyAttrRefCount", w.array("i", [1] * len(keys)))
            link(curve, nodes[node_key], comp)
            if keys:
                lo, hi = round(keys[0][0] * FRAME), round(keys[-1][0] * FRAME)
                first = lo if first is None else min(first, lo)
                last = hi if last is None else max(last, hi)
        spans[take] = (first or 0, last or 0)
        if take in (windows or {}):
            spans[take] = tuple(round(f * FRAME) for f in windows[take])
        props = stack_record.add("Properties70")
        for name, value in (
            ("LocalStart", spans[take][0]),
            ("LocalStop", spans[take][1]),
            ("ReferenceStart", spans[take][0]),
            ("ReferenceStop", spans[take][1]),
        ):
            props.p(name, "KTime", "Time", "", w.i64(value))

    settings = FbxNode("GlobalSettings")
    settings.add("Version", 1000)
    grid = settings.add("Properties70")
    for prop, value in (axes or {}).items():
        grid.p(prop, "int", "Integer", "", value)
    grid.p("TimeMode", "enum", "", "", 6)
    grid.p("CustomFrameRate", "double", "Number", "", -1.0)
    definitions = FbxNode("Definitions")
    definitions.add("Version", 100)
    definitions.add("Count", sum(counts.values()))
    for kind, count in counts.items():
        definitions.add("ObjectType", kind).add("Count", count)
    sections = FbxNode("Takes")
    if takes:
        sections.add("Current", current or next(iter(takes)))
    for take, (start, stop) in spans.items():
        entry = sections.add("Take", take)
        entry.add("FileName", take.replace(" ", "_") + ".tak")
        entry.add("LocalTime", w.i64(start), w.i64(stop))
        entry.add("ReferenceTime", w.i64(start), w.i64(stop))
    records = FbxWriter.header_records("pythontk test") + [
        settings,
        definitions,
        objects,
        connections,
        sections,
    ]
    return FbxWriter.write(path, records)


def frames(first: int, last: int, motion=lambda f: f * 0.5):
    """Per-frame keys over ``first..last`` -- a resampled take -- of *motion*."""
    return [(f, motion(f)) for f in range(first, last + 1)]


class FbxMediaTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media", policy="scoped")
        self.dir = self.temp.dir_path()
        self.big = png_bytes((512, 256))
        self.small = png_bytes((64, 64))
        self.src = build_fbx(
            os.path.join(self.dir, "asset.fbx"),
            {"wall_Base_color.png": self.big, "trim_Normal.png": self.small},
        )

    def tearDown(self):
        self.temp.cleanup()

    def _read(self, path):
        with open(path, "rb") as fh:
            return fh.read()

    def test_rewrite_is_byte_identical(self):
        out = os.path.join(self.dir, "copy.fbx")
        FbxMedia.rewrite(self.src, out)
        self.assertEqual(self._read(self.src), self._read(out))

    def test_embedded_lists_every_video_payload(self):
        rows = FbxMedia.embedded(self.src)
        self.assertEqual(
            [(r["name"], r["format"], r["size"], r["bytes"]) for r in rows],
            [
                ("wall_Base_color.png", "PNG", (512, 256), len(self.big)),
                ("trim_Normal.png", "PNG", (64, 64), len(self.small)),
            ],
        )

    def test_a_failed_write_strands_no_partial_file(self):
        """``downsize`` streams into a sibling ``.part`` and only consumes it
        on the success path's ``os.replace``.

        A raise inside ``_write`` -- disk full is the realistic case for a
        multi-hundred-MB payload -- left a partial file beside the target with
        nothing to sweep it, and allocated it raw besides. It is now a tracked
        ``TempArtifacts`` allocation, so a process that dies mid-write is
        swept by the next store on the same prefix rather than never.
        """
        from unittest import mock

        out = os.path.join(self.dir, "failed.fbx")
        with mock.patch.object(
            FbxMedia, "_write", side_effect=OSError("No space left on device")
        ):
            with self.assertRaises(OSError):
                FbxMedia.downsize(self.src, out, max_size=128)
        strays = [n for n in os.listdir(self.dir) if n.endswith(".part")]
        self.assertEqual(strays, [], f"partial file left behind: {strays}")
        self.assertFalse(os.path.exists(out), "a failed run must not leave a target")

    def test_downsize_resizes_only_images_over_the_ceiling(self):
        out = os.path.join(self.dir, "small.fbx")
        report = FbxMedia.downsize(self.src, out, max_size=128)
        self.assertEqual(report["images"], 2)
        self.assertEqual(report["resized"], 1)
        self.assertLess(report["after"], report["before"])
        rows = {r["name"]: r for r in FbxMedia.embedded(out)}
        self.assertEqual(rows["wall_Base_color.png"]["size"], (128, 64))
        self.assertEqual(rows["wall_Base_color.png"]["format"], "PNG")
        self.assertEqual(rows["trim_Normal.png"]["bytes"], len(self.small))
        # Everything but the payload survived: same objects, same wiring.
        before, after = FbxFile.load(self.src), FbxFile.load(out)
        self.assertEqual(before.objects_census(), after.objects_census())
        self.assertEqual(before.connections(), after.connections())
        self.assertLess(os.path.getsize(out), os.path.getsize(self.src))
        # The untouched source is still the file it was.
        self.assertEqual(FbxMedia.embedded(self.src)[0]["size"], (512, 256))

    def test_downsize_resamples_a_normal_map_as_one(self):
        """A map the registry names a normal map is resized in float and
        renormalized (``ImgUtils.resize_image(normal_map=True)``): this pass
        is where the pipeline's normals actually shrink, so the GLB texture
        pass after it never resamples them again."""
        from PIL import Image
        from conftest import hard_edge_normal_map, unit_length_error

        def png(image):
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue()

        normal = hard_edge_normal_map((64, 64))
        src = build_fbx(
            os.path.join(self.dir, "normals.fbx"),
            {
                "crease_Normal_OpenGL.png": png(normal),
                "crease_Base_Color.png": png(normal),
            },
        )
        out = os.path.join(self.dir, "normals_small.fbx")
        self.assertEqual(FbxMedia.downsize(src, out, max_size=27)["resized"], 2)
        payloads = ExpandGrayscaleTestCase._payloads(out)
        with Image.open(io.BytesIO(payloads["crease_Normal_OpenGL.png"])) as image:
            self.assertEqual(image.size, (27, 27))
            self.assertLess(unit_length_error(image), 0.01)
        # The same pixels named as colour take the plain resample.
        with Image.open(io.BytesIO(payloads["crease_Base_Color.png"])) as image:
            self.assertGreater(unit_length_error(image), 0.1)

    def test_downsize_keeps_a_cutouts_edge(self):
        """A map the registry says holds Opacity in its alpha (an
        Albedo_Transparency) is resized as a cutout
        (``ImgUtils.resize_image(alpha_is_transparency=True)``): the color
        under its holes is filled first, so its edge keeps its color. A data
        alpha resizes straight. Added: 2026-12-03"""
        from PIL import Image
        from conftest import cutout_map, edge_darkening

        buffer = io.BytesIO()
        cutout_map((64, 64)).save(buffer, format="PNG")
        src = build_fbx(
            os.path.join(self.dir, "cutouts.fbx"),
            {
                "leaf_Albedo_Transparency.png": buffer.getvalue(),
                "leaf_Metallic_Smoothness.png": buffer.getvalue(),
            },
        )
        out = os.path.join(self.dir, "cutouts_small.fbx")
        self.assertEqual(FbxMedia.downsize(src, out, max_size=27)["resized"], 2)
        payloads = ExpandGrayscaleTestCase._payloads(out)
        with Image.open(io.BytesIO(payloads["leaf_Albedo_Transparency.png"])) as image:
            self.assertEqual(image.size, (27, 27))
            self.assertLessEqual(edge_darkening(image), 1)
        with Image.open(io.BytesIO(payloads["leaf_Metallic_Smoothness.png"])) as image:
            self.assertGreater(edge_darkening(image), 20)

    def test_zero_ceiling_and_exempt_names_write_nothing(self):
        out = os.path.join(self.dir, "untouched.fbx")
        self.assertEqual(FbxMedia.downsize(self.src, out, max_size=0)["resized"], 0)
        self.assertFalse(os.path.exists(out))
        report = FbxMedia.downsize(
            self.src, out, max_size=128, exempt=["C:/elsewhere/wall_Base_color.png"]
        )
        self.assertEqual(report["resized"], 0)
        self.assertFalse(os.path.exists(out))

    def test_in_place_downsize_replaces_the_source(self):
        report = FbxMedia.downsize(self.src, max_size=100)
        self.assertEqual(report["resized"], 1)
        self.assertFalse(os.path.exists(self.src + ".part"))
        self.assertEqual(FbxMedia.embedded(self.src)[0]["size"], (100, 50))

    def test_jpeg_keeps_its_container_and_other_formats_are_left_alone(self):
        src = build_fbx(
            os.path.join(self.dir, "mixed.fbx"),
            {
                "photo.jpg": jpeg_bytes((400, 300)),
                "cube.dds": b"DDS \x7c\x00\x00\x00" + b"\x00" * 200,
            },
        )
        out = os.path.join(self.dir, "mixed_small.fbx")
        report = FbxMedia.downsize(src, out, max_size=200)
        self.assertEqual(report, {**report, "images": 2, "resized": 1})
        rows = {r["name"]: r for r in FbxMedia.embedded(out)}
        self.assertEqual(
            (rows["photo.jpg"]["format"], rows["photo.jpg"]["size"]),
            ("JPEG", (200, 150)),
        )
        self.assertEqual(
            (rows["cube.dds"]["format"], rows["cube.dds"]["bytes"]), (None, 208)
        )

    def test_an_empty_content_record_is_not_an_image(self):
        src = build_fbx(os.path.join(self.dir, "ref.fbx"), {"linked.png": b""})
        self.assertEqual(FbxMedia.embedded(src), [])
        self.assertEqual(FbxMedia.downsize(src, max_size=16)["images"], 0)

    def test_not_an_fbx_raises(self):
        junk = os.path.join(self.dir, "junk.fbx")
        with open(junk, "wb") as fh:
            fh.write(b"not an fbx" * 40)
        with self.assertRaises(ValueError):
            FbxMedia.embedded(junk)


class RepairNullNormalsTestCase(unittest.TestCase):
    """:meth:`FbxMedia.repair_null_normals` (2026-10-31): Maya writes a
    ``(0, 0, 0)`` normal for each corner of a zero-area face, and Substance
    Painter's FBX reader then drops the mesh's WHOLE normal layer (its hard
    edges with it)."""

    #: Quad A: a unit square. Quad B: zero-area, on A's edge 2-3, its other two
    #: vertices (4, 5) coincident with 3 and 2 and used by no other face.
    POINTS = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0]
    CORNERS = [0, 1, 2, -4, 3, 2, 5, -5]
    QUAD_A = [0.0, 0.0, 1.0] * 4

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_normals", policy="scoped")
        self.dir = self.temp.dir_path()

    def tearDown(self):
        self.temp.cleanup()

    def _fbx(self, quad_b):
        layer = [
            ("Version", [I32(102)], []),
            ("Name", [b""], []),
            ("MappingInformationType", [b"ByPolygonVertex"], []),
            ("ReferenceInformationType", [b"Direct"], []),
            ("Normals", [Doubles(self.QUAD_A + quad_b)], []),
        ]
        objects = [
            (
                "Geometry",
                [3001, b"\x00\x01Geometry", b"Mesh"],
                [
                    ("Vertices", [Doubles(self.POINTS)], []),
                    ("PolygonVertexIndex", [Ints(self.CORNERS)], []),
                    ("LayerElementNormal", [I32(0)], layer),
                ],
            ),
            ("Model", [3002, b"sliver\x00\x01Model", b"Mesh"], []),
        ]
        connections = [("C", [b"OO", 3001, 3002], [])]
        return _write_fbx(
            os.path.join(self.dir, "mesh.fbx"),
            [("Objects", [], objects), ("Connections", [], connections)],
        )

    @staticmethod
    def _normals(path):
        def walk(nodes):
            for node in nodes:
                if node["name"] == "Normals":
                    return list(node["props"][0])
                found = walk(node["children"])
                if found is not None:
                    return found
            return None

        return walk(FbxFile.load(path, decode_arrays=True).roots)

    def test_null_corners_take_a_neighbour_on_their_vertex_or_a_unit_vector(self):
        path = self._fbx([0.0, 0.0, 0.0] * 4)

        report = FbxMedia.repair_null_normals(path)

        self.assertEqual(report, {"sliver": 4})
        normals = self._normals(path)
        self.assertEqual(normals[:12], self.QUAD_A, "a valid normal changed")
        for k in range(len(normals) // 3):
            vector = normals[k * 3 : k * 3 + 3]
            self.assertAlmostEqual(sum(c * c for c in vector), 1.0, msg=f"corner {k}")
        # Corners on vertices 3 and 2 borrow quad A's normal there.
        self.assertEqual(normals[12:18], [0.0, 0.0, 1.0, 0.0, 0.0, 1.0])

    def test_a_file_with_no_null_vector_is_not_rewritten(self):
        path = self._fbx([0.0, 0.0, 1.0] * 4)
        with open(path, "rb") as handle:
            before = handle.read()

        self.assertEqual(FbxMedia.repair_null_normals(path), {})
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), before)


class DropTakesTestCase(unittest.TestCase):
    TAKES = ["Take 001", "Shot_A", "Shot_B"]

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_takes", policy="scoped")
        self.dir = self.temp.dir_path()
        self.src = build_animated_fbx(
            os.path.join(self.dir, "split.fbx"),
            self.TAKES,
            declared=["Shot_A", "Shot_B"],
            media={"wall.png": png_bytes((32, 32))},
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_named_takes_go_with_everything_only_they_own(self):
        out = os.path.join(self.dir, "stripped.fbx")
        report = FbxMedia.drop_takes(self.src, out, names=["Shot_A", "Shot_B", "Nope"])
        self.assertEqual(report["takes"], ["Shot_A", "Shot_B"])
        self.assertEqual(
            report["objects"],
            {
                "AnimationStack": 2,
                "AnimationLayer": 2,
                "AnimationCurveNode": 2,
                "AnimationCurve": 2,
            },
        )
        fbx = FbxFile.load(out)
        self.assertEqual(fbx.take_names(), ["Take 001"])
        census = fbx.objects_census()
        # The curve node shared with the surviving take's layer stays, with its
        # curve; everything else survives untouched.
        self.assertEqual(census["AnimationCurveNode"], 2)
        self.assertEqual(census["AnimationCurve"], 2)
        self.assertEqual(
            (census["Model"], census["Video"], census["Texture"]), (2, 1, 1)
        )
        removed = {101, 102, 201, 202, 301, 302, 401, 402}
        rows = fbx.connections()
        self.assertFalse([r for r in rows if r[1] in removed or r[2] in removed])
        self.assertIn(("OO", 399, 200, None), rows)
        self.assertEqual(
            report["connections"], len(FbxFile.load(self.src).connections()) - len(rows)
        )
        # Takes section and Definitions agree with the objects that are left.
        takes = fbx.section("Takes")["children"]
        self.assertEqual(
            [c["props"][0] for c in takes if c["name"] == "Take"], [b"Take 001"]
        )
        self.assertEqual(
            [c["props"][0] for c in takes if c["name"] == "Current"], [b"Take 001"]
        )
        definitions = fbx.section("Definitions")["children"]
        counts = {
            c["props"][0]: c["children"][0]["props"][0]
            for c in definitions
            if c["name"] == "ObjectType"
        }
        self.assertEqual(counts[b"AnimationStack"], 1)
        self.assertEqual(counts[b"AnimationCurve"], 2)
        total = [c["props"][0] for c in definitions if c["name"] == "Count"][0]
        self.assertEqual(total, sum(counts.values()))
        # The media payload is copied, not re-encoded.
        self.assertEqual(FbxMedia.embedded(out), FbxMedia.embedded(self.src))

    def test_a_curve_node_is_dropped_once_every_owner_is(self):
        out = os.path.join(self.dir, "all_shots.fbx")
        FbxMedia.drop_takes(self.src, out, names=["Take 001", "Shot_A"])
        census = FbxFile.load(out).objects_census()
        self.assertEqual(census["AnimationCurveNode"], 1, "399 lost both owners")
        self.assertEqual(census["AnimationCurve"], 1)

    def test_no_named_take_present_writes_nothing(self):
        out = os.path.join(self.dir, "none.fbx")
        report = FbxMedia.drop_takes(self.src, out, names=["Missing"])
        self.assertEqual(report, {"takes": [], "objects": {}, "connections": 0})
        self.assertFalse(os.path.exists(out))

    def test_no_names_drops_every_take(self):
        """``names=None``: the file's static scene alone, what a build that
        reads only its geometry hands FBX2glTF -- which bakes every node at
        every frame of every take (the probe's highlight copies, 2026-10-19).
        Everything else is copied as it was; a file with no take is not
        written."""
        out = os.path.join(self.dir, "static.fbx")
        report = FbxMedia.drop_takes(self.src, out)
        self.assertEqual(report["takes"], self.TAKES)
        fbx = FbxFile.load(out)
        census = fbx.objects_census()
        for kind in ("AnimationStack", "AnimationLayer", "AnimationCurveNode", "AnimationCurve"):
            self.assertNotIn(kind, census)
        self.assertEqual((census["Model"], census["Video"], census["Texture"]), (2, 1, 1))
        self.assertEqual([c for c in fbx.section("Takes")["children"] if c["name"] == "Take"], [])
        shots = SceneRecords.SHOTS.key
        self.assertEqual(
            fbx.user_properties(shots), FbxFile.load(self.src).user_properties(shots)
        )
        self.assertEqual(FbxMedia.embedded(out), FbxMedia.embedded(self.src))
        again = os.path.join(self.dir, "static_again.fbx")
        self.assertEqual(FbxMedia.drop_takes(out, again)["takes"], [])
        self.assertFalse(os.path.exists(again))

    def test_keep_takes_leaves_only_the_declared_ones(self):
        """The one body both hosts' exporters ran after a write, written once
        (mayatk ``FbxUtils.drop_undeclared_takes``, blendertk
        ``ship_declared_takes``): every take the shots do not name leaves the
        file in place; no names, a file the split never reached, or one with
        nothing undeclared is left as written. Added: 2026-11-05"""
        self.assertIsNone(FbxMedia.keep_takes(self.src, []), "no shots: as written")
        self.assertIsNone(
            FbxMedia.keep_takes(self.src, ["Other"]), "none declared: as written"
        )
        self.assertEqual(FbxFile.load(self.src).take_names(), self.TAKES)

        report = FbxMedia.keep_takes(self.src, ["Shot_A", "Shot_B"])
        self.assertEqual(report["takes"], ["Take 001"])
        self.assertEqual(FbxFile.load(self.src).take_names(), ["Shot_A", "Shot_B"])
        self.assertIsNone(
            FbxMedia.keep_takes(self.src, ["Shot_A", "Shot_B"]), "idempotent"
        )
        self.assertIsNone(FbxMedia.keep_takes(os.path.join(self.dir, "gone.fbx"), ["A"]))

    def test_keep_takes_joins_a_take_to_its_shot_ignoring_case(self):
        """The shot/take join ignores case, as every other reader of it does
        (``_Animation._shot_clips``, the take naming): a take spelled
        ``shot_a`` by its write is the shot ``Shot_A``'s, never dropped.
        Added: 2026-11-08"""
        report = FbxMedia.keep_takes(self.src, ["SHOT_A", "shot_b"])
        self.assertEqual(report["takes"], ["Take 001"])
        self.assertEqual(FbxFile.load(self.src).take_names(), ["Shot_A", "Shot_B"])

    def test_keep_takes_never_raises(self):
        """The file is already written: a take it cannot drop is warned, not
        raised. Added: 2026-11-05"""
        bad = os.path.join(self.dir, "not_binary.fbx")
        with open(bad, "w") as handle:
            handle.write("; FBX 7.4.0 project file\n")
        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING"):
            self.assertIsNone(FbxMedia.keep_takes(bad, ["Shot_A"]))

    def test_user_properties_read_the_declared_channel(self):
        values = FbxFile.load(self.src).user_properties(SceneRecords.SHOTS.key)
        self.assertEqual(len(values), 1)
        self.assertEqual(
            [s["clip"] for s in json.loads(values[0])["shots"]], ["Shot_A", "Shot_B"]
        )
        self.assertEqual(FbxFile.load(self.src).user_properties("absent"), [])


def take_keys(path: str):
    """``{take: {channel label: [(ticks, value), ...]}}`` -- every curve's keys."""
    model = FbxFile.load(path)._take_model()
    labels = model["labels"]
    return {
        take["name"]: {
            labels[key]: list(zip(channel["curve"].times, channel["curve"].values))
            for key, channel in take["channels"].items()
        }
        for take in model["takes"]
    }


class TakeKeysTestCase(unittest.TestCase):
    """``FbxFile.take_keys``: the keys an importer reading only transforms
    leaves behind -- ``Visibility`` and the user properties -- take by take."""

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_take_keys", policy="scoped")
        stepped = [(0.0, 0.0, packed_weights(), 0.0)] * 3
        self.src = build_curve_fbx(
            os.path.join(self.temp.dir_path(), "props.fbx"),
            {
                "Shot_A": {
                    ("Lamp", "Lcl Translation", "d|X"): frames(1, 10),
                    ("Lamp", "Visibility", "d|Visibility"): {
                        "keys": [(1, 1.0), (5, 0.0), (10, 0.0)],
                        "flags": [CONSTANT] * 3,
                        "data": stepped,
                    },
                    ("Lamp", "opacity", "d|opacity"): {
                        "keys": [(1, 0.0), (10, 1.0)],
                        "flags": [CUBIC | USER, LINEAR],
                        "data": stepped[:2],
                    },
                },
                "Shot_B": {("Lamp", "Lcl Translation", "d|X"): frames(20, 30)},
            },
            user=("opacity", "highlight"),
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_reads_the_named_and_the_user_properties_per_take(self):
        keys = FbxFile.load(self.src).take_keys(("Visibility",), user=True)
        self.assertEqual(sorted(keys), ["Shot_A", "Shot_B"])
        self.assertEqual(
            keys["Shot_A"],
            {
                ("Lamp", "Visibility", "d|Visibility"): [
                    [FRAME, 1.0, "step"],
                    [5 * FRAME, 0.0, "step"],
                    [10 * FRAME, 0.0, "step"],
                ],
                ("Lamp", "opacity", "d|opacity"): [
                    [FRAME, 0.0, "smooth"],
                    [10 * FRAME, 1.0, "linear"],
                ],
            },
            "the transform curve is not chosen; each key keeps its own mode",
        )
        self.assertEqual(keys["Shot_B"], {}, "a take keying none of them")

    def test_a_user_property_is_read_only_when_asked_for(self):
        keys = FbxFile.load(self.src).take_keys(("Visibility",))
        self.assertEqual(list(keys["Shot_A"]), [("Lamp", "Visibility", "d|Visibility")])
        self.assertEqual(
            list(FbxFile.load(self.src).take_keys(user=True)["Shot_A"]),
            [("Lamp", "opacity", "d|opacity")],
        )


class FbxFileStatementsTestCase(unittest.TestCase):
    """What an FBX states that a reader can miss: how a span is played, and which
    of a node's properties are the format's own. Added: 2026-12-07"""

    FRAME = FbxFile.TICKS_PER_SECOND // 30
    CONSTANT, LINEAR, CUBIC = FbxFile._CONSTANT, FbxFile._LINEAR, FbxFile._CUBIC | FbxFile._TANGENT_USER

    def test_a_value_of_one_byte_is_read(self):
        """Bug (2026-12-29): the FBX SDK writes a ``char`` or ``byte`` attribute of a DCC as a
        ``Z``, which was no property type here: the file could not be read at all, and an
        export that had its takes to state failed. A ``B`` is a bool in the format's other
        writers. The row's own type says whether the byte has a sign: of a ``UByte``, 200
        was read as -56."""
        rows = [
            ("P", [b"grade", b"Byte", b"", b"A+U", *map(Packed, (b"Z\x41", b"Z\x00", b"Z\xff"))], []),
            ("P", [b"level", b"UByte", b"", b"A+U", *map(Packed, (b"Z\xc8", b"Z\x00", b"Z\xff"))], []),
            ("P", [b"worn", b"Bool", b"", b"A+U", Packed(b"B\x01")], []),
            ("P", [b"after", b"KString", b"", b"U", b"read"], []),
        ]
        with TempArtifacts.scoped("test_fbx_bytes") as store:
            path = store.path(extension=".fbx")
            _write_fbx(path, [("Objects", [], [("Model", [11, b"box\x00\x01Model", b"Mesh"], [("Properties70", [], rows)])])])
            read = {name: value for _owner, name, value in FbxFile.load(path).user_property_items()}
        self.assertEqual(read, {"grade": [65, 0, -1], "level": [200, 0, 255], "worn": True, "after": b"read"})

    def _arrays(self, keys, data=(0.0, 0.0, 0.0, 0.0)):
        """Curve arrays of *keys* (``(frame, value, flags)``)."""
        return {
            "KeyTime": [round(f * self.FRAME) for f, _v, _m in keys],
            "KeyValueFloat": [v for _f, v, _m in keys],
            "KeyAttrFlags": [m for _f, _v, m in keys],
            "KeyAttrDataFloat": list(data) * len(keys),
            "KeyAttrRefCount": [1] * len(keys),
        }

    def _frames(self, sampled):
        times, values = sampled
        return [round(t / self.FRAME, 4) for t in times], [round(v, 6) for v in values]

    def test_an_ease_is_stated_frame_by_frame(self):
        """A reader that draws a straight line between two keys plays a move
        that eases at a constant speed (2.8 of 40 cm off half way): every frame
        of such a span gets a key, the keys there stay."""
        frames, values = self._frames(
            FbxFile.sampled_keys(self._arrays([(1, 0.0, self.CUBIC), (5, 8.0, self.CUBIC), (9, 8.0, self.CUBIC)]), fps=30)
        )
        self.assertEqual(frames, [1, 2, 3, 4, 5, 9])  # the hold after it is straight
        self.assertEqual(values, [0.0, 1.25, 4.0, 6.75, 8.0, 8.0])

    def test_a_step_holds_until_its_next_key(self):
        """The value held is stated again just before the key that ends it; a
        step to the NEXT key's value right after the one that starts it."""
        step, following = self.CONSTANT, self.CONSTANT | FbxFile._CONSTANT_NEXT
        frames, values = self._frames(
            FbxFile.sampled_keys(self._arrays([(0, 1.0, step), (10, 5.0, following), (20, 2.0, step)]), fps=30)
        )
        self.assertEqual(values, [1.0, 1.0, 5.0, 2.0, 2.0])
        self.assertEqual([frames[0], frames[2], frames[4]], [0, 10, 20])
        self.assertTrue(9.9 < frames[1] < 9.99 and 10.01 < frames[3] < 10.1, frames)

    def test_a_curve_a_straight_line_plays_is_left_alone(self):
        """Linear keys, a key on every frame whatever its tangents, a hold."""
        for keys in (
            [(0, 0.0, self.LINEAR), (10, 5.0, self.LINEAR)],
            [(f, float(f * f), self.CUBIC) for f in range(6)],
            [(0, 3.0, self.CUBIC), (50, 3.0, self.CONSTANT), (90, 3.0, self.CUBIC)],
            [(0, 3.0, self.CUBIC)],
            [],
        ):
            with self.subTest(keys=len(keys)):
                self.assertIsNone(FbxFile.sampled_keys(self._arrays(keys), fps=30))

    def test_each_key_states_how_its_span_plays(self):
        """A key's interpolation is the span after it, in the words a key
        travels with between the DCCs; a run of keys sharing one attribute
        states it for each, and a mode no reader places reads as linear."""
        keys = [
            (0, 3.0, self.CONSTANT | FbxFile._CONSTANT_NEXT),
            (10, 3.0, self.CUBIC),
            (20, 5.0, self.LINEAR),
            (30, 5.0, 0),
        ]
        self.assertEqual(
            FbxFile.key_interpolations(self._arrays(keys)), ["step", "smooth", "linear", "linear"]
        )
        shared = dict(self._arrays(keys[:3]), KeyAttrFlags=[self.CONSTANT], KeyAttrRefCount=[3])
        shared["KeyAttrDataFloat"] = [0.0] * 4
        self.assertEqual(FbxFile.key_interpolations(shared), ["step"] * 3)
        self.assertEqual(FbxFile.key_interpolations(self._arrays([])), [])

    def test_a_curve_reads_as_the_key_curve_it_states(self):
        """``key_curve``: each key's span (a step to the next value kept), its
        slopes a weight's fraction of the span out, and the extrapolation the
        file states at either end, on the reader's frames."""
        weighted = self.CUBIC | FbxFile._WEIGHTED_RIGHT
        quarter = struct.unpack("<f", struct.pack("<HH", 2500, 0))[0]  # a right weight of 0.25
        arrays = self._arrays(
            [(0, 0.0, weighted), (10, 6.0, self.CONSTANT | FbxFile._CONSTANT_NEXT), (20, 6.0, self.LINEAR)]
        )
        arrays["KeyAttrDataFloat"] = [30.0, 0.0, quarter, 0.0] + [0.0] * 8
        arrays["Pre-Extrapolation"], arrays["Post-Extrapolation"] = ord("R"), b"A"
        curve = FbxFile.key_curve(arrays, fps=30, offset=1.0)
        self.assertEqual(curve.times(), [1.0, 11.0, 21.0])
        self.assertEqual([k.interpolation for k in curve.keys], ["bezier", "stepnext", "linear"])
        self.assertTrue(curve.weighted)
        out = curve.keys[0].out_handle
        self.assertAlmostEqual(out[0], 2.5, places=3)  # a quarter of the 10-frame span
        self.assertAlmostEqual(out[1], 2.5, places=3)  # 30 per second is 1 per frame
        self.assertEqual((curve.pre_infinity, curve.post_infinity), ("cycle", "cycle_offset"))
        self.assertEqual(FbxFile.key_curve(self._arrays([])).keys, [])

    def test_a_curve_says_how_it_repeats_without_being_read(self):
        """``infinities``: what a reader decides on before it reads a curve
        whole (a bake it leaves to the host's importer), in every spelling a
        parser hands the letter, ``constant`` where the file states none."""
        spelled = {"Pre-Extrapolation": "M", "Post-Extrapolation": ord("K")}
        self.assertEqual(FbxFile.infinities(spelled), ("oscillate", "linear"))
        self.assertEqual(FbxFile.infinities({"Post-Extrapolation": b"R"}), ("constant", "cycle"))
        self.assertEqual(FbxFile.infinities({}), ("constant", "constant"))

    def test_a_reader_that_draws_no_line_gets_every_frame_that_changes(self):
        """A rotation read through a matrix keeps no whole turn: two keys a turn
        apart read as a still. Holds and steps stay as they are."""
        step = self.CONSTANT
        frames, values = self._frames(
            FbxFile.sampled_keys(
                self._arrays([(0, 0.0, self.LINEAR), (4, 360.0, self.LINEAR), (9, 360.0, self.CUBIC), (12, 360.0, step)]),
                "Lcl Rotation",
                fps=30,
                straight=False,
            )
        )
        self.assertEqual(frames, [0, 1, 2, 3, 4, 9, 12])
        self.assertEqual(values, [0.0, 90.0, 180.0, 270.0, 360.0, 360.0, 360.0])

    def test_a_file_in_another_tick_is_read_in_its_own(self):
        """A file may count time in a rate of its own (``TCDefinition``): its
        keys come back in it, and the same frames are stated."""
        rate = 1411200000.0 * 100
        arrays = self._arrays([(0, 0.0, self.CUBIC), (4, 8.0, self.CUBIC)])
        arrays["KeyTime"] = [round(f * rate / 30) for f in (0, 4)]
        times, values = FbxFile.sampled_keys(arrays, fps=30, ticks=rate)
        self.assertEqual([round(t * 30 / rate, 4) for t in times], [0, 1, 2, 3, 4])
        self.assertEqual([round(v, 6) for v in values], [0.0, 1.25, 4.0, 6.75, 8.0])

    def test_the_formats_own_settings_are_told_from_a_persons_properties(self):
        """An importer that makes attributes of them (one does, on an instanced
        mesh) hands them on as a person's own, and the next writer states each
        twice. Names a person may well use count only beside one nobody does."""
        own = {"InheritType", "RotationActive", "PreRotation", "Show", "Color", "BBoxMin"}
        own |= {"Primary Visibility", "CastsFBXASC032Shadows"}  # a name that holds no space
        self.assertEqual(FbxFile.own_properties([*own, "opacity", "note"]), own)
        self.assertEqual(FbxFile.own_properties(["Show", "Color", "Freeze", "note"]), set())
        self.assertEqual(FbxFile.own_properties([]), set())


class FitTakeWindowsTestCase(unittest.TestCase):
    """``FbxMedia.fit_take_windows``: a written file's takes declare exactly
    the keys they hold. Maya's writer declares a take with no shots over the
    playback range whatever it holds (measured on Maya 2025 / FBX 2020.3.6,
    2026-11-05: keys 10-100 under a 1-120 playback range, bake on or off,
    declared 1-120), and an engine's model importer cuts its default clip by the
    declared window while a GLB converted from the keys plays their extent.
    Added: 2026-11-05"""

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_fit_take_windows", policy="scoped")
        self.src = build_curve_fbx(
            os.path.join(self.temp.dir_path(), "shotless.fbx"),
            {"Take 001": {("box", "Lcl Translation", "d|X"): frames(10, 100)}},
            windows={"Take 001": (1, 120)},
        )

    def tearDown(self):
        self.temp.cleanup()

    def _declared(self):
        """``(Takes entry LocalTime, ReferenceTime, the stack's four times)``
        in frames: every place the file declares the take's window."""
        fbx = FbxFile.load(self.src)
        entry = next(
            c for c in fbx.section("Takes")["children"] if c.get("name") == "Take"
        )
        times = {
            child["name"]: tuple(t / FRAME for t in child["props"][:2])
            for child in entry["children"]
            if child["name"] in ("LocalTime", "ReferenceTime")
        }
        stack = next(
            o for o in fbx.section("Objects")["children"] if o["name"] == "AnimationStack"
        )
        block = next(c for c in stack["children"] if c["name"] == "Properties70")
        for prop in block["children"]:
            times[prop["props"][0].decode()] = prop["props"][4] / FRAME
        return times

    def test_each_take_declares_the_keys_it_holds(self):
        self.assertEqual(self._declared()["LocalTime"], (1.0, 120.0), "as written")
        fitted = FbxMedia.fit_take_windows(self.src)
        self.assertEqual(
            {take: tuple(round(t * 30, 6) for t in span) for take, span in fitted.items()},
            {"Take 001": (10.0, 100.0)},
        )
        self.assertEqual(
            self._declared(),
            {
                "LocalTime": (10.0, 100.0),
                "ReferenceTime": (10.0, 100.0),
                "LocalStart": 10.0,
                "LocalStop": 100.0,
                "ReferenceStart": 10.0,
                "ReferenceStop": 100.0,
            },
        )
        fbx = FbxFile.load(self.src, span_arrays=("KeyTime",))
        self.assertEqual(fbx.take_windows(), fbx.take_spans())

    def test_a_fitted_file_is_left_as_it_is(self):
        FbxMedia.fit_take_windows(self.src)
        written = os.path.getmtime(self.src), os.path.getsize(self.src)
        with open(self.src, "rb") as handle:
            before = handle.read()
        self.assertEqual(
            set(FbxMedia.fit_take_windows(self.src)), {"Take 001"}, "idempotent"
        )
        with open(self.src, "rb") as handle:
            self.assertEqual(handle.read(), before)
        self.assertEqual((os.path.getmtime(self.src), os.path.getsize(self.src)), written)

    def test_a_file_it_cannot_read_is_left_alone(self):
        self.assertEqual(FbxMedia.fit_take_windows(os.path.join(self.temp.dir_path(), "gone.fbx")), {})
        bad = os.path.join(self.temp.dir_path(), "ascii.fbx")
        with open(bad, "w") as handle:
            handle.write("; FBX 7.4.0 project file\n")
        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING"):
            self.assertEqual(FbxMedia.fit_take_windows(bad), {})


class SoundsTestCase(unittest.TestCase):
    """A sound rides an FBX in FBX's own form (2026-12-06, the user: "Inside,
    FBX's own slot"): an ``Audio`` object per cue on an ``AudioLayer`` of its
    take, as the FBX SDK writes a timeline's sounds -- the bytes once, in the
    first clip of a sound, an empty ``Content`` in the rest, every ``Path``
    alike. Measured in fresh instances: stock Maya places each cue at its
    time, of a renamed file too; without the empty ``Content`` it loads only
    the first; stock Blender ignores them, where a sound in an image's
    ``Video`` slot became an empty image. Added: 2026-12-06"""

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_sounds", policy="scoped")
        self.dir = self.temp.dir_path()
        self.path = os.path.join(self.dir, "shots.fbx")
        self.sounds = []
        for name in ("beep.wav", "door.ogg"):
            self.sounds.append(os.path.join(self.dir, name))
            with open(self.sounds[-1], "wb") as fh:
                fh.write(b"the bytes of " + name.encode())

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _cue(clip, sound, time, stop, offset=0.0):
        return {"clip": clip, "sound": sound, "time": time, "offset": offset, "stop": stop}

    def _build(self, *cues):
        """Shots ``A`` (frames 0-60) and ``B`` (61-121) playing *cues*."""
        moves = ("box", "Lcl Translation", "d|X")
        return build_curve_fbx(
            self.path,
            {"A": {moves: frames(0, 60)}, "B": {moves: frames(61, 121)}},
            poses={"box": {"Lcl Translation": (0, 0, 0)}},
            records={"audio": {"version": 3, "cues": list(cues)}},
        )

    def _stated(self, path=None):
        """``{take: [layer: [(sound, in s, out s, offset s, bytes held)]]}`` the
        file's own audio states, and the clips wired to nothing under ``None``."""
        fbx = FbxFile.load(path or self.path)
        names, clips, stacks = {}, {}, {}
        for record in fbx.section("Objects")["children"]:
            uid, label = record["props"][0], bytes(record["props"][1]).split(b"\x00\x01")[0].decode()
            if record["name"] == "AnimationStack":
                stacks[uid] = label
            elif record["name"] == "AudioLayer":
                names[uid] = label
            elif record["name"] == "Audio":
                fields = {c["name"]: c for c in record["children"]}
                rows = {bytes(r["props"][0]).decode(): r["props"][4] for r in fields["Properties70"]["children"]}
                self.assertEqual(rows["Path"], rows["RelPath"])
                held = fields["Content"]["props"]
                seconds = [round(rows.get(k, 0) / 46186158000, 6) for k in ("ClipIn", "ClipOut", "Offset")]
                clips[uid] = (bytes(rows["Path"]).decode(), *seconds, bool(held))
        parents = {}
        for row in fbx.section("Connections")["children"]:
            parents.setdefault(row["props"][1], []).append(row["props"][2])
        found = {}
        for uid, clip in clips.items():
            (layer,) = parents.get(uid) or [None]
            if layer is None:
                found.setdefault(None, []).append(clip)
                continue
            (stack,) = parents[layer]
            found.setdefault(stacks[stack], {}).setdefault(names[layer], []).append(clip)
        return {take: list(v.values()) if isinstance(v, dict) else v for take, v in found.items()}

    def test_each_cue_is_a_clip_on_its_takes_audio_layer_the_bytes_once(self):
        """Each at its time on the file's own timeline, its take's start plus
        the cue's seconds."""
        self._build(
            self._cue("A", "beep.wav", 0.5, 1.0),
            self._cue("B", "door.ogg", 0.0, 0.25, 0.1),
            self._cue("B", "beep.wav", 1.0, 1.5),
        )
        report = FbxMedia.embed_dependencies(self.path, files=self.sounds)
        self.assertEqual(report["embedded"], ["beep.wav", "door.ogg"])
        start = round(61 / 30, 6)
        self.assertEqual(
            self._stated(),
            {
                "A": [[("beep.wav", 0.5, 1.0, 0.0, True)]],
                "B": [
                    [
                        ("door.ogg", start, round(start + 0.25, 6), 0.1, True),
                        ("beep.wav", round(start + 1.0, 6), round(start + 1.5, 6), 0.0, False),
                    ]
                ],
            },
        )
        fbx = FbxFile.load(self.path)
        kinds = [r["name"] for r in fbx.section("Objects")["children"]]
        self.assertNotIn("Video", kinds, "a sound is no image")
        counts = {
            bytes(c["props"][0]).decode(): next(x for x in c["children"] if x["name"] == "Count")["props"][0]
            for c in fbx.section("Definitions")["children"]
            if c["name"] == "ObjectType"
        }
        self.assertEqual((counts["Audio"], counts["AudioLayer"]), (3, 2))
        self.assertEqual(
            {r["name"]: r["bytes"] for r in FbxMedia.embedded(self.path)},
            {os.path.basename(p): os.path.getsize(p) for p in self.sounds},
            "read back as media of the file",
        )

    def test_the_bytes_come_back_and_the_record_vouches_for_them(self):
        self._build(self._cue("A", "Beep.wav", 0.0, 1.0))
        FbxMedia.embed_dependencies(self.path, files=[("Beep.wav", self.sounds[0])])
        inside = os.path.join(self.dir, "inside")
        os.makedirs(inside)
        written = FbxMedia.extract(self.path, inside, names=["beep.WAV"])
        with open(written["beep.WAV"], "rb") as fh:
            data = fh.read()
        self.assertEqual(data, b"the bytes of beep.wav")
        self.assertEqual(
            FbxMedia.record(self.path, "audio")["media"], {"Beep.wav": hashlib.sha256(data).hexdigest()}
        )

    def test_cues_heard_at_once_lie_on_layers_of_their_own(self):
        self._build(
            self._cue("A", "beep.wav", 0.0, 1.0),
            self._cue("A", "door.ogg", 0.5, 1.5),
            self._cue("A", "beep.wav", 1.0, 2.0),
        )
        FbxMedia.embed_dependencies(self.path, files=self.sounds)
        layers = self._stated()["A"]
        self.assertEqual([[c[0] for c in layer] for layer in layers], [["beep.wav", "beep.wav"], ["door.ogg"]])

    def test_a_sound_no_take_plays_rides_unplaced(self):
        """A still write has no take: its sounds are inside all the same."""
        self._build(self._cue("Elsewhere", "beep.wav", 0.0, 1.0))
        FbxMedia.embed_dependencies(self.path, files=self.sounds[:1])
        self.assertEqual(self._stated(), {None: [("beep.wav", 0.0, 0.0, 0.0, True)]})

    def test_the_files_one_take_plays_the_cues_of_no_clip(self):
        build_curve_fbx(
            self.path,
            {"Take 001": {("box", "Lcl Translation", "d|X"): frames(30, 60)}},
            records={"audio": {"version": 3, "cues": [self._cue("", "beep.wav", 0.25, 0.5)]}},
        )
        FbxMedia.embed_dependencies(self.path, files=self.sounds[:1])
        self.assertEqual(self._stated(), {"Take 001": [[("beep.wav", 1.25, 1.5, 0.0, True)]]})

    def test_embedding_again_changes_nothing(self):
        self._build(self._cue("A", "beep.wav", 0.5, 1.0), self._cue("B", "beep.wav", 0.0, 1.0))
        FbxMedia.embed_dependencies(self.path, files=self.sounds[:1])
        with open(self.path, "rb") as fh:
            before = fh.read()
        report = FbxMedia.embed_dependencies(self.path, files=self.sounds[:1])
        self.assertEqual((report["embedded"], report["present"]), ([], ["beep.wav"]))
        with open(self.path, "rb") as fh:
            self.assertEqual(fh.read(), before)

    def test_a_name_held_only_by_case_folding_is_embedded(self):
        """REGRESSION (2026-12-09): 'Straße.wav' was taken for the embedded
        'STRASSE.wav' (``casefold`` alike) and reported present, though every
        reader joins by ``str.lower`` and found no file. Added: 2026-12-09"""
        self._build(self._cue("A", "STRASSE.wav", 0.0, 1.0), self._cue("B", "Straße.wav", 0.0, 1.0))
        files = []
        for name in ("STRASSE.wav", "Straße.wav"):
            files.append(os.path.join(self.dir, name))
            with open(files[-1], "wb") as fh:
                fh.write(name.encode())
        FbxMedia.embed_dependencies(self.path, files=files[:1])
        report = FbxMedia.embed_dependencies(self.path, files=files[1:])
        self.assertEqual((report["embedded"], report["present"]), (["Straße.wav"], []))

    def test_a_dropped_take_hands_its_sounds_bytes_to_the_take_that_still_plays_it(self):
        self._build(self._cue("A", "beep.wav", 0.5, 1.0), self._cue("B", "beep.wav", 0.0, 1.0))
        FbxMedia.embed_dependencies(self.path, files=self.sounds[:1])
        out = os.path.join(self.dir, "b.fbx")
        dropped = FbxMedia.drop_takes(self.path, out, names=["A"])
        self.assertEqual((dropped["objects"]["AudioLayer"], dropped["objects"]["Audio"]), (1, 1))
        start = round(61 / 30, 6)
        self.assertEqual(self._stated(out), {"B": [[("beep.wav", start, round(start + 1, 6), 0.0, True)]]})
        self.assertEqual([r["bytes"] for r in FbxMedia.embedded(out)], [os.path.getsize(self.sounds[0])])

    def test_merged_takes_play_every_cue_at_its_own_time(self):
        self._build(self._cue("A", "beep.wav", 0.5, 1.0), self._cue("B", "door.ogg", 0.0, 1.0))
        FbxMedia.embed_dependencies(self.path, files=self.sounds)
        out = os.path.join(self.dir, "merged.fbx")
        merged = FbxMedia.merge_takes(self.path, out)
        start = round(61 / 30, 6)
        self.assertEqual(
            self._stated(out),
            {
                merged["take"]: [
                    [("beep.wav", 0.5, 1.0, 0.0, True)],
                    [("door.ogg", start, round(start + 1, 6), 0.0, True)],
                ]
            },
        )


class HoldTakesTestCase(unittest.TestCase):
    """``FbxMedia.hold_takes``: every take of a written file is a clip its
    readers make. A shot that only fades, glows or speaks keys no node: its
    curves are in the ``render_effects`` record, its sounds in ``audio``, so
    its take holds no curve an importer reads. Measured in an engine's importer
    (2026-12-06): a file whose takes key only custom attributes, or nothing,
    imported with no clip at all -- nothing to play the record on -- and one
    constant transform curve was enough for every take to arrive, its length
    its window's. Blender's writer writes no take for such a file.
    Added: 2026-12-06"""

    MOVES = {("box", "Lcl Translation", "d|X"): frames(1, 24)}
    FADES = {("box", "opacity", "d|opacity"): frames(25, 48)}

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_hold_takes", policy="scoped")
        self.path = os.path.join(self.temp.dir_path(), "shots.fbx")

    def tearDown(self):
        self.temp.cleanup()

    def _bytes(self):
        with open(self.path, "rb") as handle:
            return handle.read()

    def _holds(self):
        """``{take: (first frame, last frame, keys)}`` of the carrier's hold."""
        spans = FbxFile.load(self.path, span_arrays=("KeyTime",)).take_curves()
        found = {}
        for take, curves in spans.items():
            for (target, prop, channel), (first, last, count) in curves.items():
                if target == "data_export":
                    self.assertEqual((prop, channel), ("Lcl Translation", "d|X"))
                    found[take] = (round(first / FRAME, 6), round(last / FRAME, 6), count)
        return found

    def _windows(self):
        fbx = FbxFile.load(self.path)
        return {t: tuple(round(x * 30, 4) for x in w) for t, w in fbx.take_windows().items()}

    def test_a_take_that_moves_nothing_is_held_and_so_is_every_take_beside_it(self):
        build_curve_fbx(self.path, {"Moves": self.MOVES, "Fades": self.FADES}, user=("opacity",), records={})
        before = FbxFile.load(self.path, span_arrays=("KeyTime",)).take_curves()
        held = FbxMedia.hold_takes(self.path)
        self.assertEqual(
            {t: tuple(round(x * 30, 4) for x in w) for t, w in held.items()},
            {"Moves": (1.0, 24.0), "Fades": (25.0, 48.0)},
        )
        self.assertEqual(
            self._holds(),
            {"Moves": (1.0, 24.0, 2), "Fades": (25.0, 48.0, 2)},
            "one channel set for every take, a key at each end of its window",
        )
        after = FbxFile.load(self.path, span_arrays=("KeyTime",)).take_curves()
        for take, curves in before.items():
            self.assertEqual({k: v for k, v in after[take].items() if k in curves}, curves, take)
        self.assertEqual(self._windows(), {"Moves": (1.0, 24.0), "Fades": (25.0, 48.0)})

    def test_the_hold_is_the_carriers_own_rest(self):
        """The carrier stands where the scene put it: the hold moves nothing."""
        build_curve_fbx(self.path, {"Fades": self.FADES}, user=("opacity",), records={})
        FbxMedia.hold_takes(self.path)
        fbx = FbxFile.load(self.path, decode_arrays=FbxFile.CURVE_ARRAYS)
        values = [
            [round(v, 6) for v in next(c for c in o["children"] if c["name"] == "KeyValueFloat")["props"][0]]
            for o in fbx.section("Objects")["children"]
            if o["name"] == "AnimationCurve"
        ]
        self.assertIn([1.5, 1.5], values)

    def test_a_take_the_file_lacks_is_added_over_its_window(self):
        build_curve_fbx(self.path, {}, poses={"box": {"Lcl Translation": (0, 0, 0)}}, records={})
        FbxMedia.hold_takes(self.path, {"Fades": (25 / 30, 48 / 30), "Still": (49 / 30, 72 / 30)})
        self.assertEqual(FbxFile.load(self.path).take_names(), ["Fades", "Still"])
        self.assertEqual(self._windows(), {"Fades": (25.0, 48.0), "Still": (49.0, 72.0)})
        self.assertEqual(self._holds(), {"Fades": (25.0, 48.0, 2), "Still": (49.0, 72.0, 2)})
        fbx = FbxFile.load(self.path)
        counts = {
            c["props"][0]: next(x for x in c["children"] if x["name"] == "Count")["props"][0]
            for c in fbx.section("Definitions")["children"]
            if c["name"] == "ObjectType"
        }
        held = {}
        for record in fbx.section("Objects")["children"]:
            held[record["name"].encode()] = held.get(record["name"].encode(), 0) + 1
        self.assertEqual(counts, held, "every type declared as often as it is there")
        # An empty layer is still a block to the FBX SDK: without its closing
        # NULL, an engine imported none of the file's takes (measured).
        with open(self.path, "rb") as handle:
            _version, roots, _footer, _magic = FbxMedia._load(handle.read())
        objects = next(r for r in roots if r.name == b"Objects")
        layers = [r for r in objects.children if r.name == b"AnimationLayer"]
        self.assertEqual([bool(r.tail) for r in layers], [True, True])

    def test_a_take_asked_to_play_longer_declares_and_holds_the_longer_window(self):
        """A shotless take is as long as its keys, and a material's glow keys
        no node: the window that covers it is the writer's to state."""
        build_curve_fbx(self.path, {"Take 001": self.MOVES}, records={})
        FbxMedia.hold_takes(self.path, {"Take 001": (1 / 30, 90 / 30)})
        self.assertEqual(self._windows(), {"Take 001": (1.0, 90.0)})
        self.assertEqual(self._holds(), {"Take 001": (1.0, 90.0, 2)})
        FbxMedia.hold_takes(self.path, {"Take 001": (1 / 30, 120 / 30)})
        self.assertEqual(self._holds(), {"Take 001": (1.0, 120.0, 2)}, "the hold it has, longer")

    def test_a_file_whose_every_take_moves_or_that_has_no_carrier_is_left_alone(self):
        moving = {"A": self.MOVES, "B": {("box", "Lcl Rotation", "d|Y"): frames(25, 48)}}
        for takes, records in ((moving, {}), ({"Fades": self.FADES}, None)):
            with self.subTest(takes=sorted(takes)):
                build_curve_fbx(self.path, takes, user=("opacity",), records=records)
                before = self._bytes()
                self.assertEqual(FbxMedia.hold_takes(self.path), {})
                self.assertEqual(self._bytes(), before)

    def test_holding_again_changes_nothing(self):
        build_curve_fbx(self.path, {"Fades": self.FADES}, user=("opacity",), records={})
        self.assertTrue(FbxMedia.hold_takes(self.path))
        before = self._bytes()
        self.assertEqual(FbxMedia.hold_takes(self.path), {})
        self.assertEqual(self._bytes(), before)

    def test_a_file_with_no_shots_is_held_only_where_a_record_plays_on_its_take(self):
        """A prop with nothing to play keeps no clip."""
        audio = SceneRecords.AUDIO.version
        cue = {"version": audio, "cues": [{"clip": "", "sound": "beep.wav", "start": 0.0}]}
        curve = {"clip": "", "target": "lampMat", "channel": "emission", "keys": [[0.0, 1.0, "linear"]]}
        window = {"Scene": (1 / 30, 60 / 30)}
        for records, held in (
            ({}, False),
            ({"audio": {"version": audio, "cues": []}}, False),
            ({"audio": cue}, True),
            ({"render_effects": {"version": 4, "tracks": [], "curves": [curve]}}, True),
        ):
            with self.subTest(records=sorted(records)):
                build_curve_fbx(self.path, {}, poses={"box": {"Lcl Translation": (0, 0, 0)}}, records=records)
                self.assertEqual(bool(FbxMedia.hold_takes(self.path, window, shotless=True)), held)
                self.assertEqual(FbxFile.load(self.path).take_names(), ["Scene"] if held else [])

    def test_a_file_it_cannot_read_is_left_alone(self):
        self.assertEqual(FbxMedia.hold_takes(os.path.join(self.temp.dir_path(), "gone.fbx")), {})
        with open(self.path, "w") as handle:
            handle.write("; FBX 7.4.0 project file\n")
        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING"):
            self.assertEqual(FbxMedia.hold_takes(self.path), {})


class StatePresenceTestCase(unittest.TestCase):
    """``FbxMedia.state_presence``: a written file's ``Visibility`` is the
    presence its ``render_effects`` record states, so an importer that knows
    only FBX shows an object through its fade and hides it once it is gone.

    Both hosts' scenes key a stepped visibility beside an opacity's own keys,
    on where that key's value is above 0: a fade in is 0 at its first key, so
    its object stayed hidden until the fade's end -- in every importer, an engine's
    included, which turns the property into each renderer's own switch
    (measured there, 2026-12-06). Blender's writer writes no
    visibility curve at all.
    Added: 2026-12-06"""

    #: Frames 25..48 hold the object's fade in, keyed as the hosts key it.
    LATE = {("box", "Visibility", "d|Visibility"): [(25, 0.0), (29, 0.0), (39, 1.0), (48, 1.0)]}
    MOVES = {("lid", "Lcl Translation", "d|X"): frames(1, 24)}
    WINDOWS = {"Out": (1, 24), "In": (25, 48)}

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_state_presence", policy="scoped")
        self.path = os.path.join(self.temp.dir_path(), "fades.fbx")

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _curve(clip, target, channel, *keys):
        """A record's curve, its keys' times in FRAMES, rounded as a record's
        seconds are."""
        stated = [[round(f / 30, 6), v, i] for f, v, i in keys]
        return {"clip": clip, "target": target, "channel": channel, "keys": stated}

    def _build(self, curves, takes=None, windows=None, **kw):
        record = {"version": SceneRecords.VISIBILITY.version, "tracks": [], "curves": curves}
        build_curve_fbx(
            self.path,
            takes if takes is not None else {"Out": self.MOVES, "In": self.LATE},
            windows=windows or self.WINDOWS,
            records={"render_effects": record},
            **kw,
        )
        FbxMedia.state_records(self.path, {"render_effects": json.dumps(placed({"render_effects": record})["render_effects"])})

    def _shown(self):
        """``{take: {model: [(frame, value), ...]}}`` of every Visibility."""
        found = {}
        for take, channels in FbxFile.load(self.path).take_keys(("Visibility",)).items():
            for (model, _prop, component), keys in channels.items():
                self.assertEqual(component, "d|Visibility")
                self.assertEqual({k[2] for k in keys}, {"step"}, "a switch is never a ramp")
                # Whole frames to the tick: an importer sampling at the frame
                # meets the switch there, not a frame late.
                self.assertEqual([k[0] % FRAME for k in keys], [0] * len(keys))
                found.setdefault(take, {})[model] = [(k[0] // FRAME, k[1]) for k in keys]
        return found

    def _fade(self, target="box"):
        return [
            self._curve("Out", target, "opacity", (0, 1.0, "linear"), (4, 1.0, "linear"), (14, 0.0, "linear"), (23, 0.0, "linear")),
            self._curve("In", target, "opacity", (0, 0.0, "linear"), (4, 0.0, "linear"), (14, 1.0, "linear"), (23, 1.0, "linear")),
        ]

    def test_a_fade_shows_its_object_from_its_first_rise_to_its_last_fall(self):
        self._build(self._fade())
        report = FbxMedia.state_presence(self.path)
        self.assertEqual(report, {"models": ["box"]})
        self.assertEqual(
            self._shown(),
            {
                "Out": {"box": [(1, 1.0), (15, 0.0), (24, 0.0)]},
                "In": {"box": [(25, 0.0), (29, 1.0), (48, 1.0)]},
            },
            "a take whose file keyed no visibility (Blender's) states it too",
        )

    def test_a_take_is_matched_ignoring_case(self):
        """As the record says its clips are, and an engine's join reads them."""
        fade = [dict(curve, clip=curve["clip"].upper()) for curve in self._fade()]
        self._build(fade)
        self.assertEqual(FbxMedia.state_presence(self.path), {"models": ["box"]})
        self.assertEqual(self._shown()["In"]["box"], [(25, 0.0), (29, 1.0), (48, 1.0)])

    def test_a_visibility_hides_what_its_opacity_shows(self):
        blink = self._curve("In", "box", "visibility", (0, 1.0, "step"), (6, 0.0, "step"), (9, 1.0, "step"), (23, 1.0, "linear"))
        self._build([*self._fade(), blink])
        FbxMedia.state_presence(self.path)
        self.assertEqual(
            self._shown()["In"]["box"], [(25, 0.0), (29, 1.0), (31, 0.0), (34, 1.0), (48, 1.0)]
        )

    def test_an_object_never_hidden_gains_no_curve(self):
        dims = self._curve("In", "lid", "opacity", (0, 1.0, "linear"), (23, 0.4, "linear"))
        self._build([dims], takes={"Out": self.MOVES, "In": {("lid", "Lcl Translation", "d|X"): frames(25, 48)}})
        with open(self.path, "rb") as handle:
            before = handle.read()
        self.assertEqual(FbxMedia.state_presence(self.path), {"models": []})
        with open(self.path, "rb") as handle:
            self.assertEqual(handle.read(), before)

    def test_stating_it_again_changes_nothing(self):
        self._build(self._fade())
        self.assertEqual(FbxMedia.state_presence(self.path), {"models": ["box"]})
        with open(self.path, "rb") as handle:
            before = handle.read()
        self.assertEqual(FbxMedia.state_presence(self.path), {"models": []})
        with open(self.path, "rb") as handle:
            self.assertEqual(handle.read(), before)

    def test_a_file_with_no_shots_states_it_on_its_one_take(self):
        fade = self._curve("", "grp|box", "opacity", (0, 0.0, "linear"), (4, 0.0, "linear"), (10, 1.0, "linear"), (23, 1.0, "linear"))
        self._build(
            [fade],
            takes={"Take 001": {("other", "Lcl Translation", "d|X"): frames(1, 24)}},
            windows={"Take 001": (1, 24)},
            parents={"box": "grp"},
            poses={"grp": {"Lcl Translation": (0, 0, 0)}},
        )
        self.assertEqual(FbxMedia.state_presence(self.path), {"models": ["box"]})
        self.assertEqual(self._shown(), {"Take 001": {"box": [(1, 0.0), (5, 1.0), (24, 1.0)]}})

    def test_a_fade_in_from_a_takes_first_frame_is_shown_for_all_of_it(self):
        """The file's own curve still said hidden: it is stated over, not left."""
        rise = self._curve("In", "box", "opacity", (0, 0.0, "linear"), (14, 1.0, "linear"), (23, 1.0, "linear"))
        self._build([rise])
        self.assertEqual(FbxMedia.state_presence(self.path), {"models": ["box"]})
        self.assertEqual(self._shown()["In"]["box"], [(25, 1.0), (48, 1.0)])

    def test_the_file_declares_every_object_it_gained(self):
        self._build(self._fade())
        FbxMedia.state_presence(self.path)
        fbx = FbxFile.load(self.path)
        counts = {
            c["props"][0]: next(x for x in c["children"] if x["name"] == "Count")["props"][0]
            for c in fbx.section("Definitions")["children"]
            if c["name"] == "ObjectType"
        }
        held = {}
        for record in fbx.section("Objects")["children"]:
            held[record["name"].encode()] = held.get(record["name"].encode(), 0) + 1
        self.assertEqual(counts, held)

    def test_a_target_two_objects_answer_to_is_said_not_guessed(self):
        self._build(
            self._fade("Box"),
            takes={"Out": self.MOVES, "In": {("a:Box", "Lcl Translation", "d|X"): frames(25, 48)}},
            poses={"b:Box": {"Lcl Translation": (0, 0, 0)}},
        )
        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING") as logs:
            self.assertEqual(FbxMedia.state_presence(self.path), {"models": []})
        self.assertIn("Box", logs.output[0])

    def test_a_record_of_another_version_is_refused_with_its_reason(self):
        build_curve_fbx(self.path, {"In": self.LATE}, records={"render_effects": {"version": 2, "tracks": []}})
        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING"):
            self.assertEqual(FbxMedia.state_presence(self.path), {"models": []})

    def test_a_file_without_the_record_is_never_parsed_or_written(self):
        """Each host states it on every FBX it writes. Added: 2026-12-25"""
        build_curve_fbx(self.path, {"In": self.LATE})
        with open(self.path, "rb") as fh:
            before = fh.read()
        with mock.patch.object(FbxMedia, "_load", side_effect=AssertionError("parsed")):
            self.assertEqual(FbxMedia.state_presence(self.path), {"models": []})
        with open(self.path, "rb") as fh:
            self.assertEqual(fh.read(), before)

    def test_a_hosts_step_warns_of_a_file_it_cannot_state(self):
        """The file is written: an ASCII one with the record, which this writer
        does not re-emit, is named and nothing raised. Added: 2026-12-25"""
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write('; FBX 7.7.0 project file\nP: "render_effects", "KString", "", "U", "{}"\n')
        with self.assertRaises(ValueError):
            FbxMedia.state_presence(self.path)
        log = logging.getLogger("test_state_presence")
        with self.assertLogs(log, "WARNING") as said:
            self.assertEqual(FbxMedia.state_presence(self.path, logger=log), {"models": []})
        self.assertIn(os.path.basename(self.path), said.output[0])


class MergeTakesTestCase(unittest.TestCase):
    """``merge_takes``: the takes ``FbxFile.take_layout`` calls live, as ONE take.

    No DCC merges takes on import (Maya plays the one ``FBXImportSetTake``
    names; Blender assigns the first stack per object), so a Shots Only file
    imported anywhere lost every shot but one.
    """

    T = ("cube", "Lcl Translation", "d|X")
    U = ("sphere", "Lcl Translation", "d|Z")
    LABEL_T = "cube.Lcl Translation.d|X"

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_merge", policy="scoped")
        self.dir = self.temp.dir_path()

    def tearDown(self):
        self.temp.cleanup()

    def _src(self, takes, **kwargs):
        return build_curve_fbx(os.path.join(self.dir, "takes.fbx"), takes, **kwargs)

    def _windows(self):
        """Shots Only: per-frame keys at the shots' own frames, every animated
        node in every take (still where idle), a gap-0 seam between A and B,
        a gap between B and C."""
        return {
            "A": {self.T: frames(1, 10), self.U: frames(1, 10, lambda f: 3.0)},
            "B": {self.T: frames(10, 20), self.U: frames(10, 20, lambda f: 3.0)},
            "C": {self.T: frames(30, 40), self.U: frames(30, 40, lambda f: f - 27.0)},
        }

    def test_every_key_keeps_its_time_and_a_seam_is_kept_once(self):
        src = self._src(self._windows())
        out = os.path.join(self.dir, "merged.fbx")
        report = FbxMedia.merge_takes(src, out)

        self.assertEqual(report["path"], out)
        self.assertEqual(report["take"], "Take 001")
        self.assertEqual(report["takes"], ["A", "B", "C"])
        self.assertEqual(report["channels"], 2)
        self.assertEqual(report["seams"], 2)  # frame 10, on each channel
        self.assertEqual(report["keys"], 2 * (10 + 11 + 11 - 1))
        before, after = take_keys(src), take_keys(out)
        self.assertEqual(list(after), ["Take 001"])
        for label in (self.LABEL_T, "sphere.Lcl Translation.d|Z"):
            merged = dict(after["Take 001"][label])
            union = sorted({key for take in before.values() for key in take[label]})
            self.assertEqual(sorted(merged.items()), union)
            self.assertEqual(len(merged), len(union), "a seam key written twice")

    def test_a_channel_only_a_later_take_animates_is_rewired(self):
        """B animates what the kept take A does not: a component A's curve node
        lacks (cube ty), a property A has no curve node for (cube rotation), a
        model A never animates (sphere) and a layer A does not have. Each is
        wired onto the kept take, or the drop of B takes it away."""
        takes = {
            "A": {self.T: frames(1, 10)},
            "B": {
                self.T: frames(11, 20),
                ("cube", "Lcl Translation", "d|Y"): frames(11, 20),
                ("cube", "Lcl Rotation", "d|Y"): frames(11, 20),
                self.U: frames(11, 20),
                ("cube", "Lcl Scaling", "d|X", 1): frames(11, 20, lambda f: 1.0 + f),
            },
        }
        src = self._src(takes)
        out = os.path.join(self.dir, "merged.fbx")
        report = FbxMedia.merge_takes(src, out)

        self.assertEqual(report["takes"], ["A", "B"])
        self.assertGreaterEqual(report["rewired"], 4)
        after = take_keys(out)["Take 001"]
        self.assertEqual(len(after), 5)
        for key, keys in takes["B"].items():
            label = ".".join(key[:3]) + (f" [layer {key[3]}]" if len(key) > 3 else "")
            got = dict(after[label])
            for frame, value in keys:
                self.assertEqual(got[round(frame * FRAME)], value, (label, frame))
        model = FbxFile.load(out)._take_model()
        self.assertEqual(len(model["takes"][0]["layers"]), 2)
        self.assertEqual(FbxFile.load(out).take_layout()["kind"], "single")

    def test_spans_widen_and_the_kept_take_is_current(self):
        src = self._src(self._windows())
        out = os.path.join(self.dir, "merged.fbx")
        FbxMedia.merge_takes(src, out)

        fbx = FbxFile.load(out)
        self.assertEqual(fbx.take_names(), ["Take 001"])
        stack = next(r for r in fbx.iter_objects() if r["name"] == "AnimationStack")
        spans = {p["props"][0]: p["props"][4] for p in stack["children"][0]["children"]}
        whole = (1 * FRAME, 40 * FRAME)
        self.assertEqual((spans[b"LocalStart"], spans[b"LocalStop"]), whole)
        self.assertEqual((spans[b"ReferenceStart"], spans[b"ReferenceStop"]), whole)
        takes = fbx.section("Takes")["children"]
        self.assertEqual(
            [(c["name"], c["props"][0]) for c in takes],
            [("Current", b"Take 001"), ("Take", b"Take 001")],
        )
        entry = {c["name"]: c["props"] for c in takes[1]["children"]}
        self.assertEqual(entry["FileName"], [b"Take_001.tak"])
        self.assertEqual(tuple(entry["LocalTime"]), whole)
        self.assertEqual(tuple(entry["ReferenceTime"]), whole)
        definitions = fbx.section("Definitions")["children"]
        counts = {
            c["props"][0]: c["children"][0]["props"][0]
            for c in definitions
            if c["name"] == "ObjectType"
        }
        census = fbx.objects_census()
        self.assertEqual(
            {k.decode(): v for k, v in counts.items()},
            {k: census.get(k, 0) for k in (k.decode() for k in counts)},
        )
        self.assertEqual(census["AnimationStack"], 1)

    def test_overlapping_takes_that_agree_interleave_their_keys(self):
        """Merged on request, a sparse cover and a per-frame slice share the
        slice's frames: each time is kept once, and past the slice's last key
        the curve runs on to the cover's next key along the cover's line."""
        src = self._src(
            {
                "Scene": {self.T: [(1, 0.5), (100, 50.0)]},
                "early": {self.T: frames(1, 30)},
            }
        )
        out = os.path.join(self.dir, "merged.fbx")
        report = FbxMedia.merge_takes(src, out, takes=["Scene", "early"])

        self.assertEqual((report["keys"], report["seams"]), (31, 1))
        model = FbxFile.load(out)._take_model()
        (channel,) = model["takes"][0]["channels"].values()
        curve = channel["curve"]
        self.assertEqual(curve.times, [f * FRAME for f in list(range(1, 31)) + [100]])
        for frame in (10.5, 30, 45, 60, 99):
            self.assertAlmostEqual(
                FbxFile._evaluate_curve(curve, round(frame * FRAME)), frame * 0.5
            )

    #: Maya's computed tangents as its exporter writes them: cubic keys whose
    #: slopes the importer recomputes from the neighboring keys.
    COMPUTED = {
        "spline": CUBIC | AUTO | TIME_INDEPENDENT,
        "clamped": CUBIC | AUTO | TIME_INDEPENDENT | CLAMP,
        "auto": CUBIC | AUTO | TIME_INDEPENDENT | CLAMP_PROGRESSIVE,
    }

    def test_each_take_plays_its_own_tangents_beside_a_boundary(self):
        """Bug (review 2026-10-12): a take's last key and the next take's first
        key are end keys alone, and merged each gained the other as its
        neighbor, so the importer recomputed their tangents and every edge
        segment changed shape -- auto tangents, take A at 7.5 played 8.19
        alone and 6.32 merged.
        Fixed: 2026-10-13 -- each key whose neighbors the merge changed is
        written with the slopes it plays alone (a user tangent, broken where
        its sides differ)."""
        a = [(1, 0.0), (4, 6.0), (8, 2.0), (10, 9.0)]
        b = [(14, 1.0), (17, 9.0), (20, 3.0)]
        layouts = {"gap": (a, b), "seam": (a, [(10, 9.0)] + b)}
        sampled = 0
        for kind, flag in self.COMPUTED.items():
            for layout, (keys_a, keys_b) in layouts.items():

                def spec(keys):
                    data = [(0.0, 0.0, packed_weights(), 0.0)] * len(keys)
                    return {"keys": keys, "flags": [flag] * len(keys), "data": data}

                src = self._src(
                    {"A": {self.T: spec(keys_a)}, "B": {self.T: spec(keys_b)}}
                )
                out = os.path.join(self.dir, f"merged_{kind}_{layout}.fbx")
                FbxMedia.merge_takes(src, out)
                alone = {
                    take["name"]: next(iter(take["channels"].values()))["curve"]
                    for take in FbxFile.load(src)._take_model()["takes"]
                }
                # The key-by-key union (overlapping takes) settles alike.
                self.assertEqual(
                    FbxFile._union_curves([alone["A"], alone["B"]]),
                    FbxFile._interleave_curves([alone["A"], alone["B"]]),
                )
                model = FbxFile.load(out)._take_model()
                merged = next(iter(model["takes"][0]["channels"].values()))["curve"]
                union = sorted({f for f, _v in keys_a + keys_b})
                self.assertEqual(merged.times, [f * FRAME for f in union])
                for take, keys in (("A", keys_a), ("B", keys_b)):
                    first, last = keys[0][0], keys[-1][0]
                    for step in range(int((last - first) * 4) + 1):
                        ticks = round((first + step / 4) * FRAME)
                        self.assertAlmostEqual(
                            FbxFile._evaluate_curve(merged, ticks),
                            FbxFile._evaluate_curve(alone[take], ticks),
                            delta=1e-4,
                            msg=(kind, layout, take, first + step / 4),
                        )
                        sampled += 1
        self.assertGreater(sampled, 300)

    def test_disagreeing_takes_raise_naming_take_channel_and_frame(self):
        src = self._src(
            {
                "Walk": {self.T: frames(1, 30)},
                "Run": {self.T: frames(1, 30, lambda f: f * 0.75)},
            }
        )
        out = os.path.join(self.dir, "merged.fbx")
        with self.assertRaises(ValueError) as caught:
            FbxMedia.merge_takes(src, out, takes=["Walk", "Run"])
        message = str(caught.exception)
        for part in ("Walk", "Run", self.LABEL_T, "frame 1"):
            self.assertIn(part, message)
        self.assertFalse(os.path.exists(out))

    def test_the_default_merges_the_live_takes_and_drops_the_rest(self):
        takes = self._windows()
        takes["Alt"] = {self.T: frames(1, 10, lambda f: -f)}
        src = self._src(takes)
        self.assertEqual(FbxFile.load(src).take_layout()["stash"], ["Alt"])
        out = os.path.join(self.dir, "merged.fbx")
        report = FbxMedia.merge_takes(src, out, name="Shots")

        self.assertEqual(report["takes"], ["A", "B", "C"])
        self.assertEqual(report["dropped"], ["Alt"])
        self.assertEqual(FbxFile.load(out).take_names(), ["Shots"])
        merged = dict(take_keys(out)["Shots"][self.LABEL_T])
        self.assertEqual(merged[1 * FRAME], 0.5, "Alt's motion leaked in")

    def test_one_take_merges_to_itself(self):
        src = self._src({"Clip": {self.T: frames(1, 30), self.U: frames(5, 9)}})
        out = os.path.join(self.dir, "merged.fbx")
        report = FbxMedia.merge_takes(src, out, name=None)

        self.assertEqual(
            (report["take"], report["seams"], report["rewired"]), ("Clip", 0, 0)
        )
        self.assertEqual(take_keys(out), take_keys(src))
        self.assertEqual(FbxFile.load(out).take_layout()["kind"], "single")

    def test_an_unknown_take_raises(self):
        src = self._src(self._windows())
        with self.assertRaises(ValueError) as caught:
            FbxMedia.merge_takes(src, os.path.join(self.dir, "x.fbx"), takes=["Nope"])
        self.assertIn("Nope", str(caught.exception))

    def test_in_place_merge_replaces_the_source(self):
        src = self._src(self._windows())
        FbxMedia.merge_takes(src)
        self.assertEqual(FbxFile.load(src).take_names(), ["Take 001"])
        self.assertFalse([n for n in os.listdir(self.dir) if n.endswith(".part")])

    def test_kept_takes_stay_whole_beside_the_merge(self):
        """A layout's stash rides beside the merged take, untouched, so ONE
        import carries what plays and what an importer parks (Blender makes
        an action per stack and object)."""
        takes = self._windows()
        takes["Alt"] = {self.T: frames(1, 10, lambda f: -f)}
        src = self._src(takes)
        out = os.path.join(self.dir, "merged.fbx")
        report = FbxMedia.merge_takes(src, out, keep=["Alt"])

        self.assertEqual(report["takes"], ["A", "B", "C"])
        self.assertEqual(report["dropped"], [])
        fbx = FbxFile.load(out)
        self.assertEqual(fbx.take_names(), ["Take 001", "Alt"])
        self.assertEqual(take_keys(out)["Alt"], take_keys(src)["Alt"])
        layout = fbx.take_layout()
        self.assertEqual(
            (layout["current"], layout["live"], layout["stash"]),
            ("Take 001", ["Take 001"], ["Alt"]),
        )
        self.assertEqual(fbx.objects_census()["AnimationStack"], 2)

    def test_keep_refuses_a_merged_take_its_name_or_an_unknown_take(self):
        takes = self._windows()
        takes["Alt"] = {self.T: frames(1, 10, lambda f: -f)}
        src = self._src(takes)
        out = os.path.join(self.dir, "x.fbx")
        for kwargs, part in (
            ({"keep": ["A"]}, "'A'"),
            ({"keep": ["Nope"]}, "Nope"),
            ({"keep": ["Alt"], "name": "Alt"}, "'Alt'"),
        ):
            with self.assertRaises(ValueError, msg=kwargs) as caught:
                FbxMedia.merge_takes(src, out, **kwargs)
            self.assertIn(part, str(caught.exception))
            self.assertFalse(os.path.exists(out))

    def test_a_corrupt_curve_array_is_a_value_error(self):
        """Bug (review 2026-10-12): a curve array whose zlib stream is broken
        raised ``zlib.error`` out of the merge, past the callers' ``(OSError,
        ValueError)`` fallbacks; ``FbxFile.load`` already said ValueError."""
        src = self._src(
            {"A": {self.T: frames(1, 300)}, "B": {self.T: frames(300, 600)}}
        )
        with open(src, "rb") as fh:
            data = bytearray(fh.read())
        at = data.find(b"KeyTime") + len(b"KeyTime")
        self.assertEqual(data[at : at + 1], b"l")  # an int64 array ...
        self.assertEqual(int.from_bytes(data[at + 5 : at + 9], "little"), 1)  # zlib
        for i in range(at + 15, at + 53):  # past the header, into the stream
            data[i] ^= 0xFF
        with open(src, "wb") as fh:
            fh.write(bytes(data))
        out = os.path.join(self.dir, "x.fbx")
        with self.assertRaises(ValueError):
            FbxMedia.merge_takes(src, out)
        self.assertFalse(os.path.exists(out))

    def test_a_layer_named_after_its_take_takes_the_merged_name(self):
        """Blender names each layer after its take, and its importer names an
        action ``<object>|<take>|<layer>`` once they differ -- a merged Shots
        Only file arrived as ``cube|Take 001|A``, named after one shot."""
        takes = self._windows()
        takes["Alt"] = {self.T: frames(1, 10, lambda f: -f)}
        src = self._src(takes, base_layer=lambda take: take)
        out = os.path.join(self.dir, "merged.fbx")
        FbxMedia.merge_takes(src, out, keep=["Alt"])

        fbx = FbxFile.load(out)
        layers = [
            FbxFile.display_name(r["props"][1])
            for r in fbx.iter_objects()
            if r["name"] == "AnimationLayer"
        ]
        self.assertEqual(sorted(layers), ["Alt", "Take 001"])


def encoded(image, fmt: str = "PNG") -> bytes:
    out = io.BytesIO()
    image.save(out, format=fmt)
    return out.getvalue()


class ExpandGrayscaleTestCase(unittest.TestCase):
    """``expand_grayscale`` gives every grayscale embed three colour channels.

    FBX2glTF packs a material's occlusion-roughness-metallic texture from each
    map's red, green and blue, and reads a channel the decoded image lacks as
    white. The converter-level proof is
    ``test_mesh_convert.TestGrayscaleMapsThroughTheConverter``.
    """

    def setUp(self):
        from PIL import Image

        self.temp = TempArtifacts("test_fbx_media_gray", policy="scoped")
        self.dir = self.temp.dir_path()
        self.ramp = Image.new("L", (32, 4))
        self.ramp.putdata([8 * x for _y in range(4) for x in range(32)])
        sixteen = self.ramp.convert("I").point(lambda v: v * 257).convert("I;16")
        self.gray = {
            "rough_Roughness.png": encoded(self.ramp),
            "cut_Opacity.png": encoded(self.ramp.convert("LA")),
            "bits_Mask.png": encoded(self.ramp.convert("1")),
            "deep_Height.png": encoded(sixteen),
            "ao_Ambient_Occlusion.jpg": encoded(self.ramp, "JPEG"),
        }
        self.colour = {
            "wall_Base_color.png": png_bytes((32, 4)),
            "decal_Mask.png": encoded(self.ramp.convert("P")),
            "cube.dds": b"DDS \x7c\x00\x00\x00" + b"\x00" * 200,
        }
        self.src = build_fbx(
            os.path.join(self.dir, "gray.fbx"), {**self.gray, **self.colour}
        )

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _payloads(path):
        """``{basename: embedded bytes}`` of every ``Video`` in *path*."""
        found = {}
        for record in FbxFile.load(path).iter_objects():
            fields = {child["name"]: child["props"] for child in record["children"]}
            if record["name"] == "Video" and fields.get("Content"):
                name = os.path.basename(fields["Filename"][0].decode())
                found[name] = fields["Content"][0]
        return found

    def test_each_grayscale_embed_carries_its_value_in_every_channel(self):
        from PIL import Image

        out = os.path.join(self.dir, "expanded.fbx")
        report = FbxMedia.expand_grayscale(self.src, out)
        self.assertEqual((report["images"], report["expanded"]), (8, len(self.gray)))
        payloads = self._payloads(out)
        modes = {}
        for name in self.gray:
            with Image.open(io.BytesIO(payloads[name])) as image:
                image.load()
                modes[name] = (image.format, image.mode)
                if image.format == "PNG":  # lossless: every channel IS the gray
                    red, green, blue = image.split()[:3]
                    self.assertEqual(red.tobytes(), green.tobytes(), name)
                    self.assertEqual(red.tobytes(), blue.tobytes(), name)
        self.assertEqual(
            modes,
            {
                "rough_Roughness.png": ("PNG", "RGB"),
                "cut_Opacity.png": ("PNG", "RGBA"),
                "bits_Mask.png": ("PNG", "RGB"),
                "deep_Height.png": ("PNG", "RGB"),
                "ao_Ambient_Occlusion.jpg": ("JPEG", "RGB"),
            },
        )
        for name in ("rough_Roughness.png", "cut_Opacity.png", "deep_Height.png"):
            with Image.open(io.BytesIO(payloads[name])) as image:
                # The 16-bit map full scale: 65535 is 255, not a clipped 255
                # for everything above it (Pillow's own "I" -> "L").
                self.assertEqual(
                    image.getchannel("G").tobytes(), self.ramp.tobytes(), name
                )
        # Already colour, or not PNG/JPEG: copied byte for byte.
        for name, data in self.colour.items():
            self.assertEqual(payloads[name], data, name)
        before, after = FbxFile.load(self.src), FbxFile.load(out)
        self.assertEqual(before.objects_census(), after.objects_census())
        self.assertEqual(before.connections(), after.connections())

    def test_a_file_with_no_grayscale_embed_is_not_written(self):
        src = build_fbx(os.path.join(self.dir, "colour.fbx"), self.colour)
        out = os.path.join(self.dir, "unchanged.fbx")
        report = FbxMedia.expand_grayscale(src, out)
        self.assertEqual((report["images"], report["expanded"]), (3, 0))
        self.assertFalse(os.path.exists(out))


#: ``(id, name, class, parent)`` of every Model :func:`build_rigged_fbx` writes:
#: a skinned tube, the chain it is bound to, and the rig that used to drive it.
RIG_MODELS = (
    (1001, "tube_GEO", "Mesh", 0),
    (1101, "tube_RIG", "Null", 0),
    (1102, "tube_jnt_1", "LimbNode", 1101),
    (1103, "tube_jnt_2", "LimbNode", 1102),
    (1110, "tube_proxy_GRP", "Null", 1101),
    (1111, "tube_proxy_jnt_1", "LimbNode", 1110),
    (1112, "tube_proxy_jnt_2", "LimbNode", 1111),
    (1120, "tube_ik_curve", "Line", 1110),
    (1130, "tube_driver_GRP", "Null", 1101),
    (1131, "tube_driver_jnt", "LimbNode", 1130),
    (1140, "tube_tweak_CTRL_GRP", "Null", 1101),
    (1141, "tube_tweak_CTRL", "Line", 1140),
    (1150, "tube_settings_CTRL", "Line", 1101),
    (1160, "tube_marker_GRP", "Null", 1101),
    (1161, "tube_marker_GEO", "Mesh", 1160),
    (1170, "tube_aux_curve", "Line", 1101),
    (1171, "tube_aux_jnt", "LimbNode", 1101),
    (1200, "data_export", "Null", 0),
)

#: What a census of that scene names -- everything but the tube, its bind chain
#: and the aux curve -- including four nodes the file itself must refuse.
RIG_SECTION = {
    "|tube_RIG|tube_proxy_GRP": "group",
    "|tube_RIG|tube_proxy_GRP|tube_proxy_jnt_1": "joint",
    "|tube_RIG|tube_proxy_GRP|tube_proxy_jnt_1|tube_proxy_jnt_2": "joint",
    "|tube_RIG|tube_proxy_GRP|tube_ik_curve": "control",
    "|tube_RIG|tube_driver_GRP": "group",
    "|tube_RIG|tube_driver_GRP|tube_driver_jnt": "joint",
    "|tube_RIG|tube_tweak_CTRL_GRP": "group",
    "|tube_RIG|tube_tweak_CTRL_GRP|tube_tweak_CTRL": "control",
    "|tube_RIG|tube_settings_CTRL": "control",
    "|tube_RIG|tube_marker_GRP": "group",
    "|tube_RIG|tube_aux_jnt": "joint",
    "|data_export": "locator",
}


def build_rigged_fbx(path: str, curve_pose: bool = False, **records) -> str:
    """A skinned tube with the rig that drove it, laid out as Maya writes one.

    The mesh is skinned to ``tube_jnt_1/2``. The apparatus: a proxy chain
    under a group, the IK curve (skinned to ``tube_driver_jnt``), a tweak
    control in its offset group, animated proxy and tweak, a proxy joint in
    the bind pose. Four named nodes the file itself must keep: a control wired
    to a material (an object the writer does not own), a group holding a mesh,
    a joint deforming a curve that stays (``tube_aux_curve`` is not named) and
    the ``data_export`` carrier holding a scene record. *curve_pose* adds the
    IK curve's own bind pose, holding the curve alone -- Maya writes one per
    skinCluster. *records* are on the carrier too, by their keys.
    """

    def p(*values):
        return ("P", list(values), [])

    objects, connections = [], []
    for oid, name, kind, parent in RIG_MODELS:
        props = []
        if name == "data_export":
            props.append(p(b"animation", b"KString", b"", b"U", b"{}"))
            props.extend(p(key.encode(), b"KString", b"", b"U", json.dumps(value).encode()) for key, value in records.items())
        objects.append(
            (
                "Model",
                [oid, name.encode() + b"\x00\x01Model", kind.encode()],
                [("Version", [I32(232)], []), ("Properties70", [], props)],
            )
        )
        connections.append(("C", [b"OO", oid, parent], []))
        if kind in ("Null", "LimbNode"):
            attribute = oid + 3000
            objects.append(
                (
                    "NodeAttribute",
                    [attribute, b"\x00\x01NodeAttribute", kind.encode()],
                    [],
                )
            )
            connections.append(("C", [b"OO", attribute, oid], []))
        else:
            geometry = oid + 1000
            objects.append(
                (
                    "Geometry",
                    [geometry, b"\x00\x01Geometry", kind.encode()],
                    [],
                )
            )
            connections.append(("C", [b"OO", geometry, oid], []))

    def skin(skin_id, geometry, influences):
        objects.append(("Deformer", [skin_id, b"\x00\x01Deformer", b"Skin"], []))
        connections.append(("C", [b"OO", skin_id, geometry], []))
        for index, influence in enumerate(influences, 1):
            cluster = skin_id + index
            objects.append(
                ("Deformer", [cluster, b"\x00\x01SubDeformer", b"Cluster"], [])
            )
            connections.append(("C", [b"OO", cluster, skin_id], []))
            connections.append(("C", [b"OO", influence, cluster], []))

    skin(7001, 2001, [1102, 1103])  # the tube, on its bind chain
    skin(7120, 2120, [1131])  # the IK curve, on the driver joint
    skin(7170, 2170, [1171])  # a curve that stays, on a named joint

    objects.append(("Material", [5150, b"ctrl\x00\x01Material", b""], []))
    connections.append(("C", [b"OO", 5150, 1150], []))

    objects += [
        ("AnimationStack", [100, b"Take 001\x00\x01AnimStack", b""], []),
        ("AnimationLayer", [200, b"BaseLayer\x00\x01AnimLayer", b""], []),
    ]
    connections.append(("C", [b"OO", 200, 100], []))
    for node, target in ((300, 1111), (301, 1141), (302, 1102)):
        curve = node + 100
        objects += [
            ("AnimationCurveNode", [node, b"R\x00\x01AnimCurveNode", b""], []),
            ("AnimationCurve", [curve, b"\x00\x01AnimCurve", b""], []),
        ]
        connections += [
            ("C", [b"OO", node, 200], []),
            ("C", [b"OP", node, target, b"Lcl Rotation"], []),
            ("C", [b"OP", curve, node, b"d|X"], []),
        ]

    pose_nodes = [
        (
            "PoseNode",
            [],
            [("Node", [member], []), ("Matrix", [Doubles([1.0] * 16)], [])],
        )
        for member in (1001, 1102, 1103, 1111)
    ]
    objects.append(
        (
            "Pose",
            [6000, b"BindPose\x00\x01Pose", b"BindPose"],
            [
                ("Type", [b"BindPose"], []),
                ("Version", [I32(100)], []),
                ("NbPoseNodes", [I32(len(pose_nodes))], []),
            ]
            + pose_nodes,
        )
    )
    if curve_pose:
        objects.append(
            (
                "Pose",
                [6001, b"tube_ik_curveSkin\x00\x01Pose", b"BindPose"],
                [
                    ("Type", [b"BindPose"], []),
                    ("Version", [I32(100)], []),
                    ("NbPoseNodes", [I32(1)], []),
                    (
                        "PoseNode",
                        [],
                        [("Node", [1120], []), ("Matrix", [Doubles([1.0] * 16)], [])],
                    ),
                ],
            )
        )

    counts = {}
    for kind, _props, _children in objects:
        counts[kind] = counts.get(kind, 0) + 1
    definitions = (
        "Definitions",
        [],
        [("Version", [I32(100)], []), ("Count", [I32(sum(counts.values()))], [])]
        + [
            ("ObjectType", [kind.encode()], [("Count", [I32(n)], [])])
            for kind, n in counts.items()
        ],
    )
    roots = [
        definitions,
        ("Objects", [], objects),
        ("Connections", [], connections),
        _takes_section({"Take 001": (0, 46186158000)}),
    ]
    return _write_fbx(path, roots)


class DropApparatusTestCase(unittest.TestCase):
    """``drop_apparatus`` removes what a census named and the file agrees on."""

    DROPPED = {1110, 1111, 1112, 1120, 1130, 1131, 1140, 1141}

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_rig", policy="scoped")
        self.dir = self.temp.dir_path()
        self.src = build_rigged_fbx(os.path.join(self.dir, "rigged.fbx"))

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _models(fbx):
        return {
            record["props"][0]
            for record in fbx.iter_objects()
            if record["name"] == "Model"
        }

    def test_the_apparatus_goes_with_everything_only_it_owns(self):
        out = os.path.join(self.dir, "lean.fbx")
        report = FbxMedia.drop_apparatus(self.src, out, section=RIG_SECTION)
        self.assertEqual(report["models"], len(self.DROPPED))
        self.assertEqual(report["kinds"], {"control": 2, "group": 3, "joint": 3})
        fbx = FbxFile.load(out)
        self.assertEqual(self._models(fbx), {m[0] for m in RIG_MODELS} - self.DROPPED)
        # Six attributes, the IK curve's and the tweak's geometry, the curve's
        # skin and its cluster, and the proxy's and the tweak's animation. The
        # bind joint's curve node, the layer and the mesh's skin all stay.
        self.assertEqual(
            report["objects"],
            {
                "Model": 8,
                "NodeAttribute": 6,
                "Geometry": 2,
                "Deformer": 2,
                "AnimationCurveNode": 2,
                "AnimationCurve": 2,
            },
        )
        census = fbx.objects_census()
        self.assertEqual(census["AnimationCurveNode"], 1)
        self.assertEqual(census["AnimationLayer"], 1)
        self.assertEqual(census["Deformer"], 3 + 2)  # both surviving skins
        gone = set(self.DROPPED) | {3000 + m for m in self.DROPPED if m != 1120}
        gone |= {2120, 2141, 7120, 7121, 300, 301, 400, 401}
        self.assertTrue(gone.isdisjoint({c[1] for c in fbx.connections()}))
        self.assertTrue(gone.isdisjoint({c[2] for c in fbx.connections()}))
        self.assertEqual(
            report["connections"],
            len(FbxFile.load(self.src).connections()) - len(fbx.connections()),
        )
        # The bind pose loses the proxy joint's entry and is recounted.
        pose = next(r for r in fbx.iter_objects() if r["name"] == "Pose")
        members = [
            c["children"][0]["props"][0]
            for c in pose["children"]
            if c["name"] == "PoseNode"
        ]
        self.assertEqual(members, [1001, 1102, 1103])
        self.assertEqual(
            [c["props"][0] for c in pose["children"] if c["name"] == "NbPoseNodes"],
            [3],
        )
        # Definitions agree with the objects left.
        definitions = fbx.section("Definitions")["children"]
        counts = {
            c["props"][0].decode(): c["children"][0]["props"][0]
            for c in definitions
            if c["name"] == "ObjectType"
        }
        self.assertEqual({k: v for k, v in counts.items() if v}, census)
        total = [c["props"][0] for c in definitions if c["name"] == "Count"][0]
        self.assertEqual(total, sum(census.values()))

    def test_the_file_refuses_what_it_can_see_must_stay(self):
        report = FbxMedia.drop_apparatus(
            self.src, os.path.join(self.dir, "lean.fbx"), section=RIG_SECTION
        )
        # A control wired to a material, a group holding a mesh, a joint
        # deforming a curve nobody named, and the carrier of a scene record.
        self.assertEqual(
            report["refused"],
            ["data_export", "tube_aux_jnt", "tube_marker_GRP", "tube_settings_CTRL"],
        )

    def test_a_node_a_scene_record_names_stays(self):
        """A reader binds a record's names in the file. Bug: a shadow's contact and the light it falls from are
        locators, one of them constrained as a rig's helper is, and both left the file: the engine drew the shadow
        where it lay, moved by nothing.
        Fixed: 2026-12-26"""
        shadows = {"planes": [{"name": "body_shadow", "source": "tube_tweak_CTRL", "contact": "rig|ns:tube_driver_GRP"}]}
        src = build_rigged_fbx(os.path.join(self.dir, "shaded.fbx"), shadows=shadows)
        plain, shaded = (
            FbxMedia.drop_apparatus(path, os.path.join(self.dir, "lean.fbx"), section=RIG_SECTION) for path in (self.src, src)
        )
        kept = set(shaded["refused"]) - set(plain["refused"])
        self.assertLessEqual({"tube_tweak_CTRL", "tube_driver_GRP"}, kept)
        self.assertGreater(shaded["models"], 0, "what no record names still goes")

    def test_a_curve_influence_stays_while_its_curve_does(self):
        section = {
            k: v for k, v in RIG_SECTION.items() if not k.endswith("tube_ik_curve")
        }
        section = {k: v for k, v in section.items() if "proxy_GRP" not in k}
        report = FbxMedia.drop_apparatus(
            self.src, os.path.join(self.dir, "lean.fbx"), section=section
        )
        self.assertIn("tube_driver_jnt", report["refused"])
        self.assertIn("tube_driver_GRP", report["refused"])
        self.assertEqual(report["kinds"], {"control": 1, "group": 1})

    def test_a_bind_pose_it_empties_goes_with_its_members(self):
        """Maya writes a bind pose per skin, and the IK curve's holds the curve
        alone. The drop took the curve and kept its pose with no members --
        and Maya's importer, handed empty bind poses, bound the skins that
        stayed at the wrong pose: 6 of the 7 production wire looms 97-327 cm
        off, each exact once the seven emptied poses were gone (2026-10-17).
        An emptied pose goes, with its count; a pose that keeps a member
        stays.
        Added: 2026-10-17"""
        src = build_rigged_fbx(os.path.join(self.dir, "poses.fbx"), curve_pose=True)
        out = os.path.join(self.dir, "lean.fbx")
        report = FbxMedia.drop_apparatus(src, out, section=RIG_SECTION)
        fbx = FbxFile.load(out)
        poses = [r["props"][0] for r in fbx.iter_objects() if r["name"] == "Pose"]
        self.assertEqual(poses, [6000], "the emptied pose shipped")
        self.assertEqual(report["objects"].get("Pose"), 1)
        census = fbx.objects_census()
        definitions = fbx.section("Definitions")["children"]
        counts = {
            c["props"][0].decode(): c["children"][0]["props"][0]
            for c in definitions
            if c["name"] == "ObjectType"
        }
        self.assertEqual({k: v for k, v in counts.items() if v}, census)
        total = [c["props"][0] for c in definitions if c["name"] == "Count"][0]
        self.assertEqual(total, sum(census.values()))

    def test_nothing_to_drop_writes_nothing(self):
        out = os.path.join(self.dir, "same.fbx")
        for section in ({}, {"|elsewhere|ghost_CTRL": "control"}):
            report = FbxMedia.drop_apparatus(self.src, out, section=section)
            self.assertEqual(report["models"], 0)
            self.assertFalse(os.path.exists(out))

    def test_dropping_again_changes_nothing(self):
        FbxMedia.drop_apparatus(self.src, section=RIG_SECTION)  # in place
        self.assertFalse(os.path.exists(self.src + ".part"))
        out = os.path.join(self.dir, "again.fbx")
        report = FbxMedia.drop_apparatus(self.src, out, section=RIG_SECTION)
        self.assertEqual(report["models"], 0)
        self.assertFalse(os.path.exists(out))


def build_carrier_fbx(
    path: str,
    channels,
    media=None,
    definitions=True,
    others=None,
    parents=None,
    scene_info=None,
    materials=(),
    takes=(),
    models=(),
) -> str:
    """An FBX shaped like a Scene Exporter's: a mesh, a ``data_export`` carrier
    holding *channels* ``{record key: payload}`` as user properties, and the
    material media *media* ``{name: bytes}`` (each Video wired to a Texture).
    *definitions* writes the ``Definitions`` counts the SDK writes. *others*
    ``{carrier name: channels}`` are further carriers written AHEAD of the
    scene's own (a module's ``NS:data_export``, a stray ``data_export1``);
    *parents* ``{carrier name: group name}`` wires one of them under a group
    Model of that name (a grouped module's own ``data_export``). *scene_info*
    ``{name: text}`` writes the header's ``SceneInfo`` rows, as every writer
    does (Maya's, Blender's). *materials* and *takes* name the file's
    ``Material`` and ``AnimationStack`` objects (their names alone, or a material's
    with its user properties), *models* further meshes of it."""

    def rows(held):
        return [("P", [k.encode(), b"KString", b"", b"U", json.dumps(v).encode()], []) for k, v in held.items()]

    def carrier(uid, name, held):
        label = name.encode() + b"\x00\x01Model"
        return ("Model", [uid, label, b"Null"], [("Properties70", [], rows(held))])

    extra = [
        carrier(2001 + i, name, held)
        for i, (name, held) in enumerate((others or {}).items())
    ]
    objects = [
        ("Model", [1001, b"Crate\x00\x01Model", b"Mesh"], []),
        *extra,
        carrier(1002, "data_export", channels),
        *(
            ("Material", [4001 + i, name.encode() + b"\x00\x01Material", b""], [("Properties70", [], rows(held))] if held else [])
            for i, (name, held) in enumerate((entry, None) if isinstance(entry, str) else entry for entry in materials)
        ),
        *(("AnimationStack", [5001 + i, name.encode() + b"\x00\x01AnimStack", b""], []) for i, name in enumerate(takes)),
    ]
    groups = {}
    for i, group in enumerate(dict.fromkeys((parents or {}).values())):
        groups[group] = 3001 + i
        objects.append(("Model", [3001 + i, group.encode() + b"\x00\x01Model", b"Null"], []))
    under = {
        record[1][0]: groups[(parents or {})[name]]
        for record, name in zip(extra, (others or {}))
        if name in (parents or {})
    }
    media_objects, media_connections = _media_records(media or {})
    named, wires = _named_models(models)
    objects += media_objects + named
    connections = wires + [
        ("C", [b"OO", 1001, 0], []),
        ("C", [b"OO", 1002, 0], []),
        *(("C", [b"OO", record[1][0], under.get(record[1][0], 0)], []) for record in extra),
        *(("C", [b"OO", uid, 0], []) for uid in groups.values()),
    ] + media_connections
    roots = []
    if scene_info is not None:
        header = [("FBXHeaderVersion", [I32(1003)], []), _scene_info(scene_info)]
        roots.append(("FBXHeaderExtension", [], header))
    if definitions:
        counts = {}
        for kind, _props, _children in objects:
            counts[kind] = counts.get(kind, 0) + 1
        roots.append(
            (
                "Definitions",
                [],
                [
                    ("Version", [I32(100)], []),
                    ("Count", [I32(sum(counts.values()))], []),
                ]
                + [
                    ("ObjectType", [kind.encode()], [("Count", [I32(n)], [])])
                    for kind, n in counts.items()
                ],
            )
        )
    roots += [("Objects", [], objects), ("Connections", [], connections)]
    return _write_fbx(path, roots)


class StateRecordsTestCase(unittest.TestCase):
    """``state_records``: what a write states of the scene goes in the file it wrote,
    which holds nothing else a carrier of the scene stored. Added: 2026-12-26"""

    # An object none of these files holds, which gets no id (test_record_ids).
    LIT = {"version": 5, "objects": [{"name": "Barrel", "map": "New.exr"}]}
    OLD = {"version": 5, "objects": [{"name": "Barrel", "map": "Old.exr"}]}

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_state_records", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.path = os.path.join(self.temp.dir_path(), "scene.fbx")

    @staticmethod
    def _held(path):
        """``{carrier: {key: text}}`` as the file holds them, and its object counts."""
        with open(path, "rb") as fh:
            _version, roots, _fid, _magic = FbxMedia._load(fh.read())
        parents = FbxMedia._model_parents(roots)
        held = {}
        for name, model in FbxMedia._models(roots):
            if SceneStoreBase.is_carrier(name):
                over = parents.get(FbxMedia._scalars(model)[0])
                rows = FbxMedia._find_properties(model)
                held[f"{over}|{name}" if over else name] = {
                    head[0].decode(): head[4].decode()
                    for head in map(FbxMedia._scalars, rows.children if rows else ())
                    if head[1] == b"KString"
                }
        sections = {record.name: record for record in roots}
        stated = {
            FbxMedia._scalars(kind)[0]: FbxMedia._scalars(kind.children[0])[0]
            for kind in sections[b"Definitions"].children
            if kind.name == b"ObjectType"
        }
        found = [record.name for record in sections[b"Objects"].children]
        assert {kind: n for kind, n in stated.items() if n} == {kind: found.count(kind) for kind in set(found)}
        return held

    def _place(self):
        """The ``Lcl`` channels of the file's own carrier."""
        with open(self.path, "rb") as fh:
            _version, roots, _fid, _magic = FbxMedia._load(fh.read())
        model = dict(FbxMedia._models(roots))["data_export"]
        rows = map(FbxMedia._decoded, FbxMedia._find_properties(model).children)
        return {row[0].decode(): tuple(row[4:7]) for row in rows if row[0].startswith(b"Lcl")}

    def test_the_scenes_carrier_states_these_and_no_other(self):
        """A record it holds is replaced where it stands, one it lacks added, one the
        write states nothing of goes, one an older version spelled otherwise too; what
        a person keeps beside them stays."""
        build_carrier_fbx(
            self.path,
            {"lightmaps": self.OLD, "shadows": {"version": 5}, "lightmap_metadata": {}, "mine": "note"},
        )
        said = {"lightmaps": json.dumps(self.LIT), "audio": json.dumps({"version": 2, "tracks": []})}
        self.assertTrue(FbxMedia.state_records(self.path, said))
        self.assertEqual(self._held(self.path), {"data_export": {"mine": '"note"', **said}})
        self.assertEqual(FbxMedia.record(self.path, "lightmaps"), self.LIT)

    def test_a_modules_carrier_states_none_and_goes_once_it_holds_nothing(self):
        """One record on one carrier: what a module states is in the scene's own."""
        build_carrier_fbx(
            self.path,
            {},
            others={"MOD:data_export": {"lightmaps": self.OLD}, "data_export1": {"shadows": {}, "mine": 1}},
        )
        FbxMedia.state_records(self.path, {"lightmaps": json.dumps(self.LIT)})
        self.assertEqual(
            self._held(self.path),
            {"data_export": {"lightmaps": json.dumps(self.LIT)}, "data_export1": {"mine": "1"}},
        )

    def test_a_file_with_no_carrier_of_the_scenes_gets_one(self):
        """A group's own ``data_export`` is a module's."""
        build_carrier_fbx(self.path, {})
        FbxMedia.state_records(self.path, {})
        self.assertEqual(self._held(self.path), {}, "a bare one is not kept")
        said = {"lightmaps": json.dumps(self.LIT)}
        for _again in range(2):  # and only one
            FbxMedia.state_records(self.path, said)
            self.assertEqual(self._held(self.path), {"data_export": said})
        self.assertEqual(FbxMedia._records.PLACE, self._place(), "where a host writes a node at the origin")
        build_carrier_fbx(self.path, {})
        FbxMedia.state_records(self.path, {})
        turned = {"Lcl Rotation": (-90.0, 0.0, 0.0), "Lcl Scaling": (100.0, 100.0, 100.0)}
        FbxMedia.state_records(self.path, said, place=turned)
        self.assertEqual(self._place(), turned)
        grouped = {"data_export1": {"lightmaps": self.OLD}}
        build_carrier_fbx(self.path, {}, others=grouped, parents={"data_export1": "Module"})
        FbxMedia.state_records(self.path, said)
        self.assertEqual(self._held(self.path), {"data_export": said})

    def test_nothing_is_written_where_nothing_changes(self):
        said = {"lightmaps": json.dumps(self.LIT)}
        build_carrier_fbx(self.path, {"lightmaps": self.LIT})
        before = os.stat(self.path).st_mtime_ns
        self.assertTrue(FbxMedia.state_records(self.path, said))
        self.assertEqual(os.stat(self.path).st_mtime_ns, before)

    def test_a_write_that_fails_leaves_the_file_as_it_was(self):
        build_carrier_fbx(self.path, {"lightmaps": self.OLD})
        with open(self.path, "rb") as fh:
            before = fh.read()
        with mock.patch.object(FbxMedia, "_write", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                FbxMedia.state_records(self.path, {"lightmaps": json.dumps(self.LIT)})
        with open(self.path, "rb") as fh:
            self.assertEqual(fh.read(), before)
        self.assertEqual(os.listdir(os.path.dirname(self.path)), ["scene.fbx"])

    ASCII = """; FBX 7.7.0 project file
FBXHeaderExtension:  {
	FBXVersion: 7700
}
Objects:  {
	NodeAttribute: 11, "NodeAttribute::", "Null" {
		TypeFlags: "Null"
	}
	Model: 1, "Model::Crate", "Mesh" {
		Version: 232
		Properties70:  {
			P: "lightmaps", "KString", "", "U", "an artist's own"
		}
	}
	Model: 2, "Model::data_export", "Null" {
		Version: 232
		Properties70:  {
			P: "InheritType", "enum", "", "",1
			P: "lightmaps", "KString", "", "U", "{&quot;version&quot;: 1}"
			P: "shadows", "KString", "", "U", "{}"
			P: "mine", "KString", "", "U", "a &quot;note&quot;"
		}
		Shading: T
	}
	Model: 3, "Model::MOD:data_export", "Null" {
		Version: 232
		Properties70:  {
			P: "lightmaps", "KString", "", "U", "{}"
		}
	}
}
Connections:  {
	;Model::Crate, Model::RootNode
	C: "OO",1,0
	C: "OO",2,0
	C: "OO",3,0
	C: "OO",11,2
}
"""

    def _ascii(self, text):
        with open(self.path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        return text

    def _read(self):
        with open(self.path, encoding="utf-8", newline="") as fh:
            return fh.read()

    def test_an_ascii_file_states_them_in_its_text(self):
        """A person's export dialog writes one with a checkbox."""
        said = {"lightmaps": '{"version": 4}', "audio": '{"version": 2}', "mine": 'a "note"'}
        row = '\t\t\tP: "%s", "KString", "", "U", "%s"\n'
        for end in ("\n", "\r\n"):
            with self.subTest(end=end):
                text = self._ascii(self.ASCII.replace("\n", end)).replace("\r", "")
                self.assertTrue(FbxMedia.state_records(self.path, said))
                want = text.replace("{&quot;version&quot;: 1}", "{&quot;version&quot;: 4}")
                want = want.replace(row % ("shadows", "{}"), "").replace(row % ("lightmaps", "{}"), "")
                note = row % ("mine", "a &quot;note&quot;")
                want = want.replace(note, note + row % ("audio", "{&quot;version&quot;: 2}"))
                self.assertEqual(self._read(), want.replace("\n", end))

    def test_an_ascii_file_with_no_carrier_gets_one(self):
        start, stop = self.ASCII.index("\tModel: 2,"), self.ASCII.index("\tModel: 3,")
        self._ascii((self.ASCII[:start] + self.ASCII[stop:]).replace('\tC: "OO",2,0\n', ""))
        FbxMedia.state_records(self.path, {"lightmaps": '{"version": 4}'})
        text = self._read()
        node = re.search(r'\tModel: (\d+), "Model::data_export", "Null" \{\n(.*?)\n\t\}', text, re.S)
        self.assertIn('P: "lightmaps", "KString", "", "U", "{&quot;version&quot;: 4}"', node[2])
        self.assertIn(f'\tC: "OO",{node[1]},0\n', text)
        self.assertEqual(text.count('P: "lightmaps"'), 2, "the artist's stays")

    def test_a_file_of_fbx_2010_is_left_and_said(self):
        self._ascii("; FBX 6.1.0 project file\nFBXHeaderExtension:  {\n\tFBXVersion: 6100\n}\n")
        before = self._read()
        with self.assertLogs("pythontk", level="WARNING") as said:
            self.assertFalse(FbxMedia.state_records(self.path, {"lightmaps": "{}"}))
        self.assertIn("as they were last saved", said.output[0])
        self.assertEqual(self._read(), before)


class EmbedTestCase(unittest.TestCase):
    """``embed`` / ``embed_dependencies``: an FBX deliverable carries every file
    its scene records name by file name, so nothing ships beside it.

    The form is the one an engine's FBX importer was MEASURED to hand back (2022.3
    and 6000.3, 2026-10-05): a bare ``Video`` with ``Content`` and no Texture
    or connection is extracted by ``ModelImporter.ExtractTextures`` byte for
    byte under its file name -- EXR, HDR, 8- and 16-bit PNG, WAV alike -- and
    leaves every material as authored.
    """

    LIGHTMAPS = {
        "version": 4,
        "objects": [
            {"name": "Crate", "map": "Room_Lightmap.exr", "scaleOffset": [1.0, 1.0, 0.0, 0.0], "hierarchy": ["Crate"]},
            {"name": "Shelf", "map": "Room_Lightmap.exr", "scaleOffset": [1.0, 1.0, 0.0, 0.0], "hierarchy": ["Shelf"]},
            {"name": "Lamp", "map": "Lamp_Lightmap.exr", "scaleOffset": [1.0, 1.0, 0.0, 0.0], "hierarchy": ["Lamp"]},
        ],
        "probe": {"map": "Room_Probe.exr", "position": [0, 1, 2], "box": None},
    }
    SHADOWS = {
        "version": 4,
        "planes": [
            {
                "name": "Box_shadow",
                "horizon": {"texture": "Box_horizon.png", "size": 64},
                "silhouette": {
                    "texture": "Box_shadow.png",
                    "atlas": {"texture": "shadow_atlas_horizon.png", "rect": [1, 1, 0, 0]},
                    "draw": False,
                },
            }
        ],
    }
    #: What the records above name, in record order, the shared atlas once.
    NAMED = [
        "Room_Lightmap.exr",
        "Lamp_Lightmap.exr",
        "Room_Probe.exr",
        "Box_shadow.png",
        "shadow_atlas_horizon.png",
        "Box_horizon.png",
    ]

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_embed", policy="scoped")
        self.dir = self.temp.dir_path()
        self.maps = os.path.join(self.dir, "sourceimages")
        os.makedirs(self.maps)
        # Distinct bytes per file, so a payload proves which file it came from.
        self.files = {
            name: name.encode() * 40 + bytes(range(256))
            for name in self.NAMED
            if name != "Box_shadow.png"
        }
        for name, data in self.files.items():
            with open(os.path.join(self.maps, name), "wb") as fh:
                fh.write(data)
        # The silhouette rides the plane's MATERIAL, as an Embed Media export
        # writes it.
        self.silhouette = png_bytes((16, 16), "RGBA")
        self.src = build_carrier_fbx(
            os.path.join(self.dir, "deliverable.fbx"),
            {"lightmaps": self.LIGHTMAPS, "shadows": self.SHADOWS},
            media={"Box_shadow.png": self.silhouette},
        )

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _videos(path):
        """``{Video id: {field: first prop}}`` of every Video in *path*."""
        found = {}
        for record in FbxFile.load(path).iter_objects():
            if record["name"] != "Video":
                continue
            fields = {c["name"]: c["props"] for c in record["children"]}
            found[record["props"][0]] = {
                k: v[0] if v else None for k, v in fields.items()
            }
        return found

    @staticmethod
    def _counts(path):
        """``(Definitions Count, {ObjectType: Count})`` of *path*."""
        section = FbxFile.load(path).section("Definitions")
        total, kinds = None, {}
        for child in section["children"]:
            if child["name"] == "Count":
                total = child["props"][0]
            elif child["name"] == "ObjectType":
                kinds[child["props"][0].decode()] = next(
                    c["props"][0] for c in child["children"] if c["name"] == "Count"
                )
        return total, kinds

    def test_dependencies_are_the_file_names_the_records_name(self):
        self.assertEqual(FbxMedia.dependencies(self.src), self.NAMED)
        # No records: nothing named.
        bare = build_carrier_fbx(os.path.join(self.dir, "bare.fbx"), {})
        self.assertEqual(FbxMedia.dependencies(bare), [])

    def test_dependencies_read_every_carrier_and_skip_what_is_not_a_name(self):
        """A referenced module ships its own ``NS:data_export``; a malformed
        channel, a blank name or a folder-qualified one (an older manifest)
        must not stop the rest being read."""
        legacy = {"objects": [{"name": "A", "map": "C:/bake/Old.exr"}, {"name": "B"}]}
        path = build_carrier_fbx(
            os.path.join(self.dir, "two.fbx"), {"lightmaps": self.LIGHTMAPS}
        )
        other = build_carrier_fbx(
            os.path.join(self.dir, "legacy.fbx"),
            {"lightmaps": legacy, "shadows": "not json {"},
        )
        self.assertEqual(
            FbxMedia.dependencies(path),
            ["Room_Lightmap.exr", "Lamp_Lightmap.exr", "Room_Probe.exr"],
        )
        self.assertEqual(FbxMedia.dependencies(other), ["Old.exr"])

    def test_the_scenes_own_carrier_names_a_file_before_any_other(self):
        """Names compare without case, so the first carrier read spells a name
        for all: a stray ``data_export1`` (an older manifest an import left)
        written ahead of the scene's own named ``Room_LightMap.exr``, and the
        embed resolved THAT spelling -- on a case-folding volume, the stale
        same-named atlas the scene had stopped reading. The scene's own
        carrier is read first, as the GLB applier reads it."""
        stale = {
            "version": 1,
            "objects": [{"name": "Crate", "map": "ROOM_LIGHTMAP.exr"}],
        }
        path = build_carrier_fbx(
            os.path.join(self.dir, "stray.fbx"),
            {"lightmaps": self.LIGHTMAPS},
            others={"data_export1": {"lightmaps": stale}},
        )
        self.assertEqual(
            FbxMedia.dependencies(path),
            ["Room_Lightmap.exr", "Lamp_Lightmap.exr", "Room_Probe.exr"],
        )

    def test_a_record_of_its_name_on_another_node_is_no_record(self):
        """A property named as a record on a node that is no carrier is an
        artist's -- Maya's FBX exporter writes every custom string attribute as
        a user property -- and no reader takes it: not the materials reader
        (``MeshConvert._carried_record``), not an engine's importer, so
        not ``record`` / ``records`` / ``dependencies`` either, which read it
        (review, 2026-10-31). Added: 2026-10-31"""
        lamp = {"version": 1, "materials": []}
        path = build_carrier_fbx(
            os.path.join(self.dir, "artist.fbx"),
            {"shadows": self.SHADOWS},
            others={"Lamp_geo": {"materials": lamp, "lightmaps": self.LIGHTMAPS}},
        )
        self.assertIsNone(FbxMedia.record(path, "materials"))
        self.assertEqual(FbxMedia.records(path, ["materials", "lightmaps"]), {})
        self.assertEqual(
            FbxMedia.dependencies(path),
            ["Box_shadow.png", "shadow_atlas_horizon.png", "Box_horizon.png"],
        )
        # A module's carrier and a numbered copy are carriers.
        numbered = build_carrier_fbx(
            os.path.join(self.dir, "numbered.fbx"), {}, others={"NS:data_export1": {"materials": lamp}}
        )
        self.assertEqual(FbxMedia.record(numbered, "materials"), lamp)

    #: A referenced module's lightmaps as that module was last exported
    #: alone: its own spelling of each name (no namespace), a probe.
    MODULE_LIGHTMAPS = {
        "version": 1,
        "objects": [
            {"name": "ModA", "map": "ModA_Module.exr", "scaleOffset": [1.0, 1.0, 0.0, 0.0], "hierarchy": ["ModA"]},
            {"name": "ModB", "map": "ModB_Module.exr", "scaleOffset": [1.0, 1.0, 0.0, 0.0], "hierarchy": ["ModB"]},
        ],
        "probe": {"map": "Module_Probe.exr", "position": [0, 0, 0]},
    }

    def test_a_module_record_the_scenes_own_shadows_names_nothing(self):
        """A reader takes each record from the scene's own carrier and reads
        a module's only where the scene's carries none (an engine's
        importer, the GLB applier) -- so a module's copy
        beside the scene's names no file the deliverable needs: its maps
        were embedded no reader reads, or failed the verifier when not found
        (BACKLOG 2026-10-09). Added: 2026-10-17"""
        path = build_carrier_fbx(
            os.path.join(self.dir, "assembly.fbx"),
            {"lightmaps": self.LIGHTMAPS},
            others={
                "MOD:ModA": {},
                "MOD:data_export": {"lightmaps": self.MODULE_LIGHTMAPS},
            },
        )
        self.assertEqual(
            FbxMedia.dependencies(path),
            ["Room_Lightmap.exr", "Lamp_Lightmap.exr", "Room_Probe.exr"],
        )

    def test_a_module_record_names_only_the_nodes_the_file_carries(self):
        """Read alone, a module's record is that module's whole bake, whatever
        the export set: an assembly export that left ``MOD:ModB`` out shipped
        its map. Only an entry whose node the file carries names a file
        (exact, else by namespace-stripped leaf -- the appliers' rule: the
        module spells ``ModA``, the file carries ``MOD:ModA``), and a module
        record none of whose nodes ships names nothing, its probe included:
        no reader binds it. Added: 2026-10-17"""
        partial = build_carrier_fbx(
            os.path.join(self.dir, "partial.fbx"),
            {},
            others={
                "MOD:ModA": {},
                "MOD:data_export": {"lightmaps": self.MODULE_LIGHTMAPS},
            },
        )
        self.assertEqual(
            FbxMedia.dependencies(partial), ["ModA_Module.exr", "Module_Probe.exr"]
        )
        shadows = {
            "version": 3,
            "planes": [{"name": "ModB_shadow", "silhouette": {"texture": "ModB_shadow.png"}}],
        }
        left_out = build_carrier_fbx(
            os.path.join(self.dir, "left_out.fbx"),
            {},
            others={
                "MOD:data_export": {
                    "lightmaps": self.MODULE_LIGHTMAPS,
                    "shadows": shadows,
                }
            },
        )
        self.assertEqual(FbxMedia.dependencies(left_out), [])
        # The scene's own record is the export's to scope (its producer does):
        # read as written, a node the fixture lacks included.
        own = build_carrier_fbx(os.path.join(self.dir, "own.fbx"), {"shadows": shadows})
        self.assertEqual(FbxMedia.dependencies(own), ["ModB_shadow.png"])

    def test_embed_adds_each_file_as_media_named_by_its_file_name(self):
        out = os.path.join(self.dir, "out.fbx")
        paths = [
            os.path.join(self.maps, n) for n in ("Room_Probe.exr", "Box_horizon.png")
        ]
        before = self._videos(self.src)
        report = FbxMedia.embed(self.src, out, files=paths)
        self.assertEqual(report["embedded"], ["Room_Probe.exr", "Box_horizon.png"])
        self.assertEqual(report["present"], [])
        self.assertEqual(
            report["bytes"], sum(len(self.files[n]) for n in report["embedded"])
        )
        added = {k: v for k, v in self._videos(out).items() if k not in before}
        self.assertEqual(len(added), 2)
        for fields in added.values():
            name = fields["RelativeFilename"].decode()
            # The bare file name: the deliverable names no folder.
            self.assertEqual(fields["Filename"].decode(), name)
            self.assertEqual(fields["Content"], self.files[name])
        # Media no material uses: nothing is wired to them, and every other
        # object and connection is the file's own.
        self.assertEqual(
            FbxFile.load(out).connections(), FbxFile.load(self.src).connections()
        )
        census = FbxFile.load(out).objects_census()
        self.assertEqual(
            census, {**FbxFile.load(self.src).objects_census(), "Video": 3}
        )
        total, kinds = self._counts(out)
        self.assertEqual((total, kinds["Video"]), (self._counts(self.src)[0] + 2, 3))
        # The source is left as it was.
        self.assertEqual(self._videos(self.src), before)

    def test_a_refused_promotion_strands_no_part_and_keeps_the_file(self):
        """The rewrite is written beside its target and promoted onto it.

        Production (2026-10-07): a sync client still reading a 218 MB FBX it
        had just seen change refused that replace, the embed was lost -- the
        file shipped without its lightmaps -- and its 228 MB ``.part`` stayed
        in the synced export folder, one per pass per run. A refusal must
        leave the target exactly as it was and take its ``.part`` with it.
        Added: 2026-10-07
        """
        from unittest import mock

        from pythontk.file_utils._file_utils import FileUtils

        with open(self.src, "rb") as fh:
            before = fh.read()
        refusal = PermissionError(13, "held by another process", self.src, 32)
        with mock.patch.object(FileUtils, "replace_file", side_effect=refusal):
            with self.assertRaises(PermissionError):
                FbxMedia.embed(
                    self.src, files=[os.path.join(self.maps, "Room_Probe.exr")]
                )
        strays = [n for n in os.listdir(self.dir) if n.endswith(".part")]
        self.assertEqual(strays, [], f"partial file left behind: {strays}")
        with open(self.src, "rb") as fh:
            self.assertEqual(fh.read(), before)

    def test_a_name_the_file_already_embeds_is_not_embedded_twice(self):
        """The silhouette is the plane material's own map: already inside."""
        out = os.path.join(self.dir, "out.fbx")
        elsewhere = os.path.join(self.dir, "BOX_SHADOW.png")
        with open(elsewhere, "wb") as fh:
            fh.write(b"another copy")
        report = FbxMedia.embed(self.src, out, files=[elsewhere])
        self.assertEqual(
            (report["embedded"], report["present"]), ([], ["BOX_SHADOW.png"])
        )
        self.assertFalse(os.path.exists(out), "nothing to add, nothing written")

    def test_embedding_again_changes_nothing(self):
        paths = [os.path.join(self.maps, n) for n in self.files]
        FbxMedia.embed(self.src, files=paths)  # in place
        with open(self.src, "rb") as fh:
            first = fh.read()
        report = FbxMedia.embed(self.src, files=paths)
        self.assertEqual(report["embedded"], [])
        self.assertEqual(sorted(report["present"]), sorted(self.files))
        with open(self.src, "rb") as fh:
            self.assertEqual(fh.read(), first)
        self.assertFalse([n for n in os.listdir(self.dir) if n.endswith(".part")])

    def test_a_video_type_is_declared_when_the_file_had_none(self):
        src = build_carrier_fbx(os.path.join(self.dir, "plain.fbx"), {})
        out = os.path.join(self.dir, "plain_out.fbx")
        FbxMedia.embed(src, out, files=[os.path.join(self.maps, "Room_Probe.exr")])
        total, kinds = self._counts(out)
        self.assertEqual((total, kinds.get("Video")), (self._counts(src)[0] + 1, 1))
        # And a file with no Definitions at all still takes the media.
        bare = build_carrier_fbx(
            os.path.join(self.dir, "nodefs.fbx"), {}, definitions=False
        )
        report = FbxMedia.embed(bare, files=[os.path.join(self.maps, "Room_Probe.exr")])
        self.assertEqual(report["embedded"], ["Room_Probe.exr"])
        self.assertEqual(
            [r["name"] for r in FbxMedia.embedded(bare)], ["Room_Probe.exr"]
        )

    def test_media_ids_are_new_and_the_same_for_the_same_name(self):
        """Stable across re-exports (a diff of two deliverables shows content,
        not renumbering), and never an id the file already uses."""
        path = os.path.join(self.maps, "Room_Probe.exr")
        a, b = os.path.join(self.dir, "a.fbx"), os.path.join(self.dir, "b.fbx")
        FbxMedia.embed(self.src, a, files=[path])
        FbxMedia.embed(self.src, b, files=[path])
        taken = {r["props"][0] for r in FbxFile.load(self.src).iter_objects()}
        new_a = set(self._videos(a)) - set(self._videos(self.src))
        self.assertEqual(new_a, set(self._videos(b)) - set(self._videos(self.src)))
        self.assertFalse(new_a & taken)

    def test_embed_dependencies_resolves_each_named_file_where_the_host_keeps_it(self):
        """Search folders in order first (the host's own answer, as the GLB
        appliers take it), the FBX's folder last; a name the materials already
        embed is left; a name found nowhere is reported and warned."""
        stale = os.path.join(self.dir, "Room_Lightmap.exr")  # beside the FBX
        with open(stale, "wb") as fh:
            fh.write(b"an older atlas of the same name")
        beside = os.path.join(self.dir, "Lamp_Lightmap.exr")
        os.replace(os.path.join(self.maps, "Lamp_Lightmap.exr"), beside)
        os.remove(os.path.join(self.maps, "shadow_atlas_horizon.png"))
        empty = os.path.join(self.dir, "empty")
        os.makedirs(empty)
        out = os.path.join(self.dir, "out.fbx")
        with self.assertLogs(
            "pythontk.file_utils.mesh_convert.fbx_media", "WARNING"
        ) as logs:
            report = FbxMedia.embed_dependencies(
                self.src, out, search_dirs=[empty, "", self.maps]
            )
        self.assertEqual(report["named"], self.NAMED)
        self.assertEqual(
            report["embedded"],
            [
                "Room_Lightmap.exr",
                "Lamp_Lightmap.exr",
                "Room_Probe.exr",
                "Box_horizon.png",
            ],
        )
        self.assertEqual(report["present"], ["Box_shadow.png"])
        self.assertEqual(report["missing"], ["shadow_atlas_horizon.png"])
        self.assertIn("shadow_atlas_horizon.png", "\n".join(logs.output))
        payloads = {
            f["RelativeFilename"].decode(): f["Content"]
            for f in self._videos(out).values()
        }
        self.assertEqual(payloads["Room_Lightmap.exr"], self.files["Room_Lightmap.exr"])
        self.assertEqual(payloads["Lamp_Lightmap.exr"], self.files["Lamp_Lightmap.exr"])
        self.assertEqual(payloads["Box_shadow.png"], self.silhouette)

    def test_the_materials_records_maps_ride_in_like_the_other_records(self):
        """A map the ``materials`` record names that Maya's FBX exporter leaves
        out -- an openPBRSurface's: the FBX knows no slot of it -- reached
        neither an engine nor a GLB built from the file (2026-10-31, a Scene
        Exporter deliverable). The pass embeds it as it does a lightmap,
        resolved through the same folders; one the material already embeds is
        left, one found nowhere is reported; each name once, though two
        materials share it. Added: 2026-10-31"""
        own = png_bytes((4, 4), "RGBA")
        with open(os.path.join(self.maps, "OP_Base.png"), "wb") as fh:
            fh.write(b"an openPBR colour map" + bytes(range(256)))

        from pythontk.core_utils.engines.scene_export.material_record import (
            MaterialFamilies,
        )

        def entry(name, **maps):
            return {
                "name": name, "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0,
                "roughnessFactor": 0.5, "emissiveFactor": [1.0, 1.0, 1.0],
                "alphaMode": "OPAQUE", **maps,
            }

        record = MaterialFamilies.payload(
            [
                entry("OP_mat", baseColorTexture="OP_Base.png", normalTexture="OP_Gone.png"),
                entry("SS_mat", baseColorTexture="SS_Own.png", emissiveTexture="OP_Base.png"),
            ]
        )
        src = build_carrier_fbx(
            os.path.join(self.dir, "materials.fbx"),
            {"lightmaps": self.LIGHTMAPS, "materials": record},
            media={"SS_Own.png": own},
        )
        named = ["OP_Base.png", "OP_Gone.png", "SS_Own.png"] + self.NAMED[:3]
        self.assertEqual(FbxMedia.dependencies(src), named)
        out = os.path.join(self.dir, "out.fbx")
        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING"):
            report = FbxMedia.embed_dependencies(src, out, search_dirs=[self.maps])
        self.assertEqual(report["named"], named)
        self.assertIn("OP_Base.png", report["embedded"])
        self.assertEqual(report["present"], ["SS_Own.png"])
        self.assertEqual(report["missing"], ["OP_Gone.png"])
        # What the GLB applier reads a map off the file by (_apply_fbx_materials).
        read = os.path.join(self.dir, "read")
        os.makedirs(read)
        got = FbxMedia.extract(out, read, ["OP_Base.png", "SS_Own.png"])
        with open(got["OP_Base.png"], "rb") as fh:
            self.assertEqual(fh.read(), b"an openPBR colour map" + bytes(range(256)))
        with open(got["SS_Own.png"], "rb") as fh:
            self.assertEqual(fh.read(), own)

    def test_the_producers_packed_image_rides_in_from_the_pack_store(self):
        """The packed metal / roughness image is a delivery file: the
        producer writes it into the pack store, in no scene folder, and the
        pass embeds it from there by its file name -- over a stale file of the
        name a scene folder holds (one an older export wrote beside its
        maps). Added: 2026-11-05"""
        from PIL import Image

        from pythontk.core_utils.engines.scene_export.material_record import (
            MaterialFamilies,
        )

        sources = os.path.join(self.dir, "sources")
        os.makedirs(sources)
        rough = os.path.join(sources, "Crate_Roughness.png")
        Image.new("L", (4, 4), 60).save(rough)
        with open(os.path.join(self.maps, "Crate_ORM.png"), "wb") as fh:
            fh.write(b"a stale pack beside the maps")
        record = MaterialFamilies.payload(
            [MaterialFamilies.entry("pbr", "Crate_mat", {}, {"roughness": rough})],
            pack=MaterialFamilies.pack_metallic_roughness,
        )
        src = build_carrier_fbx(os.path.join(self.dir, "packed.fbx"), {"materials": record})
        out = os.path.join(self.dir, "out.fbx")
        report = FbxMedia.embed_dependencies(src, out, search_dirs=[self.maps])
        self.assertEqual(report["embedded"], ["Crate_ORM.png"])
        self.assertEqual(os.listdir(sources), ["Crate_Roughness.png"])
        read = os.path.join(self.dir, "read")
        os.makedirs(read)
        got = FbxMedia.extract(out, read, ["Crate_ORM.png"])
        with open(got["Crate_ORM.png"], "rb") as fh, open(
            MaterialFamilies.packed_file("Crate_ORM.png"), "rb"
        ) as packed:
            self.assertEqual(fh.read(), packed.read())

    def test_another_writes_pack_never_rides_into_this_one(self):
        """The pack memo is the latest write's: in one long session, scene
        A's packed ``Wood_ORM.png`` never rides into scene B, whose record
        names its own ``Wood_ORM.png`` (an authored ORM in B's folder) --
        B's producer (``MaterialFamilies.export_record``) starts the memo
        afresh. Added: 2026-11-08"""
        from PIL import Image

        from pythontk.core_utils.engines.scene_export.export_snapshot import (
            ExportContext,
        )
        from pythontk.core_utils.engines.scene_export.material_record import (
            MaterialFamilies,
        )

        a = os.path.join(self.dir, "scene_a")
        b = os.path.join(self.dir, "scene_b")
        os.makedirs(a)
        os.makedirs(b)
        rough = os.path.join(a, "Wood_Roughness.png")
        Image.new("L", (4, 4), 60).save(rough)
        MaterialFamilies.export_record(
            ExportContext(),
            [MaterialFamilies.entry("pbr", "Wood_A", {}, {"roughness": rough})],
            lambda: [],
            pack=MaterialFamilies.pack_metallic_roughness,
        )
        self.assertIsNotNone(MaterialFamilies.packed_file("Wood_ORM.png"))
        # Scene B: its own ORM, authored, bound as it is.
        own = os.path.join(b, "Wood_ORM.png")
        Image.new("RGB", (4, 4), (255, 10, 20)).save(own)
        record = MaterialFamilies.export_record(
            ExportContext(),
            [
                MaterialFamilies.entry(
                    "pbr", "Wood_B", {}, {"roughness": own, "metallic": own}
                )
            ],
            lambda: [],
            pack=MaterialFamilies.pack_metallic_roughness,
        )
        self.assertEqual(MaterialFamilies.texture_files(record.payload), ["Wood_ORM.png"])
        src = build_carrier_fbx(
            os.path.join(self.dir, "b.fbx"), {"materials": record.payload}
        )
        out = os.path.join(self.dir, "out.fbx")
        report = FbxMedia.embed_dependencies(src, out, search_dirs=[b])
        self.assertEqual(report["embedded"], ["Wood_ORM.png"])
        read = os.path.join(self.dir, "read")
        os.makedirs(read)
        got = FbxMedia.extract(out, read, ["Wood_ORM.png"])
        with open(got["Wood_ORM.png"], "rb") as fh, open(own, "rb") as authored:
            self.assertEqual(fh.read(), authored.read(), "scene B's own ORM")

    def test_a_map_the_folders_miss_rides_in_from_the_path_its_statement_gives(self):
        """A map only the ``materials`` record states (an openPBRSurface's,
        a usdPreviewSurface's: Maya's FBX writer writes them bare) rode in
        only from the folders searched, though the write's statement gives
        its path (``sources``): kept outside the project and the scene's
        folder, the FBX and its GLB shipped without it (measured
        2026-12-09). The path is the last resort: a folder's copy of the
        name still wins. Added: 2026-12-09"""
        from pythontk.core_utils.engines.scene_export.export_snapshot import (
            ExportContext,
        )
        from pythontk.core_utils.engines.scene_export.material_record import (
            MaterialFamilies,
        )

        elsewhere = os.path.join(self.dir, "elsewhere")
        os.makedirs(elsewhere)
        base = os.path.join(elsewhere, "Far_Base.png")
        normal = os.path.join(elsewhere, "Far_Normal.png")
        for path in (base, normal):
            with open(path, "wb") as fh:
                fh.write(b"the scene's own " + os.path.basename(path).encode())
        with open(os.path.join(self.maps, "Far_Normal.png"), "wb") as fh:
            fh.write(b"a folder's copy")
        record = MaterialFamilies.export_record(
            ExportContext(),
            [
                MaterialFamilies.entry(
                    "pbr", "Far_mat", {}, {"baseColor": base, "normal": normal}
                )
            ],
            lambda: [],
            pack=MaterialFamilies.pack_metallic_roughness,
        )
        src = build_carrier_fbx(
            os.path.join(self.dir, "far.fbx"), {"materials": record.payload}
        )
        out = os.path.join(self.dir, "out.fbx")
        report = FbxMedia.embed_dependencies(src, out, search_dirs=[self.maps])
        self.assertEqual(report["missing"], [])
        self.assertEqual(sorted(report["embedded"]), ["Far_Base.png", "Far_Normal.png"])
        read = os.path.join(self.dir, "read")
        os.makedirs(read)
        got = FbxMedia.extract(out, read, ["Far_Base.png", "Far_Normal.png"])
        with open(got["Far_Base.png"], "rb") as fh:
            self.assertEqual(fh.read(), b"the scene's own Far_Base.png")
        with open(got["Far_Normal.png"], "rb") as fh:
            self.assertEqual(fh.read(), b"a folder's copy", "a folder's copy wins")

    def test_a_name_the_folders_miss_is_found_under_the_walk_root(self):
        """The folders a host records can lag the disk; the root it keeps its
        files under is walked for what they miss, and the warning names that
        root alone -- the folder list it once printed buried the one name
        that mattered. Two same-named copies are never guessed between.
        Added: 2026-10-14"""
        root = os.path.join(self.dir, "root")
        deep = os.path.join(root, "a", "b")
        os.makedirs(deep)
        os.replace(
            os.path.join(self.maps, "Room_Probe.exr"),
            os.path.join(deep, "Room_Probe.exr"),
        )
        for twin in ("x", "y"):
            os.makedirs(os.path.join(root, twin))
            with open(os.path.join(root, twin, "shadow_atlas_horizon.png"), "wb") as fh:
                fh.write(b"twin")
        os.remove(os.path.join(self.maps, "shadow_atlas_horizon.png"))
        out = os.path.join(self.dir, "out.fbx")
        log = "pythontk.file_utils.mesh_convert.fbx_media"
        with self.assertLogs(log, "DEBUG") as logs:
            report = FbxMedia.embed_dependencies(
                self.src, out, search_dirs=[self.maps], walk_root=root
            )
        self.assertIn("Room_Probe.exr", report["embedded"])
        self.assertEqual(report["missing"], ["shadow_atlas_horizon.png"])
        (warning,) = [r for r in logs.records if r.levelname == "WARNING"]
        text = warning.getMessage()
        self.assertIn(root, text)
        self.assertIn("subfolders", text)
        self.assertIn("2 same-named", text)
        self.assertNotIn(self.maps, text, "the folder list is the full log's")
        debug = "\n".join(
            r.getMessage() for r in logs.records if r.levelname == "DEBUG"
        )
        self.assertIn(self.maps, debug)

    def test_a_dependency_goes_in_under_the_records_spelling(self):
        """The name is the join key: an engine looks the extracted copy up by the
        record's name, and a case-insensitive disk can find the file under
        another spelling."""
        if not os.path.exists(os.path.join(self.maps, "ROOM_PROBE.EXR")):
            self.skipTest("case-sensitive file system")
        os.replace(
            os.path.join(self.maps, "Room_Probe.exr"),
            os.path.join(self.maps, "ROOM_PROBE.EXR"),
        )
        out = os.path.join(self.dir, "out.fbx")
        report = FbxMedia.embed_dependencies(self.src, out, search_dirs=[self.maps])
        self.assertIn("Room_Probe.exr", report["embedded"])
        self.assertIn("Room_Probe.exr", [r["name"] for r in FbxMedia.embedded(out)])

    def test_embed_dependencies_carries_the_extra_files_a_host_names(self):
        """A record that names its files by something other than a file name
        (the audio events) hands the paths over itself."""
        sound = os.path.join(self.dir, "Footstep.wav")
        with open(sound, "wb") as fh:
            fh.write(b"RIFF....WAVE")
        out = os.path.join(self.dir, "out.fbx")
        report = FbxMedia.embed_dependencies(
            self.src, out, search_dirs=[self.maps], files=[sound]
        )
        self.assertIn("Footstep.wav", report["embedded"])
        self.assertNotIn("Footstep.wav", report["named"])
        self.assertIn("Footstep.wav", [r["name"] for r in FbxMedia.embedded(out)])

    def test_a_host_file_can_go_in_under_its_join_name(self):
        """An audio event names its track, not the track's file: the host
        hands ``(name, path)`` and the file rides under the name the consumer
        matches it by."""
        take = os.path.join(self.dir, "footstep_take3.wav")
        with open(take, "wb") as fh:
            fh.write(b"RIFF....WAVE take three")
        out = os.path.join(self.dir, "out.fbx")
        report = FbxMedia.embed_dependencies(
            self.src, out, search_dirs=[self.maps], files=[("footstep.wav", take)]
        )
        self.assertIn("footstep.wav", report["embedded"])
        got = FbxMedia.extract(out, self.dir, ["footstep.wav"])
        with open(got["footstep.wav"], "rb") as fh:
            self.assertEqual(fh.read(), b"RIFF....WAVE take three")

    # ---- the audio record's digests: what the pass embedded -------------
    # ``media`` is the SHA-256 of each audio file the FBX carries, by the
    # cue's ``sound``, the file name it is delivered under: the content an engine
    # compares a same-named sound against before it reuses one. Written by the pass that embeds, from
    # the bytes inside, so a write without it (a raw File > Export, whose
    # producer digested nothing) reads as one from before the digests, and
    # an engine extracts or binds by name as it did. Added: 2026-10-31

    AUDIO = {
        "version": 3,
        "cues": [
            {"clip": "", "sound": "footstep.wav", "time": 0.0, "offset": 0.0, "stop": 1.0},
            {"clip": "", "sound": "ghost.wav", "time": 0.5, "offset": 0.0, "stop": 1.0},
        ],
    }

    def _audio_fbx(self, payload=None):
        return build_carrier_fbx(
            os.path.join(self.dir, "audio.fbx"), {"audio": payload or self.AUDIO}
        )

    def test_embed_dependencies_digests_the_audio_it_embeds_into_the_record(self):
        take = os.path.join(self.dir, "footstep_take3.wav")
        with open(take, "wb") as fh:
            fh.write(b"RIFF....WAVE take three")
        out = os.path.join(self.dir, "out.fbx")
        FbxMedia.embed_dependencies(self._audio_fbx(), out, files=[("footstep.wav", take)])
        record = FbxMedia.record(out, "audio")
        self.assertEqual(
            record["media"],
            {"footstep.wav": hashlib.sha256(b"RIFF....WAVE take three").hexdigest()},
            "ghost has no file inside: no digest",
        )
        self.assertEqual(record["cues"], self.AUDIO["cues"])
        self.assertIsNone(FbxMedia.record(self._audio_fbx(), "audio").get("media"))

    def test_a_digest_is_of_the_bytes_inside_not_the_file_handed_over(self):
        """A name the FBX already embeds stays as it is; its digest is its own."""
        first = os.path.join(self.dir, "first.wav")
        later = os.path.join(self.dir, "later.wav")
        for path, data in ((first, b"RIFF first"), (later, b"RIFF later")):
            with open(path, "wb") as fh:
                fh.write(data)
        once = os.path.join(self.dir, "once.fbx")
        FbxMedia.embed(self._audio_fbx(), once, files=[("footstep.wav", first)])
        out = os.path.join(self.dir, "out.fbx")
        report = FbxMedia.embed_dependencies(once, out, files=[("footstep.wav", later)])
        self.assertEqual(report["embedded"], [])
        self.assertEqual(
            FbxMedia.record(out, "audio")["media"],
            {"footstep.wav": hashlib.sha256(b"RIFF first").hexdigest()},
        )

    def test_a_digest_for_a_file_no_longer_inside_is_pruned(self):
        stale = dict(self.AUDIO, media={"ghost.wav": "ab" * 32})
        src = self._audio_fbx(stale)
        before = os.path.getmtime(src)
        FbxMedia.embed_dependencies(src)
        self.assertIsNone(FbxMedia.record(src, "audio").get("media"))
        self.assertGreaterEqual(os.path.getmtime(src), before)

    def test_digesting_again_writes_nothing(self):
        take = os.path.join(self.dir, "footstep.wav")
        with open(take, "wb") as fh:
            fh.write(b"RIFF....WAVE")
        out = os.path.join(self.dir, "out.fbx")
        FbxMedia.embed_dependencies(self._audio_fbx(), out, files=[take])
        with open(out, "rb") as fh:
            written = fh.read()
        FbxMedia.embed_dependencies(out, files=[take])
        with open(out, "rb") as fh:
            self.assertEqual(fh.read(), written)

    def test_audio_sounds_names_the_files_the_cues_play(self):
        """A cue names its sound by the file the delivery carries: a host
        resolves each name to its source and hands it over (mayatk /
        blendertk ``FbxUtils.embed_dependencies``). Each name once; a blank
        name names nothing."""
        audio = {
            "version": 3,
            "cues": [
                {"clip": "Intro", "sound": "footstep.wav", "time": 0.1, "offset": 0.0, "stop": 1.1},
                {"clip": "Fight", "sound": "punch.ogg", "time": 0.3, "offset": 0.0, "stop": 1.3},
                {"clip": "Fight", "sound": "footstep.wav", "time": 0.6, "offset": 0.0, "stop": 1.6},
                {"clip": "", "sound": " ", "time": 0.0, "offset": 0.0, "stop": 1.0},
            ],
        }
        path = build_carrier_fbx(os.path.join(self.dir, "audio.fbx"), {"audio": audio})
        self.assertEqual(FbxMedia.audio_sounds(path), ["footstep.wav", "punch.ogg"])
        self.assertEqual(FbxMedia.audio_sounds(self.src), [])

    def test_audio_files_resolves_each_sound_through_the_hosts_tracks(self):
        """Each sound's stem is the host's track id: its file goes in under the
        record's own spelling, and a sound no file answers is warned and left
        out. Added: 2026-11-05"""
        audio = {
            "version": 3,
            "cues": [
                {"clip": "", "sound": "Footstep.wav", "time": 0.0, "offset": 0.0, "stop": 1.0},
                {"clip": "", "sound": "ghost.ogg", "time": 0.5, "offset": 0.0, "stop": 1.0},
            ],
        }
        path = build_carrier_fbx(os.path.join(self.dir, "audio.fbx"), {"audio": audio})
        asked = []

        def track_files(ids):
            asked.append(list(ids))
            return [("footstep.WAV", "/src/footstep_take3.wav")]

        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING") as logs:
            found = FbxMedia.audio_files(path, track_files)
        self.assertEqual(asked, [["Footstep", "ghost"]])
        self.assertEqual(found, [("Footstep.wav", "/src/footstep_take3.wav")])
        self.assertIn("ghost.ogg", " ".join(logs.output))

    def test_audio_sounds_refuses_a_record_of_another_version(self):
        """Version 2 named tracks at frames: read as cues it would name no
        file the delivery carries. Refused, warned, its fix said: the one
        sentence every reader says (``SceneRecords.accepted``). Added:
        2026-11-05"""
        v2 = {"version": 2, "fps": 24.0, "events": [{"clip": "", "frame": 0, "name": "footstep"}]}
        path = build_carrier_fbx(os.path.join(self.dir, "audio.fbx"), {"audio": v2})
        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING") as logs:
            self.assertEqual(FbxMedia.audio_sounds(path), [])
        self.assertEqual(
            [record.getMessage() for record in logs.records],
            [
                "audio.fbx: the delivery's audio record is version 2 and this reads "
                f"version {SceneRecords.AUDIO.version} only: nothing of it is read; "
                "export the delivery again"
            ],
        )

    def test_audio_sounds_reads_the_carrier_the_readers_read(self):
        """An assembly ships a stray ``data_export1`` (and a module's
        ``NS:data_export``) beside the scene's own, each holding the cues as
        last exported alone (measured on an assembly, 2026-10-13). The readers
        take ONE carrier per channel -- the scene's own, else the first met
        (the GLB applier; an engine's importer) -- and the scene's
        own record is re-derived from the whole merged scene, so the stray
        copies' cues are stale: their sounds are not shipped."""
        own = {"version": 3, "cues": [{"clip": "", "sound": "footstep.wav", "time": 0.0, "offset": 0.0, "stop": 1.0}]}
        stray = {"version": 3, "cues": [{"clip": "", "sound": "door.wav", "time": 0.1, "offset": 0.0, "stop": 1.1}]}
        assembly = build_carrier_fbx(
            os.path.join(self.dir, "assembly.fbx"),
            {"audio": own},
            others={"data_export1": {"audio": stray}},
        )
        self.assertEqual(FbxMedia.audio_sounds(assembly), ["footstep.wav"])
        modules = build_carrier_fbx(
            os.path.join(self.dir, "modules.fbx"),
            {},
            others={
                "Door:data_export": {"audio": stray},
                "Lift:data_export": {"audio": own},
            },
        )
        self.assertEqual(
            FbxMedia.audio_sounds(modules),
            ["door.wav"],
            "no record on the scene's own carrier: the first met",
        )

    def test_embed_dependencies_writes_nothing_without_records(self):
        bare = build_carrier_fbx(os.path.join(self.dir, "bare.fbx"), {})
        out = os.path.join(self.dir, "out.fbx")
        report = FbxMedia.embed_dependencies(bare, out, search_dirs=[self.maps])
        self.assertEqual(
            report,
            {"named": [], "embedded": [], "present": [], "missing": [], "bytes": 0},
        )
        self.assertFalse(os.path.exists(out))

    def test_image_passes_leave_dependency_media_alone(self):
        """``downsize`` / ``expand_grayscale`` exist for the converter, which
        reads only what a material binds: a horizon map is DATA (resized, its
        bits are lost) and an EXR is no image Pillow reads (a warning per map)."""
        from PIL import Image

        src = build_fbx(
            os.path.join(self.dir, "mat.fbx"), {"wall.png": png_bytes((512, 256))}
        )
        horizon = os.path.join(self.dir, "Big_horizon.png")
        with open(horizon, "wb") as fh:
            fh.write(png_bytes((512, 512), "RGBA"))
        gray = os.path.join(self.dir, "Mask_horizon.png")
        with open(gray, "wb") as fh:
            fh.write(encoded(Image.new("L", (8, 8), 40)))
        exr = os.path.join(self.maps, "Room_Lightmap.exr")
        FbxMedia.embed(src, files=[horizon, gray, exr])
        with open(horizon, "rb") as fh:
            original = fh.read()

        out = os.path.join(self.dir, "small.fbx")
        with self.assertNoLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING"):
            report = FbxMedia.downsize(src, out, max_size=128)
        self.assertEqual((report["images"], report["resized"]), (1, 1))
        rows = {r["name"]: r for r in FbxMedia.embedded(out)}
        self.assertEqual(rows["wall.png"]["size"], (128, 64))
        self.assertEqual(rows["Big_horizon.png"]["bytes"], len(original))
        report = FbxMedia.expand_grayscale(src, os.path.join(self.dir, "rgb.fbx"))
        self.assertEqual((report["images"], report["expanded"]), (1, 0))

    def test_dependency_media_survive_the_other_rewrites(self):
        src = build_animated_fbx(
            os.path.join(self.dir, "anim.fbx"),
            ["Take 001", "Shot_A"],
            media={"w.png": b"x"},
        )
        FbxMedia.embed(src, files=[os.path.join(self.maps, "Room_Probe.exr")])
        out = os.path.join(self.dir, "lean.fbx")
        self.assertEqual(
            FbxMedia.drop_takes(src, out, names=["Shot_A"])["takes"], ["Shot_A"]
        )
        self.assertEqual(
            [r["name"] for r in FbxMedia.embedded(out)], ["w.png", "Room_Probe.exr"]
        )

    def test_the_records_say_which_files_they_name(self):
        """The one walk every format's writer and the verifier share: each
        record declares where it names a file (``RecordSpec.files``)."""
        records = {"shadows": self.SHADOWS, "lightmaps": self.LIGHTMAPS, "unrelated": {"map": "ignored.exr"}}
        self.assertEqual(SceneRecords.named_files(records), self.NAMED)
        self.assertEqual(SceneRecords.named_files({}), [])
        self.assertEqual(SceneRecords.LIGHTMAPS.named_files({"objects": "not a list"}), [])
        self.assertEqual(
            SceneRecords.MATERIALS.named_files({"images": [{"uri": "tex/A.png"}, {"uri": "a.PNG"}, {"uri": 3}, {}]}), ["A.png"]
        )

    def test_a_named_file_handed_in_is_not_missing(self):
        """A caller that holds a record's file hands it in as *files*: the
        pass looked for it in the folders first, and warned that the FBX ships
        without the file it then embedded."""
        src = build_carrier_fbx(
            self.temp.path(extension=".fbx"),
            {"lightmaps": {"version": SceneRecords.LIGHTMAPS.version, "objects": [{"name": "Crate", "map": "Handed.exr"}]}},
        )
        handed = os.path.join(self.temp.dir_path(), "Handed.exr")
        with open(handed, "wb") as out:
            out.write(b"a bake")
        report = FbxMedia.embed_dependencies(src, files=[handed])
        self.assertEqual((report["missing"], report["embedded"]), ([], ["Handed.exr"]))

    def test_extract_dependencies_writes_the_embedded_named_files(self):
        """The reverse of the embed: what a reader of a DELIVERED FBX needs on
        disk (the GLB build's appliers join names against folders)."""
        FbxMedia.embed_dependencies(self.src, search_dirs=[self.maps])
        out = os.path.join(self.dir, "out")
        os.makedirs(out)
        written = FbxMedia.extract_dependencies(self.src, out)
        self.assertEqual(sorted(written), sorted(self.NAMED))
        for name, path in written.items():
            self.assertEqual(os.path.dirname(path), out)
            with open(path, "rb") as fh:
                data = fh.read()
            self.assertEqual(data, self.files.get(name, self.silhouette), name)
        # Only what the records name: an FBX naming nothing writes nothing.
        bare = build_fbx(os.path.join(self.dir, "bare.fbx"), {"wall.png": b"x"})
        self.assertEqual(FbxMedia.extract_dependencies(bare, out), {})

    def test_unreadable_input_raises(self):
        junk = os.path.join(self.dir, "junk.fbx")
        with open(junk, "wb") as fh:
            fh.write(b"; FBX 7.7.0 project file (ASCII)\n" * 20)
        exr = os.path.join(self.maps, "Room_Probe.exr")
        with self.assertRaises(ValueError):
            FbxMedia.embed(junk, files=[exr])
        with self.assertRaises(OSError):
            FbxMedia.embed(self.src, files=[os.path.join(self.dir, "nowhere.exr")])

    def test_embed_dependencies_leaves_a_file_that_is_no_binary_fbx_quietly(self):
        """The dependency pass runs on any delivered file (a folder deliverer
        hands it every file, so the content gate is this code's): an ASCII FBX,
        an OBJ or an empty file embeds nothing, is never written, and warns
        nothing. One with the binary magic it cannot read still raises
        (:meth:`test_a_truncated_fbx_is_a_value_error`). Added: 2026-11-04"""
        bodies = {
            "ascii.fbx": b"; FBX 7.7.0 project file (ASCII)\n" * 20,
            "scan.obj": b"v 0 0 0\n",
            "empty.fbx": b"",
        }
        for name, body in bodies.items():
            path = os.path.join(self.dir, name)
            with open(path, "wb") as fh:
                fh.write(body)
            out = os.path.join(self.dir, f"out_{name}")
            with self.subTest(name), self.assertNoLogs(
                "pythontk.file_utils.mesh_convert.fbx_media", "WARNING"
            ):
                report = FbxMedia.embed_dependencies(path, out, search_dirs=[self.maps])
                self.assertEqual(report["embedded"], [])
                self.assertEqual(report["named"], [])
                self.assertFalse(os.path.exists(out))
                with open(path, "rb") as fh:
                    self.assertEqual(fh.read(), body)

    def test_a_truncated_fbx_is_a_value_error(self):
        """A binary FBX cut short (a copy that never finished) has the magic
        but not the body: reading it raised ``struct.error``, past every
        caller that leaves an FBX it cannot re-emit as it was."""
        from pythontk.file_utils.mesh_convert.fbx_file import FBX_MAGIC

        bodies = {
            "no_version.fbx": FBX_MAGIC + b"\x01",
            "cut_header.fbx": FBX_MAGIC + struct.pack("<I", 7700) + b"\x10" * 20,
            "cut_record.fbx": FBX_MAGIC
            + struct.pack("<I", 7400)
            + struct.pack("<III", 4000, 0, 0)
            + b"\x07Objects",
        }
        for name, body in bodies.items():
            path = os.path.join(self.dir, name)
            with open(path, "wb") as fh:
                fh.write(body)
            with self.subTest(name), self.assertRaises(ValueError):
                FbxMedia.embed_dependencies(path, files=[self.src])

    def test_a_child_ending_past_its_parent_is_a_value_error(self):
        """A child record whose end lies past its parent's, still inside the
        file, parsed: its tail swallowed its siblings and the next top-level
        record, and the read went on from the parent's end as if whole -- so
        an embed wrote those bytes twice into a file that read as fine.
        Added: 2026-10-10
        """
        with open(self.src, "rb") as fh:
            data = bytearray(fh.read())
        objects = data.index(b"\x07Objects") - 24  # 7700: 24-byte headers
        child = data.index(b"\x05Model", objects) - 24
        parent_end = struct.unpack_from("<Q", data, objects)[0]
        struct.pack_into("<Q", data, child, parent_end + 8)
        corrupt = os.path.join(self.dir, "overrun.fbx")
        with open(corrupt, "wb") as fh:
            fh.write(bytes(data))
        with self.assertRaises(ValueError):
            FbxMedia.dependencies(corrupt)
        with self.assertRaises(ValueError):
            FbxMedia.embed_dependencies(corrupt, search_dirs=[self.maps])


class RecordTestCase(unittest.TestCase):
    """``record`` / ``set_record``: a scene record read and replaced in the file.

    The post-write passes that learn something the scene could not say (the
    highlight copies a GLB build draws) write it into the deliverable's own
    record, in the copy a reader applies.
    """

    OWN = {"version": 1, "objects": [{"name": "Crate", "map": "Room_Lightmap.exr"}]}
    MODULE = {"version": 1, "objects": [{"name": "Shelf", "map": "Mod_Lightmap.exr"}]}

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_record", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.dir = self.temp.dir_path()

    def _fbx(self, own=True, module=True, name="deliverable.fbx"):
        return build_carrier_fbx(
            os.path.join(self.dir, name),
            {"lightmaps": self.OWN, "shadows": {"planes": []}} if own else {},
            others={"MOD:data_export": {"lightmaps": self.MODULE}} if module else None,
        )

    def test_the_scenes_own_record_is_read_over_a_modules(self):
        self.assertEqual(FbxMedia.record(self._fbx(), "lightmaps"), self.OWN)
        self.assertEqual(
            FbxMedia.record(self._fbx(own=False), "lightmaps"), self.MODULE
        )
        self.assertIsNone(FbxMedia.record(self._fbx(module=False), "audio"))

    def test_records_reads_every_applied_record_in_one_read(self):
        """Every record a reader applies -- the scene's own copy over a
        module's -- what ``record`` gives one key at a time, in one parse of
        the file. Added: 2026-10-20"""
        self.assertEqual(
            FbxMedia.records(self._fbx()),
            {"lightmaps": self.OWN, "shadows": {"planes": []}},
        )
        self.assertEqual(
            FbxMedia.records(self._fbx(own=False)), {"lightmaps": self.MODULE}
        )
        self.assertEqual(FbxMedia.records(self._fbx(), keys=["audio"]), {})

    def test_a_carrier_under_a_group_is_its_modules_never_the_scenes(self):
        """The scene's own carrier is the root-level ``data_export``: one of
        the same name under a group is a grouped module's own, read only
        where the scene's carries no such record, its ``handoff`` never --
        though it comes first in the file (measured 2026-11-08: an assembly's
        ``Module|data_export`` was read as the scene's). Added: 2026-11-08"""
        stale = {"version": 1, "objects": [{"name": "Crate", "map": "Old_Lightmap.exr"}]}
        module = {"lightmaps": stale, "handoff": {"version": 3}, "audio": self.MODULE}
        src = build_carrier_fbx(
            os.path.join(self.dir, "grouped.fbx"),
            {"lightmaps": self.OWN},
            others={"data_export": module},
            parents={"data_export": "Module"},
        )
        self.assertEqual(FbxMedia.record(src, "lightmaps"), self.OWN)
        self.assertEqual(FbxMedia.record(src, "audio"), self.MODULE)
        self.assertIsNone(FbxMedia.record(src, "handoff"))
        self.assertEqual(
            FbxMedia.records(src, keys=["lightmaps", "handoff"]), {"lightmaps": self.OWN}
        )
        self.assertEqual(FbxMedia.dependencies(src), ["Room_Lightmap.exr"])
        owners = [
            owner
            for owner, _ in FbxFile.load(src).user_properties(
                "lightmaps", named=True, paths=True
            )
        ]
        self.assertEqual(owners, ["Module|data_export", "data_export"])

    def test_a_modules_handoff_is_never_the_files(self):
        """A ``handoff`` on a module's carrier describes that module, not the
        file (the FBX handoff's own rule): a file whose own carrier holds none
        has none, where every other record falls back to a module's copy.
        Added: 2026-10-20"""
        src = build_carrier_fbx(
            os.path.join(self.dir, "assembly.fbx"),
            {"shadows": {"planes": []}},
            others={"MOD:data_export": {"handoff": {"version": 3}, "lightmaps": self.MODULE}},
        )
        self.assertIsNone(FbxMedia.record(src, "handoff"))
        self.assertEqual(
            FbxMedia.records(src),
            {"shadows": {"planes": []}, "lightmaps": self.MODULE},
        )

    def test_reader_records_never_take_a_modules_handoff(self):
        """``FbxMedia.reader_records`` is the reader's precedence
        (``SceneStoreBase.reader_values``): a module's ``handoff`` describes
        that module, never the file, whether the file's own carrier holds one
        or not. Added: 2026-11-08"""
        rows = [
            ("MOD:data_export", "handoff", {"version": 3, "by": "module"}),
            ("MOD:data_export", "audio", self.MODULE),
        ]
        self.assertEqual(FbxMedia.reader_records(rows), {"audio": self.MODULE})
        own = rows + [("data_export", "handoff", {"version": 3, "by": "scene"})]
        self.assertEqual(
            FbxMedia.reader_records(own)["handoff"], {"version": 3, "by": "scene"}
        )

    def test_set_record_replaces_the_applied_copy_and_embeds_in_one_write(self):
        """The drawn probe's files -- its environment-only map (lightmaps v4)
        and its copies -- ride in with the record naming them."""
        src = self._fbx()
        drawn = []
        for name in ("Room_Probe_Environment.exr", "Room_Probe_Highlight1.exr"):
            drawn.append(os.path.join(self.dir, name))
            with open(drawn[-1], "wb") as fh:
                fh.write(b"highlight bytes")
        payload = dict(self.OWN, probe={
            "map": "Room_Probe.exr",
            "environment": "Room_Probe_Environment.exr",
            "highlights": [{"map": "Room_Probe_Highlight1.exr", "objects": [{"name": "Crate"}]}],
        })
        report = FbxMedia.set_record(src, "lightmaps", payload, files=drawn)
        self.assertTrue(report["replaced"])
        self.assertEqual(
            report["embedded"], ["Room_Probe_Environment.exr", "Room_Probe_Highlight1.exr"]
        )
        held = FbxMedia.record(src, "lightmaps")
        self.assertEqual(SceneRecords.LIGHTMAPS.without_ids(held), payload)
        loaded = FbxFile.load(src)
        # The other channels and the module's copy are as they were.
        carried = dict(
            (owner, json.loads(value))
            for owner, value in loaded.user_properties("lightmaps", named=True)
        )
        self.assertEqual(carried["MOD:data_export"], self.MODULE)
        self.assertEqual(
            [json.loads(v) for v in loaded.user_properties("shadows")],
            [{"planes": []}],
        )
        # The files the record now names ride in the file.
        for name in ("Room_Probe_Environment.exr", "Room_Probe_Highlight1.exr"):
            self.assertIn(name, FbxMedia.dependencies(src))
            self.assertIn(name, [e["name"] for e in FbxMedia.embedded(src)])

    def test_a_file_carrying_no_such_record_is_left_alone(self):
        src = self._fbx(own=False, module=False)
        with open(src, "rb") as fh:
            before = fh.read()
        report = FbxMedia.set_record(src, "lightmaps", self.OWN)
        self.assertFalse(report["replaced"])
        with open(src, "rb") as fh:
            self.assertEqual(fh.read(), before)


class NoteTestCase(unittest.TestCase):
    """``note`` / ``set_note``: the note at the head of the file -- the
    header's ``SceneInfo`` property ``handoff``, plain JSON text in the first
    bytes, which every importer reads past -- the one note the file holds.
    Added: 2026-12-05"""

    NOTE = {"version": 4, "instructions": "x", "assembly": [], "records": {}, "left_out": []}
    OLD = {"version": 5, "instructions": "on the node", "assembly": [], "records": {}, "left_out": []}

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_note", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.dir = self.temp.dir_path()

    def _fbx(self, scene_info=True, module=False):
        return build_carrier_fbx(
            os.path.join(self.dir, "note.fbx"),
            {"lightmaps": RecordTestCase.OWN, "handoff": self.OLD},
            others={"MOD:data_export": {"handoff": self.OLD}} if module else None,
            scene_info={"Original|ApplicationName": "Maya"} if scene_info else None,
        )

    def test_the_note_goes_to_the_head_and_no_carrier_keeps_one(self):
        src = self._fbx(module=True)
        self.assertEqual(FbxMedia.set_note(src, self.NOTE), "header")
        self.assertEqual(FbxMedia.note(src), self.NOTE)
        self.assertEqual(FbxMedia.records(src), {"lightmaps": RecordTestCase.OWN})
        loaded = FbxFile.load(src)
        self.assertEqual(loaded.user_properties("handoff"), [], "no carrier keeps a copy")
        with open(src, "rb") as fh:
            data = fh.read()
        at = data.find(b'"instructions": "x"')
        self.assertTrue(0 <= at < data.find(b"data_export"), "ahead of the scene")
        # The header's own rows are as they were.
        self.assertIn(b"Original|ApplicationName", data[:at])
        self.assertEqual(FbxMedia.set_note(src, self.NOTE), "header", "written again: the same")
        self.assertEqual(FbxMedia.note(src), self.NOTE)

    def test_a_file_written_before_states_it_on_the_scenes_carrier(self):
        self.assertEqual(FbxMedia.note(self._fbx()), self.OLD)
        self.assertIsNone(
            FbxMedia.note(build_carrier_fbx(os.path.join(self.dir, "plain.fbx"), {}))
        )

    def test_a_file_whose_header_states_no_scene_keeps_it_on_the_carrier(self):
        """No ``SceneInfo`` (a writer of ours always finds one): the note
        replaces the scene's carrier's copy, where a released file holds it."""
        src = self._fbx(scene_info=False)
        self.assertEqual(FbxMedia.set_note(src, self.NOTE), "node")
        self.assertEqual(FbxMedia.note(src), self.NOTE)
        plain = build_carrier_fbx(os.path.join(self.dir, "plain.fbx"), {})
        self.assertEqual(FbxMedia.set_note(plain, self.NOTE), "")
        self.assertIsNone(FbxMedia.note(plain))


class DropRecordsTestCase(unittest.TestCase):
    """``drop_records``: the scene's data node out of a written FBX, with the
    files only its records name -- what Export Scene Data Node off ships.
    Added: 2026-12-07"""

    NOTE = {"version": 4, "instructions": "x", "assembly": [], "records": {"lightmaps": 9}, "left_out": ["audio: none sent", "lods: a level is missing"]}

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_plain", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.dir = self.temp.dir_path()

    def _delivery(self, others=None, parents=None):
        """A delivery: a module's carrier beside the scene's, a material's map,
        a lightmap and a probe no texture samples, the note at the head."""
        src = build_carrier_fbx(
            os.path.join(self.dir, "room.fbx"),
            {"lightmaps": RecordTestCase.OWN},
            media={"wood.png": b"wood"},
            others=others or {"MOD:data_export": {"lods": {"version": 2, "groups": []}}},
            parents=parents,
            scene_info={"Original|ApplicationName": "Maya"},
        )
        lightmap = os.path.join(self.dir, "Room_Lightmap.exr")
        with open(lightmap, "wb") as fh:
            fh.write(b"light")
        FbxMedia.embed(src, files=[lightmap])
        FbxMedia.set_note(src, self.NOTE)
        return src

    def test_every_carrier_goes_with_the_files_only_a_record_names(self):
        src = self._delivery()
        self.assertEqual(FbxMedia.drop_records(src), ["lightmaps", "lods"])
        self.assertEqual(FbxMedia.records(src), {})
        loaded = FbxFile.load(src)
        self.assertEqual(self._models(loaded), ["Crate"])
        self.assertEqual([m["name"] for m in FbxMedia.embedded(src)], ["wood.png"])
        counts = {
            c["props"][0].decode(): c["children"][0]["props"][0]
            for c in loaded.section("Definitions")["children"]
            if c["name"] == "ObjectType"
        }
        self.assertEqual({k: v for k, v in counts.items() if v}, loaded.objects_census())
        note = FbxMedia.note(src)
        self.assertEqual(note["records"], {})
        self.assertEqual(
            note["left_out"],
            ["audio: none sent", "records (lightmaps, lods): excluded by the exporter's settings"],
        )
        self.assertEqual(FbxMedia.report(src), [], "a file its note describes")

    @staticmethod
    def _models(loaded):
        return [FbxFile.display_name(r["props"][1]) for r in loaded.iter_objects() if r["name"] == "Model"]

    def test_a_take_the_carrier_held_is_held_by_another_node(self):
        """A shot that only fades keys no node, so the carrier holds its take
        (``hold_takes``): gone with the carrier, an importer made no clip of
        it, where the same file with the node on gave one per shot. The node
        is one no take moves."""
        path = os.path.join(self.dir, "shots.fbx")
        takes = {"Moves": HoldTakesTestCase.MOVES, "Fades": HoldTakesTestCase.FADES}
        build_curve_fbx(path, takes, poses={"lamp": {"Lcl Translation": (4, 5, 6)}}, user=("opacity",), records={"lods": "{}"})

        def curves():
            return FbxFile.load(path, span_arrays=("KeyTime",)).take_curves()

        before = curves()
        FbxMedia.hold_takes(path)
        windows = FbxFile.load(path).take_windows()
        FbxMedia.drop_records(path)
        self.assertEqual(self._models(FbxFile.load(path)), ["box", "lamp"])
        self.assertEqual(FbxFile.load(path).take_windows(), windows)
        for take, held in curves().items():
            with self.subTest(take=take):
                added = {key: span for key, span in held.items() if key not in before[take]}
                self.assertEqual(list(added), [("lamp", "Lcl Translation", "d|X")])
                self.assertEqual([round(t / FRAME, 4) for t in added["lamp", "Lcl Translation", "d|X"][:2]], [round(x * 30, 4) for x in windows[take]])
        values = [
            list(next(c for c in o["children"] if c["name"] == "KeyValueFloat")["props"][0])
            for o in FbxFile.load(path, decode_arrays=FbxFile.CURVE_ARRAYS).section("Objects")["children"]
            if o["name"] == "AnimationCurve"
        ]
        self.assertEqual(values.count([4.0, 4.0]), 2, "at its rest")

    def test_a_carrier_with_content_under_it_stays_with_no_record(self):
        src = self._delivery({"Shelf": {"lods": "the artist's own"}}, {"Shelf": "MOD:data_export"})
        self.assertEqual(FbxMedia.drop_records(src), ["lightmaps"])
        loaded = FbxFile.load(src)
        self.assertEqual(self._models(loaded), ["Crate", "Shelf", "MOD:data_export"])
        self.assertEqual(len(loaded.user_properties("lods")), 1, "no carrier's: the artist's")

    def test_a_file_holding_none_is_not_written(self):
        src = build_rigged_fbx(os.path.join(self.dir, "rig.fbx"))
        FbxMedia.drop_records(src)
        before = os.stat(src).st_mtime_ns
        self.assertEqual(FbxMedia.drop_records(src), [])
        self.assertEqual(os.stat(src).st_mtime_ns, before)


class DropPrivateTestCase(unittest.TestCase):
    """``drop_private``: a host's private carrier out of a written FBX, whatever
    put a node of its name in the scene, and nothing else touched.
    Added: 2026-12-25"""

    NAME = SceneStoreBase.name(Scope.PRIVATE)
    HELD = {spec.key: "C:/a/private/folder" for spec in SceneRecords.private()}

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_private", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.dir = self.temp.dir_path()

    def _fbx(self, others, parents=None):
        src = build_carrier_fbx(
            os.path.join(self.dir, "room.fbx"),
            {"lightmaps": RecordTestCase.OWN},
            media={"wood.png": b"wood"},
            others=others,
            parents=parents,
            scene_info={"Original|ApplicationName": "Maya"},
        )
        lightmap = os.path.join(self.dir, "Room_Lightmap.exr")
        with open(lightmap, "wb") as fh:
            fh.write(b"light")
        FbxMedia.embed(src, files=[lightmap])
        FbxMedia.set_note(src, NoteTestCase.NOTE)
        return src

    def test_every_private_carrier_goes_and_the_records_that_ship_stay(self):
        held = dict(self.HELD, retired="C:/a/private/folder")
        src = self._fbx({self.NAME: held, f"{self.NAME}.001": held, f"NS:{self.NAME}": held})
        self.assertEqual(FbxMedia.drop_private(src), sorted(held))
        with open(src, "rb") as fh:
            data = fh.read()
        self.assertNotIn(b"C:/a/private/folder", data)
        self.assertNotIn(self.NAME.encode(), data)
        self.assertEqual(DropRecordsTestCase._models(FbxFile.load(src)), ["Crate", "data_export"])
        self.assertEqual(FbxMedia.records(src), {"lightmaps": RecordTestCase.OWN})
        self.assertEqual(FbxMedia.note(src), NoteTestCase.NOTE)
        self.assertEqual(
            sorted(m["name"] for m in FbxMedia.embedded(src)),
            ["Room_Lightmap.exr", "wood.png"],
            "a file only a record names is still the record's",
        )

    def test_one_with_content_under_it_stays_bare(self):
        src = self._fbx({self.NAME: self.HELD, "Shelf": {"shot_store": "the artist's own"}}, {"Shelf": self.NAME})
        self.assertEqual(FbxMedia.drop_private(src), sorted(self.HELD))
        loaded = FbxFile.load(src)
        self.assertCountEqual(DropRecordsTestCase._models(loaded), ["Crate", "Shelf", "data_export", self.NAME])
        self.assertEqual(len(loaded.user_properties("shot_store")), 1, "no carrier's: the artist's")

    def test_a_file_holding_none_is_not_written(self):
        src = self._fbx({"MOD:data_export": {"lods": {"version": 2, "groups": []}}})
        before = os.stat(src).st_mtime_ns
        self.assertEqual(FbxMedia.drop_private(src), [])
        self.assertEqual(os.stat(src).st_mtime_ns, before)

    def test_the_folder_an_old_bakes_marker_names_goes_and_the_marker_stays(self):
        """A referenced object keeps the marker an older bake wrote, its map's
        folder in it: no write edits a reference, so the file is cleaned."""
        old = {"map": "Room.exr", "uv_set": "map1", "dir": "C:/a/private/folder"}
        kept = {"map": "Lid.exr", "uv_set": "map1"}
        src = self._fbx({"Shelf": {"lightmapInfo": old, "dir": "theirs"}, "Lid": {"lightmapInfo": kept}})
        self.assertEqual(FbxMedia.drop_private(src), ["lightmapInfo.dir"])
        with open(src, "rb") as fh:
            self.assertNotIn(b"C:/a/private/folder", fh.read())
        markers = [json.loads(v) for v in FbxFile.load(src).user_properties("lightmapInfo")]
        del old["dir"]
        self.assertCountEqual(markers, [old, kept])
        self.assertEqual(FbxMedia.records(src), {"lightmaps": RecordTestCase.OWN})
        before = os.stat(src).st_mtime_ns
        self.assertEqual(FbxMedia.drop_private(src), [])
        self.assertEqual(os.stat(src).st_mtime_ns, before)

    def test_an_empty_file_holds_none(self):
        src = os.path.join(self.dir, "empty.fbx")
        open(src, "wb").close()
        self.assertEqual(FbxMedia.drop_private(src), [])

    def test_an_ascii_file_that_holds_one_is_said(self):
        """This writer re-emits no ASCII file, so the person is told."""
        src = os.path.join(self.dir, "ascii.fbx")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write('; FBX 7.7.0 project file\nObjects: { Model: 1, "Model::%s", "Null" { } }\n' % self.NAME)
        with self.assertLogs("pythontk", "WARNING") as said:
            self.assertEqual(FbxMedia.drop_private(src), [])
        self.assertIn("ascii.fbx", said.output[0])

    def test_a_file_of_fbx_2010_that_holds_one_is_said(self):
        """FBX 6 (an exporter's FBX 2010) names its models, which this writer does
        not read: the step raised, and a File > Export shipped the private text
        behind a traceback. Measured 2026-12-25 on Maya's own file."""
        marker = '{"map": "Room.exr", "dir": "C:/a/private/folder"}'
        for name, held in (("node", self.NAME), ("marker", "lightmapInfo " + marker), ("none", "Shelf")):
            src = os.path.join(self.dir, f"{name}.fbx")
            with open(src, "wb") as fh:
                fh.write(FBX_MAGIC + struct.pack("<I", 6100) + held.encode() + b"\0" * 64)
            before = os.stat(src).st_mtime_ns
            with self.subTest(name):
                if name == "none":
                    with self.assertNoLogs("pythontk", "WARNING"):
                        self.assertEqual(FbxMedia.drop_private(src), [])
                else:
                    with self.assertLogs("pythontk", "WARNING") as said:
                        self.assertEqual(FbxMedia.drop_private(src), [])
                    self.assertIn("FBX 2011", said.output[0])
                self.assertEqual(os.stat(src).st_mtime_ns, before)
        with self.assertRaisesRegex(ValueError, "FBX 2010"):
            FbxMedia.drop_records(src)


class DocumentTestCase(unittest.TestCase):
    """``document`` / ``set_document``: a JSON document at the head of the file
    under a name of its own, beside the note's. Added: 2026-12-06"""

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_document", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.dir = self.temp.dir_path()

    def _fbx(self, name="doc.fbx", scene_info=True):
        return build_carrier_fbx(
            os.path.join(self.dir, name),
            {"lightmaps": RecordTestCase.OWN},
            scene_info={"Original|ApplicationName": "a test"} if scene_info else None,
        )

    def test_it_is_held_at_the_head_beside_the_note(self):
        src = self._fbx()
        self.assertIsNone(FbxMedia.document(src, "transfer"))
        data = {"scene": {"fps": 24.0}, "names": ["caf\u00e9"], "none": None}
        self.assertTrue(FbxMedia.set_document(src, "transfer", data))
        FbxMedia.set_note(src, NoteTestCase.NOTE)
        self.assertEqual(FbxMedia.document(src, "transfer"), data)
        self.assertEqual(FbxMedia.note(src), NoteTestCase.NOTE)
        self.assertEqual(FbxMedia.records(src), {"lightmaps": RecordTestCase.OWN}, "the scene's own are as they were")
        self.assertTrue(FbxMedia.set_document(src, "transfer", {"scene": {}}))
        self.assertEqual(FbxMedia.document(src, "transfer"), {"scene": {}}, "replaced, not added")
        self.assertEqual(FbxMedia.note(src), NoteTestCase.NOTE)

    def test_an_unchanged_document_writes_nothing(self):
        src = self._fbx()
        FbxMedia.set_document(src, "transfer", [1, 2])
        before = os.stat(src).st_mtime_ns
        self.assertTrue(FbxMedia.set_document(src, "transfer", [1, 2]))
        self.assertEqual(os.stat(src).st_mtime_ns, before)
        other = os.path.join(self.dir, "copy.fbx")
        self.assertTrue(FbxMedia.set_document(src, "transfer", [1, 2], dst=other))
        self.assertEqual(FbxMedia.document(other, "transfer"), [1, 2])

    def test_what_cannot_be_held_leaves_the_file_as_it_was(self):
        src = self._fbx()
        with open(src, "rb") as fh:
            before = fh.read()
        with self.assertRaises(TypeError):
            FbxMedia.set_document(src, "transfer", {"a": object()})
        bare = self._fbx("bare.fbx", scene_info=False)
        self.assertFalse(FbxMedia.set_document(bare, "transfer", {}))
        self.assertIsNone(FbxMedia.document(bare, "transfer"))
        with open(src, "rb") as fh:
            self.assertEqual(fh.read(), before)
        text = os.path.join(self.dir, "text.fbx")
        with open(text, "w") as fh:
            fh.write("; FBX 7.4.0 project file")
        with self.assertRaises(ValueError):
            FbxMedia.document(text, "transfer")


class ExtractTestCase(unittest.TestCase):
    """``extract``: named media out of the file, byte for byte."""

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_extract", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.dir = self.temp.dir_path()

    def test_each_named_file_the_fbx_embeds_is_written_under_the_asked_spelling(self):
        from PIL import Image

        color = encoded(Image.new("RGB", (8, 8), (200, 10, 10)))
        rough = encoded(Image.new("L", (8, 8), 77))
        src = build_stingray_fbx(
            os.path.join(self.dir, "maps.fbx"),
            {"color": ("Crate_BaseColor.png", color), "roughness": ("Crate_Roughness.png", rough)},
        )
        out = os.path.join(self.dir, "out")
        os.makedirs(out)
        written = FbxMedia.extract(src, out, ["crate_basecolor.png", "Missing.png"])
        self.assertEqual(list(written), ["crate_basecolor.png"])
        with open(written["crate_basecolor.png"], "rb") as fh:
            self.assertEqual(fh.read(), color)

    def test_two_objects_that_embed_one_name_hold_neither(self):
        """The format guide: a reader joins a name to an embedded file as to
        a GLB's view, and two objects whose files join one name hold neither,
        their bytes alike or not. Neither is written, each name the tie
        holds is said once, and an object holding no bytes is no holder."""
        src = build_fbx(
            os.path.join(self.dir, "twins.fbx"),
            {"Wall.png": b"one", "wall.PNG": b"two", "Floor.png": b"same", "FLOOR.png": b"same", "Roof.png": Raw(b""), "roof.png": b"four"},
        )
        out = os.path.join(self.dir, "out")
        os.makedirs(out)
        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING") as caught:
            written = FbxMedia.extract(src, out, ["wall.png", "Floor.png", "floor.PNG", "Roof.png"])
        self.assertEqual(list(written), ["Roof.png"])
        self.assertEqual(os.listdir(out), ["Roof.png"])
        with open(written["Roof.png"], "rb") as fh:
            self.assertEqual(fh.read(), b"four")
        self.assertEqual(len(caught.output), 1, caught.output)
        self.assertIn("wall.png (2 objects), Floor.png (2 objects)", caught.output[0])

    def test_a_file_is_named_by_the_one_field_the_guide_names_for_its_kind(self):
        """The format guide: an embedded file's name is the last segment of a
        Video's ``RelativeFilename`` or of an Audio's ``RelPath``. A
        ``Filename`` or ``Path`` that differs names nothing a reader binds,
        and a Video with an empty ``RelativeFilename`` names no file. (Videos
        were named by their ``Filename``, Audio by its ``Path``.)"""

        def p(key, value):
            return ("P", [key, b"KString", b"XRefUrl", b"", value], [])

        def video(oid, filename, relative, payload):
            return (
                "Video",
                [oid, b"clip\x00\x01Video", b"Clip"],
                [
                    ("Filename", [filename], []),
                    ("RelativeFilename", [relative], []),
                    ("Content", [Raw(payload)], []),
                ],
            )

        objects = [
            video(9001, b"C:/src/a.png", b"maps/b.png", b"bee"),
            video(9002, b"C:/src/c.png", b"", b"sea"),
            (
                "Audio",
                [9003, b"clip\x00\x01Audio", b"Clip"],
                [
                    ("Properties70", [], [p(b"Path", b"C:/src/d.wav"), p(b"RelPath", b"e.wav")]),
                    ("Content", [Raw(b"RIFF e")], []),
                ],
            ),
        ]
        src = _write_fbx(os.path.join(self.dir, "fields.fbx"), [("Objects", [], objects)])
        out = os.path.join(self.dir, "out")
        os.makedirs(out)
        written = FbxMedia.extract(src, out, ["a.png", "b.png", "c.png", "d.wav", "e.wav"])
        self.assertEqual(sorted(written), ["b.png", "e.wav"])
        with open(written["e.wav"], "rb") as fh:
            self.assertEqual(fh.read(), b"RIFF e")


class FbxFileMaterialsTestCase(unittest.TestCase):
    """``FbxFile.materials``: each material's model, properties and files."""

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_materials", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.dir = self.temp.dir_path()

    def test_each_slot_names_the_file_its_texture_reads(self):
        from PIL import Image

        src = build_stingray_fbx(
            os.path.join(self.dir, "mat.fbx"),
            {
                "color": ("Crate_BaseColor.png", encoded(Image.new("RGB", (4, 4), (9, 9, 9)))),
                "emissive": ("Crate_Emissive.png", encoded(Image.new("RGB", (4, 4), (255, 0, 0)))),
            },
            props={"base_color": (0.5, 0.5, 0.5), "emissive_intensity": 0.75},
        )
        (material,) = FbxFile.load(src).materials()
        self.assertEqual(material["name"], "orm")
        self.assertEqual(material["shading_model"], "unknown")
        self.assertEqual(
            material["textures"],
            {
                "Maya|TEX_color_map": "Crate_BaseColor.png",
                "Maya|TEX_emissive_map": "Crate_Emissive.png",
            },
        )
        self.assertEqual(material["props"]["Maya|use_emissive_map"], 1.0)
        self.assertAlmostEqual(material["props"]["Maya|emissive_intensity"], 0.75, places=6)
        self.assertEqual(material["props"]["Maya|base_color"], (0.5, 0.5, 0.5))

    def test_a_layered_texture_slot_reads_its_first_layer(self):
        """A slot fed through a ``LayeredTexture`` names the first layer's file
        -- the one FBX2glTF reads -- rather than nothing, which a reader would
        take as "no map" and unbind."""

        def p(*values):
            return ("P", list(values), [])

        def texture(uid, name):
            return (
                "Texture",
                [uid, name.encode() + b"\x00\x01Texture", b""],
                [("FileName", [b"C:/tex/" + name.encode() + b".png"], [])],
            )

        objects = [
            (
                "Material",
                [3001, b"Layered\x00\x01Material", b""],
                [
                    ("ShadingModel", [b"phong"], []),
                    ("Properties70", [], [p(b"DiffuseFactor", b"Number", b"", b"A", 1.0)]),
                ],
            ),
            ("LayeredTexture", [3002, b"Layers\x00\x01LayeredTexture", b""], []),
            texture(3003, "Top"),
            texture(3004, "Under"),
        ]
        connections = [
            ("C", [b"OO", 3003, 3002], []),
            ("C", [b"OO", 3004, 3002], []),
            ("C", [b"OP", 3002, 3001, b"DiffuseColor"], []),
        ]
        path = _write_fbx(
            os.path.join(self.dir, "layered.fbx"),
            [("Objects", [], objects), ("Connections", [], connections)],
        )
        (material,) = FbxFile.load(path).materials()
        self.assertEqual(material["textures"], {"DiffuseColor": "Top.png"})


def _definition_counts(path):
    """``{object type: count}`` of the file's ``Definitions``, ``"*"`` the total."""
    counts = {}
    for record in FbxFile.load(path).section("Definitions")["children"]:
        if record["name"] == "Count":
            counts["*"] = record["props"][0]
        elif record["name"] == "ObjectType":
            for child in record["children"]:
                if child["name"] == "Count":
                    counts[record["props"][0].decode()] = child["props"][0]
    return counts


class SplitPivotInstancesTestCase(unittest.TestCase):
    """``split_pivot_instances``: an instanced mesh lands where each instance is.

    An engine's importer resets a node's pivots through its mesh, so a geometry
    shared by instances with different pivots is moved by ONE instance's:
    measured on a production office (2026-10-19), ``WALL_D`` -- its rotate
    pivot 131.44 cm below its row's -- imported exactly 1.3144 m low.
    """

    HIGH = {"RotationPivot": (-197.1654, 332.5522, -591.496)}
    LOW = {"RotationPivot": (-197.1654, 201.1086, -591.496)}

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_split", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.path = os.path.join(self.temp.dir_path(), "office.fbx")

    def _geometry_of(self, path):
        """``{model name: geometry id}`` and ``{geometry id: its Vertices}``."""
        loaded = FbxFile.load(path)
        names, vertices = {}, {}
        for record in loaded.iter_objects():
            if record["name"] == "Model":
                names[record["props"][0]] = FbxFile.display_name(record["props"][1])
            elif record["name"] == "Geometry":
                vertices[record["props"][0]] = next(
                    c["props"][0] for c in record["children"] if c["name"] == "Vertices"
                )
        owner = {
            names[parent]: child
            for _kind, child, parent, *_ in loaded.connections()
            if child in vertices and parent in names
        }
        return owner, vertices

    def test_instances_whose_pivots_differ_get_a_geometry_each(self):
        build_instanced_fbx(self.path, [self.HIGH, self.HIGH, self.LOW, {}])
        report = FbxMedia.split_pivot_instances(self.path)
        self.assertEqual(report["models"], ["WALL_C", "WALL_D"])
        self.assertEqual(report["geometries"], 2)
        owner, vertices = self._geometry_of(self.path)
        self.assertEqual(owner["WALL_A"], owner["WALL_B"], "agreeing instances stay one mesh")
        self.assertEqual(len({owner["WALL_A"], owner["WALL_C"], owner["WALL_D"]}), 3)
        self.assertEqual(len({str(v) for v in vertices.values()}), 1, "each a copy of the mesh")
        counts = _definition_counts(self.path)
        self.assertEqual(counts["Geometry"], 3)
        self.assertEqual(counts["*"], 7)  # 3 geometries + 4 models

    def test_instances_that_differ_only_in_their_offsets_stay_one_mesh(self):
        """Measured on the same office: instances that differ only in
        ``RotationOffset`` (``WALL_X`` against ``WALL_H``) landed right -- an
        offset is a translation the node keeps, not one the mesh is moved by.
        Float noise in a pivot is no pivot of its own."""
        build_instanced_fbx(self.path, [
            dict(self.HIGH, RotationOffset=(394.3308, 0.0, 1182.9921)),
            {"RotationPivot": (-197.1653, 332.5522, -591.496)},
        ])
        with open(self.path, "rb") as fh:
            before = fh.read()
        self.assertEqual(FbxMedia.split_pivot_instances(self.path)["geometries"], 0)
        with open(self.path, "rb") as fh:
            self.assertEqual(fh.read(), before, "not written")

    def test_a_deformed_geometry_stays_shared_and_is_said(self):
        """A copy would deform nothing: its skin binds the original."""
        build_instanced_fbx(self.path, [self.HIGH, self.LOW], deformed=True)
        report = FbxMedia.split_pivot_instances(self.path)
        self.assertEqual(report["geometries"], 0)
        self.assertEqual(report["deformed"], ["wallShape"])


def build_placeholder_fbx(path: str, record, material="NS:openpbr_MAT", others=("untold",)) -> str:
    """An FBX as Maya writes an openPBRSurface: a gray Lambert placeholder
    (DiffuseColor 0.5, no transparency), its ``materials`` record on the
    ``data_export`` carrier; *others* are bare Lambert materials beside it."""

    def p(*values):
        return ("P", list(values), [])

    carrier = (
        "Model",
        [1002, b"data_export\x00\x01Model", b"Null"],
        [
            (
                "Properties70",
                [],
                [p(b"materials", b"KString", b"", b"U", json.dumps(record).encode())],
            )
        ],
    )
    placeholder = (
        "Material",
        [3001, material.encode() + b"\x00\x01Material", b""],
        [
            ("ShadingModel", [b"lambert"], []),
            (
                "Properties70",
                [],
                [
                    p(b"DiffuseColor", b"Color", b"", b"A", 0.5, 0.5, 0.5),
                    p(b"Diffuse", b"Vector3D", b"Vector", b"", 0.4, 0.4, 0.4),
                    p(b"DiffuseFactor", b"Number", b"", b"A", 0.8),
                    p(b"TransparentColor", b"Color", b"", b"A", 0.0, 0.0, 0.0),
                    p(b"TransparencyFactor", b"Number", b"", b"A", 1.0),
                ],
            ),
        ],
    )
    extra = [
        ("Material", [3002 + i, name.encode() + b"\x00\x01Material", b""], [("ShadingModel", [b"lambert"], [])])
        for i, name in enumerate(others)
    ]
    objects = [
        ("Model", [1001, b"Crate\x00\x01Model", b"Mesh"], []),
        carrier,
        placeholder,
        *extra,
    ]
    connections = [
        ("C", [b"OO", 1001, 0], []),
        ("C", [b"OO", 1002, 0], []),
        ("C", [b"OO", 3001, 1001], []),
        *(("C", [b"OO", 3002 + i, 1001], []) for i in range(len(others))),
    ]
    return _write_fbx(path, [("Objects", [], objects), ("Connections", [], connections)])


class StateMaterialsTestCase(unittest.TestCase):
    """``state_materials``: the FBX states each material as its ``materials``
    record does, so a reader of the file's own materials sees its colour.
    Measured 2026-10-05 (Maya 2025 -> an engine): an openPBRSurface reached the
    FBX as a gray Lambert placeholder, and the engine's own import showed it gray.
    Added: 2026-10-31"""

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_state", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.dir = self.temp.dir_path()

    @staticmethod
    def _record(**entry):
        """The record (literal glTF) stating one material from a flat
        statement."""
        from pythontk.core_utils.engines.scene_export.material_record import (
            MaterialFamilies,
        )

        return MaterialFamilies.payload(
            [
                {
                    "name": "NS:openpbr_MAT",
                    "baseColorFactor": [0.8, 0.2, 0.1, 0.6],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.5,
                    "emissiveFactor": [0.0, 0.5, 1.0],
                    "alphaMode": "BLEND",
                    **entry,
                }
            ]
        )

    def _stated(self, path, name="NS:openpbr_MAT"):
        return next(m for m in FbxFile.load(path).materials() if m["name"] == name)

    def test_each_material_takes_its_entrys_colour_emission_and_alpha(self):
        path = build_placeholder_fbx(os.path.join(self.dir, "p.fbx"), self._record())
        self.assertEqual(FbxMedia.state_materials(path), {"materials": ["NS:openpbr_MAT"]})
        props = self._stated(path)["props"]
        rounded = lambda v: tuple(round(c, 6) for c in v)  # noqa: E731
        self.assertEqual(rounded(props["DiffuseColor"]), (0.8, 0.2, 0.1))
        self.assertEqual(props["DiffuseFactor"], 1.0)
        self.assertEqual(rounded(props["Diffuse"]), (0.8, 0.2, 0.1), "the product too")
        self.assertEqual(rounded(props["EmissiveColor"]), (0.0, 0.5, 1.0))
        self.assertEqual(props["EmissiveFactor"], 1.0)
        self.assertNotIn("Emissive", props, "a computed product it never wrote")
        self.assertEqual(props["TransparentColor"], (1.0, 1.0, 1.0))
        self.assertAlmostEqual(props["TransparencyFactor"], 0.4, places=6)
        self.assertAlmostEqual(props["Opacity"], 0.6, places=6)
        self.assertEqual(self._stated(path, "untold")["props"], {}, "no entry, untouched")

    def test_a_stock_reader_of_the_file_reads_back_what_the_record_states(self):
        """The legacy family -- how every engine reads FBX's own models --
        reads the stated material back as its entry."""
        from pythontk.core_utils.engines.scene_export.material_record import (
            MaterialFamilies,
        )

        record = self._record()
        path = build_placeholder_fbx(os.path.join(self.dir, "p.fbx"), record)
        FbxMedia.state_materials(path)
        stated = self._stated(path)
        read = MaterialFamilies.entry(
            "legacy",
            stated["name"],
            {
                k: v
                for k, v in stated["props"].items()
                if k in MaterialFamilies.PROPS["legacy"]
            },
        )
        entry = record["materials"][0]
        self.assertEqual(
            [round(c, 6) for c in read["baseColorFactor"]],
            entry["pbrMetallicRoughness"]["baseColorFactor"],
        )
        self.assertEqual(
            [round(c, 6) for c in read["emissiveFactor"]],
            MaterialFamilies.emission(entry),
        )
        self.assertEqual(read["alphaMode"], "BLEND")

    def test_over_a_map_the_factor_is_the_multiplier(self):
        path = build_placeholder_fbx(
            os.path.join(self.dir, "p.fbx"),
            self._record(baseColorFactor=[0.5, 0.5, 0.5, 1.0], baseColorTexture="a.png"),
        )
        FbxMedia.state_materials(path)
        props = self._stated(path)["props"]
        self.assertEqual(props["DiffuseColor"], (1.0, 1.0, 1.0))
        self.assertEqual(props["DiffuseFactor"], 0.5)
        self.assertEqual(props["TransparentColor"], (0.0, 0.0, 0.0), "opaque by either row")
        self.assertEqual(props["TransparencyFactor"], 0.0)

    def test_a_name_without_its_namespace_joins_by_its_leaf(self):
        path = build_placeholder_fbx(
            os.path.join(self.dir, "p.fbx"), self._record(), material="openpbr_MAT"
        )
        self.assertEqual(FbxMedia.state_materials(path), {"materials": ["openpbr_MAT"]})

    def test_a_leaf_several_names_share_is_never_guessed(self):
        """Two namespaces' entries of one leaf met a material named by the
        leaf alone, and the first was stated on it, silently (BACKLOG
        2026-12-04). The format's one rule (``NodeNames.resolve``) never
        guesses a tie, either way round: nothing is stated, and the log names
        the names."""
        from pythontk.core_utils.engines.scene_export.material_record import (
            MaterialFamilies,
        )

        flat = {"metallicFactor": 0.0, "roughnessFactor": 0.5, "alphaMode": "OPAQUE"}
        record = MaterialFamilies.payload(
            [
                {"name": "A:Body_MAT", "baseColorFactor": [1.0, 0.0, 0.0, 1.0], **flat},
                {"name": "B:Body_MAT", "baseColorFactor": [0.0, 0.0, 1.0, 1.0], **flat},
            ]
        )
        path = build_placeholder_fbx(os.path.join(self.dir, "p.fbx"), record, material="Body_MAT")
        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING") as logs:
            self.assertEqual(FbxMedia.state_materials(path), {"materials": []})
        self.assertIn("A:Body_MAT", "\n".join(logs.output))
        path = build_placeholder_fbx(
            os.path.join(self.dir, "q.fbx"), self._record(name="openpbr_MAT"), material="A:openpbr_MAT", others=("B:openpbr_MAT",)
        )
        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING") as logs:
            self.assertEqual(FbxMedia.state_materials(path), {"materials": []})
        self.assertIn("B:openpbr_MAT", "\n".join(logs.output))

    def test_emission_above_one_is_stated_whole(self):
        """The record carries emission above 1 as its strength extension; a
        stock reader of the file's own material reads it whole. Added:
        2026-11-05"""
        path = build_placeholder_fbx(
            os.path.join(self.dir, "p.fbx"), self._record(emissiveFactor=[0.0, 2.0, 4.0])
        )
        FbxMedia.state_materials(path)
        props = self._stated(path)["props"]
        self.assertEqual(tuple(round(c, 6) for c in props["EmissiveColor"]), (0.0, 2.0, 4.0))

    def test_a_version_1_record_is_refused(self):
        """The flat shape is refused, said with its cure: the file is not
        written. Added: 2026-11-05"""
        flat = {
            "version": 1,
            "materials": [
                {"name": "NS:openpbr_MAT", "baseColorFactor": [1, 0, 0, 1],
                 "metallicFactor": 0, "roughnessFactor": 1,
                 "emissiveFactor": [0, 0, 0], "alphaMode": "OPAQUE"}
            ],
        }
        path = build_placeholder_fbx(os.path.join(self.dir, "p.fbx"), flat)
        before = open(path, "rb").read()
        with self.assertLogs("pythontk.file_utils.mesh_convert.fbx_media", "WARNING") as logs:
            self.assertEqual(FbxMedia.state_materials(path), {"materials": []})
        self.assertIn("nothing of it is read; export the delivery again", logs.output[0])
        self.assertEqual(open(path, "rb").read(), before)

    def test_a_file_without_a_record_is_not_written(self):
        path = build_placeholder_fbx(
            os.path.join(self.dir, "p.fbx"), {"version": 1, "materials": []}
        )
        before = open(path, "rb").read()
        self.assertEqual(FbxMedia.state_materials(path), {"materials": []})
        self.assertEqual(open(path, "rb").read(), before)

    def test_the_deliverable_finish_runs_it(self):
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        path = build_placeholder_fbx(os.path.join(self.dir, "p.fbx"), self._record())
        report = MeshConvert.finish_fbx_deliverable(path)
        self.assertEqual(report["materials"], {"materials": ["NS:openpbr_MAT"]})
        self.assertEqual(self._stated(path)["props"]["DiffuseFactor"], 1.0)


class DropRedundantPropertiesTestCase(unittest.TestCase):
    """``drop_redundant_properties`` as a delivery runs it: each node stamp a
    record states whole leaves the file. Added: 2026-12-09"""

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_redundant", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.dir = self.temp.dir_path()

    def test_a_delivery_drops_each_stamp_a_record_states_whole(self):
        """A baked object's ``lightmapInfo`` (its ``lightmaps`` entry) and an
        articulated rig's ``articulatedRigData`` (its ``articulation``
        record) go; the records, and an artist's attribute beside the plan,
        stay. Measured 2026-12-09 on a sample rig in a fresh instance of
        each host: neither host's own import builds a working rig from the
        plan (one refuses it, its node no longer the one it names; the other
        lists a rig whose rebuild raises), so the copy was dead weight."""
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        path = build_carrier_fbx(
            os.path.join(self.dir, "lamp.fbx"),
            {"articulation": {"version": 1, "joints": []}},
            others={
                "lamp_RIG": {"articulatedRigData": {"version": 1, "name": "lamp"}, "interactable": "yes"},
                "Shade": {"lightmapInfo": {"index": 0}},
            },
        )
        report = MeshConvert.finish_fbx_deliverable(path)
        self.assertEqual(report["redundant"], {"markers": 2, "empty": 0})
        loaded = FbxFile.load(path)
        self.assertEqual(loaded.user_properties("articulatedRigData"), [])
        self.assertEqual(loaded.user_properties("lightmapInfo"), [])
        self.assertEqual(len(loaded.user_properties("interactable")), 1, "the artist's own")
        self.assertEqual(len(loaded.user_properties("articulation")), 1, "the record")

    def test_a_hosts_own_marks_leave_all_that_holds_one(self):
        """A mark a host noted on a material, or on a model, goes from both; a marker goes from
        the models alone, and an artist's property stays on each. Added: 2026-12-29"""
        held = {"came_as": "oak", "stamp": "1", "grade": "A"}
        path = build_carrier_fbx(
            os.path.join(self.dir, "marked.fbx"), {}, others={"Crate2": held}, materials=[("oak1", held)]
        )
        report = FbxMedia.drop_redundant_properties(path, markers=["stamp"], marks=["came_as"])
        self.assertEqual(report, {"markers": 3, "empty": 0})
        with open(path, "rb") as fh:
            data = fh.read()
        self.assertEqual([data.count(name) for name in (b"came_as", b"stamp", b"grade")], [0, 1, 2])


class DropHostLightingTestCase(unittest.TestCase):
    """``drop_host_lighting_media``: no host's own lighting rides a deliverable.

    Maya's StingrayPBS wires Autodesk's environment cubes and BRDF table into
    every material, and an embedded-media export carries their files: a
    production office's FBX shipped ``specular_cube.png``, ``diffuse_cube.png``
    and ``ibl_brdf_lut.png`` three times over, and an engine extracted them beside
    the model, where nothing reads them (2026-10-19).
    """

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_host_lighting", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.path = build_stingray_fbx(
            os.path.join(self.temp.dir_path(), "office.fbx"),
            {
                "color": ("wall_color.png", png_bytes((4, 4))),
                "TEX_brdf_lut": ("ibl_brdf_lut.png", png_bytes((8, 8))),
                "TEX_global_specular_cube": ("specular_cube.png", png_bytes((6, 6))),
            },
        )

    def test_the_host_lighting_textures_go_with_their_media(self):
        report = FbxMedia.drop_host_lighting_media(self.path)
        self.assertEqual(report["textures"], 2)
        self.assertEqual(report["media"], ["ibl_brdf_lut.png", "specular_cube.png"])
        self.assertEqual([e["name"] for e in FbxMedia.embedded(self.path)], ["wall_color.png"])
        counts = _definition_counts(self.path)
        self.assertEqual((counts["Texture"], counts["Video"]), (1, 1))
        loaded = FbxFile.load(self.path)
        ids = {record["props"][0] for record in loaded.iter_objects()}
        dangling = [c for c in loaded.connections() if c[1] not in ids or (c[2] and c[2] not in ids)]
        self.assertEqual(dangling, [])

    def test_a_file_another_video_or_a_record_names_keeps_its_bytes(self):
        """The SDK embeds a file's bytes once, in the first ``Video`` naming
        it: a user's texture on the same file as a host-lighting slot carries
        none of its own, and a probe plugged into a slot may ride only there.
        Each such file stays, wired to nothing; only the textures go."""
        path = build_stingray_fbx(
            os.path.join(self.temp.dir_path(), "shared.fbx"),
            {
                "TEX_global_specular_cube": ("studio.png", png_bytes((6, 6))),
                "TEX_global_diffuse_cube": ("Room_Probe.png", png_bytes((5, 5))),
                "TEX_brdf_lut": ("ibl_brdf_lut.png", png_bytes((8, 8))),
                "color": ("studio.png", b""),  # the SDK's later Video of a file
            },
            records={"lightmaps": {"version": 1, "probe": {"map": "Room_Probe.png"}}},
        )
        report = FbxMedia.drop_host_lighting_media(path)
        self.assertEqual(report["textures"], 3)
        self.assertEqual(report["media"], ["ibl_brdf_lut.png"])
        held = {}
        for entry in FbxMedia.embedded(path):
            held[entry["name"]] = max(held.get(entry["name"], 0), entry["bytes"])
        self.assertGreater(held.get("studio.png", 0), 0, "the user's texture keeps its bytes")
        self.assertGreater(held.get("Room_Probe.png", 0), 0, "the probe the record names")
        self.assertNotIn("ibl_brdf_lut.png", held)
        counts = _definition_counts(path)
        self.assertEqual((counts["Texture"], counts["Video"]), (1, 3))
        loaded = FbxFile.load(path)
        ids = {record["props"][0] for record in loaded.iter_objects()}
        dangling = [c for c in loaded.connections() if c[1] not in ids or (c[2] and c[2] not in ids)]
        self.assertEqual(dangling, [])

    def test_a_file_with_none_is_not_written(self):
        FbxMedia.drop_host_lighting_media(self.path)
        with open(self.path, "rb") as fh:
            before = fh.read()
        self.assertEqual(FbxMedia.drop_host_lighting_media(self.path)["textures"], 0)
        with open(self.path, "rb") as fh:
            self.assertEqual(fh.read(), before)


class DropMaterialsTestCase(unittest.TestCase):
    """``drop_materials``: the geometry alone, every object under its own name.

    Neither host's FBX writer can leave materials out, so a hand-off without
    them exported stripped copies, whose uniquified names no record of the
    scene joins (``Cube1``, ``Cube.001``; 2026-12-06).
    """

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_drop_materials", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.path = build_stingray_fbx(
            os.path.join(self.temp.dir_path(), "room.fbx"),
            {
                "color": ("wall_color.png", png_bytes((4, 4))),
                "normal": ("wall_normal.png", png_bytes((8, 8))),
                "emissive": ("Room_Light.png", png_bytes((6, 6))),
            },
            records={
                "lightmaps": {"version": 1, "probe": {"map": "Room_Light.png"}},
                "materials": {"version": 1, "materials": []},
            },
        )

    def test_the_materials_go_with_their_textures_and_media(self):
        before = FbxFile.load(self.path)
        report = FbxMedia.drop_materials(self.path)
        self.assertEqual(report["materials"], 1)
        self.assertEqual(report["textures"], 3)
        self.assertEqual(report["media"], ["wall_color.png", "wall_normal.png"])
        loaded = FbxFile.load(self.path)
        self.assertEqual(loaded.object_names("Material"), [])
        self.assertEqual(loaded.object_names("Model"), before.object_names("Model"))
        counts = _definition_counts(self.path)
        self.assertEqual((counts["Material"], counts["Texture"], counts["Video"]), (0, 0, 1))
        ids = {record["props"][0] for record in loaded.iter_objects()}
        dangling = [c for c in loaded.connections() if c[1] not in ids or (c[2] and c[2] not in ids)]
        self.assertEqual(dangling, [])

    def test_a_material_takes_another_name_and_nothing_else_changes(self):
        """A host that keeps a material of its own under a name hangs a file's
        material of that name on it. Added: 2026-12-07"""
        before = FbxFile.load(self.path)
        (name,) = before.object_names("Material")
        out = os.path.join(self.temp.dir_path(), "renamed.fbx")
        self.assertEqual(FbxMedia.rename_materials(self.path, {name: "room_2", "not_there": "x"}, out), 1)
        renamed = FbxFile.load(out)
        self.assertEqual(renamed.object_names("Material"), ["room_2"])
        self.assertEqual(renamed.object_names("Model"), before.object_names("Model"))
        self.assertEqual(renamed.connections(), before.connections())
        self.assertEqual(FbxFile.load(self.path).object_names("Material"), [name])
        # Nothing to rename: nothing is written.
        self.assertEqual(FbxMedia.rename_materials(self.path, {"not_there": "x"}, out + ".2"), 0)
        self.assertFalse(os.path.exists(out + ".2"))

    def test_a_mesh_names_no_material_index(self):
        """A polygon's material index with no material behind it is a slot an
        importer fills with one of its own."""
        FbxMedia.drop_materials(self.path)
        geometry = next(r for r in FbxFile.load(self.path).iter_objects() if r["name"] == "Geometry")
        kinds = [child["name"] for child in geometry["children"]]
        self.assertNotIn("LayerElementMaterial", kinds)
        self.assertIn("LayerElementUV", kinds)
        layer = next(child for child in geometry["children"] if child["name"] == "Layer")
        listed = [
            entry["props"][0]
            for element in layer["children"]
            if element["name"] == "LayerElement"
            for entry in element["children"]
            if entry["name"] == "Type"
        ]
        self.assertEqual(len(listed), 2, listed)
        self.assertFalse([name for name in listed if "Material" in str(name)])

    def test_the_materials_record_goes_and_the_others_keep_their_files(self):
        FbxMedia.drop_materials(self.path)
        self.assertIsNone(FbxMedia.record(self.path, "materials"))
        self.assertEqual(
            FbxMedia.record(self.path, "lightmaps")["probe"], {"map": "Room_Light.png"}
        )
        self.assertEqual([e["name"] for e in FbxMedia.embedded(self.path)], ["Room_Light.png"])

    def test_a_file_with_none_is_not_written(self):
        FbxMedia.drop_materials(self.path)
        with open(self.path, "rb") as fh:
            before = fh.read()
        self.assertEqual(
            FbxMedia.drop_materials(self.path), {"materials": 0, "textures": 0, "media": []}
        )
        with open(self.path, "rb") as fh:
            self.assertEqual(fh.read(), before)


#: Where the fixtures below say a producer wrote from: a user's home, the
#: staging folder under it, the project folder (what Maya 2025 and Blender 5.1
#: were measured to stamp, 2026-11-08; the user is a stand-in).
HOME = "C:/Users/producer"
STAGE = "C:\\Users\\producer\\AppData\\Local\\Temp\\ptk\\stage_1\\room.fbx"


def build_paths_fbx(path: str) -> str:
    """An FBX laid out as Maya's writer laid out a delivered one (measured on
    an engine package's ``Materials`` sample): the header's document URLs, project
    folder and source file, each embedded map's ``Video`` and ``Texture``
    naming its absolute source and a path relative to the staging folder,
    the SDK's second ``Video`` for a file it embedded once (no ``Content``),
    and a map that is NOT embedded -- a reference, whose path is how a reader
    finds it."""

    def p(*values):
        return ("P", list(values), [])

    maps = {
        # name: (Filename, RelativeFilename, Content)
        "Wood_BaseColor.png": (f"{HOME}/proj/sourceimages/Wood_BaseColor.png", "..\\..\\proj\\sourceimages\\Wood_BaseColor.png", b"wood" * 16),
        "Wood_Normal.png": ("/home/producer/maps/Wood_Normal.png", "../../maps/Wood_Normal.png", b"normal" * 9),
        "Wood_Normal.png#twin": ("/home/producer/maps/Wood_Normal.png", "../../maps/Wood_Normal.png", b""),
        "Library_Rough.png": ("//server/library/Library_Rough.png", "Library_Rough.png", b""),
    }
    objects, connections = [], []
    for index, (key, (filename, relative, content)) in enumerate(maps.items()):
        video, texture = 7001 + index, 8001 + index
        stem = key.split(".")[0].encode()
        children = [
            ("Type", [b"Clip"], []),
            ("Properties70", [], [
                p(b"Path", b"KString", b"XRefUrl", b"", filename.encode()),
                p(b"RelPath", b"KString", b"XRefUrl", b"", relative.encode()),
            ]),
            ("UseMipMap", [I32(0)], []),
            ("Filename", [filename.encode()], []),
            ("RelativeFilename", [relative.encode()], []),
        ]
        if content:
            children.append(("Content", [Raw(content)], []))
        objects.append(("Video", [video, stem + b"\x00\x01Video", b"Clip"], children))
        objects.append((
            "Texture",
            [texture, stem + b"\x00\x01Texture", b""],
            [
                ("Type", [b"TextureVideoClip"], []),
                ("FileName", [filename.encode()], []),
                ("RelativeFilename", [relative.encode()], []),
            ],
        ))
        connections.append(("C", [b"OO", video, texture], []))
    info = _scene_info({
        "DocumentUrl": STAGE,
        "SrcDocumentUrl": STAGE,
        "Original|ApplicationVendor": "Autodesk",
        "Original|FileName": STAGE,
        "Original|ApplicationActiveProject": "C:\\Users\\producer\\Documents\\maya\\projects",
        "Original|ApplicationNativeFile": "/Users/producer/scenes/room.blend",
        "LastSaved|ApplicationName": "Maya",
    })
    roots = [
        ("FBXHeaderExtension", [], [("FBXHeaderVersion", [I32(1004)], []), info]),
        ("Objects", [], objects),
        ("Connections", [], connections),
    ]
    return _write_fbx(path, roots)


#: Maya 2025's ASCII write of a cube with one embedded map and one it only
#: references (measured 2026-11-08, cut to the records that name a path).
ASCII_FBX = """; FBX 7.7.0 project file
; ----------------------------------------------------

FBXHeaderExtension:  {
	FBXHeaderVersion: 1004
	SceneInfo: "SceneInfo::GlobalInfo", "UserData" {
		Type: "UserData"
		Properties70:  {
			P: "DocumentUrl", "KString", "Url", "", "C:\\Users\\producer\\AppData\\Local\\Temp\\room.fbx"
			P: "SrcDocumentUrl", "KString", "Url", "", "C:\\Users\\producer\\AppData\\Local\\Temp\\room.fbx"
			P: "Original|ApplicationVendor", "KString", "", "", "Autodesk"
			P: "Original|FileName", "KString", "", "", "C:\\Users\\producer\\AppData\\Local\\Temp\\room.fbx"
			P: "Original|ApplicationActiveProject", "KString", "", "", "C:\\Users\\producer\\Documents\\maya\\projects"
		}
	}
}
Objects:  {
	Video: 101, "Video::Wood_file", "Clip" {
		Type: "Clip"
		Properties70:  {
			P: "Path", "KString", "XRefUrl", "", "C:/Users/producer/proj/sourceimages/Wood_BaseColor.png"
			P: "RelPath", "KString", "XRefUrl", "", "sourceimages\\Wood_BaseColor.png"
		}
		UseMipMap: 0
		Filename: "C:/Users/producer/proj/sourceimages/Wood_BaseColor.png"
		RelativeFilename: "sourceimages\\Wood_BaseColor.png"
		Content: ,
 "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAEElEQVR4nGM4YywIRwzEcQDF8xEBQ7BpzgAAAABJRU5ErkJggg=="
	}
	Texture: 201, "Texture::Wood_file", "" {
		Type: "TextureVideoClip"
		Media: "Video::Wood_file"
		FileName: "C:/Users/producer/proj/sourceimages/Wood_BaseColor.png"
		RelativeFilename: "sourceimages\\Wood_BaseColor.png"
	}
	Video: 102, "Video::Rough_file", "Clip" {
		Type: "Clip"
		Filename: "D:/library/Library_Rough.png"
		RelativeFilename: "..\\library\\Library_Rough.png"
	}
	Texture: 202, "Texture::Rough_file", "" {
		Type: "TextureVideoClip"
		FileName: "D:/library/Library_Rough.png"
		RelativeFilename: "..\\library\\Library_Rough.png"
	}
}
Connections:  {

	;Video::Wood_file, Texture::Wood_file
	C: "OO",101,201

	;Video::Rough_file, Texture::Rough_file
	C: "OO",102,202
}
"""


class StripMachinePathsTestCase(unittest.TestCase):
    """``strip_machine_paths``: a delivered FBX names no folder of the
    machine that wrote it.

    Bug: every FBX the Scene Exporter delivered -- each committed engine-package
    sample, each file a user sent a client -- carried the producer's user
    name and folders: the header's document URLs (the staging file under the
    user's temp folder), Maya's project folder, Blender's source ``.blend``,
    and each embedded map's absolute source path. No reader uses them for an
    embedded map (an engine and FBX2glTF read the ``Content``); a map the file
    only references is found by its path, so that path stays. Fixed:
    2026-11-08 (measured on Maya 2025's and Blender 5.1's writes)."""

    def setUp(self):
        self.temp = TempArtifacts("test_fbx_media_paths", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.path = build_paths_fbx(os.path.join(self.temp.dir_path(), "room.fbx"))

    def _fields(self, path=None):
        """``{(kind, file name key): {field: text}}`` of every Video and
        Texture, plus ``("SceneInfo", name)`` rows."""
        loaded = FbxFile.load(path or self.path)
        out = {}
        for record in loaded.iter_objects():
            if record["name"] not in ("Video", "Texture"):
                continue
            uid = record["props"][0]
            fields = {}
            for child in record["children"]:
                if child["name"] in ("Filename", "FileName", "RelativeFilename"):
                    fields[child["name"]] = bytes(child["props"][0]).decode()
                elif child["name"] == "Properties70":
                    for row in child["children"]:
                        fields[bytes(row["props"][0]).decode()] = bytes(row["props"][4]).decode()
            out[(record["name"], uid)] = fields
        header = loaded.section("FBXHeaderExtension")
        for child in header["children"]:
            if child["name"] == "SceneInfo":
                for block in child["children"]:
                    if block["name"] == "Properties70":
                        for row in block["children"]:
                            out[("SceneInfo", bytes(row["props"][0]).decode())] = bytes(row["props"][4]).decode()
        return out

    def test_the_header_and_embedded_maps_name_no_folder(self):
        before = {row["name"]: row for row in FbxMedia.embedded(self.path)}
        report = FbxMedia.strip_machine_paths(self.path)
        fields = self._fields()
        for name in ("DocumentUrl", "SrcDocumentUrl", "Original|FileName",
                     "Original|ApplicationActiveProject", "Original|ApplicationNativeFile"):
            self.assertEqual(fields[("SceneInfo", name)], "", name)
        # What names no path stays as written.
        self.assertEqual(fields[("SceneInfo", "Original|ApplicationVendor")], "Autodesk")
        self.assertEqual(fields[("SceneInfo", "LastSaved|ApplicationName")], "Maya")
        # Each embedded map, its SDK twin and their Textures: the bare name,
        # the spelling ``embed_dependencies`` writes and an engine extracts under.
        for video, texture, name in ((7001, 8001, "Wood_BaseColor.png"),
                                     (7002, 8002, "Wood_Normal.png"),
                                     (7003, 8003, "Wood_Normal.png")):
            self.assertEqual(
                set(fields[("Video", video)].values()), {name}, fields[("Video", video)]
            )
            self.assertEqual(set(fields[("Texture", texture)].values()), {name})
        # The map the file only references keeps the path a reader finds it by.
        self.assertEqual(fields[("Video", 7004)]["Filename"], "//server/library/Library_Rough.png")
        self.assertEqual(fields[("Texture", 8004)]["FileName"], "//server/library/Library_Rough.png")
        self.assertEqual(
            report,
            {
                "document": ["DocumentUrl", "Original|ApplicationActiveProject",
                             "Original|ApplicationNativeFile", "Original|FileName", "SrcDocumentUrl"],
                "media": ["Wood_BaseColor.png", "Wood_Normal.png"],
                "kept": ["Library_Rough.png"],
                "audio": [],
            },
        )
        # The bytes each map carries are untouched.
        after = {row["name"]: row for row in FbxMedia.embedded(self.path)}
        self.assertEqual(
            {n: r["bytes"] for n, r in after.items()}, {n: r["bytes"] for n, r in before.items()}
        )
        with open(self.path, "rb") as fh:
            data = fh.read()
        for leaked in (b"/Users/producer", b"\\Users\\producer", b"/home/producer", b"AppData"):
            self.assertNotIn(leaked, data)

    def test_a_clean_file_is_not_written(self):
        FbxMedia.strip_machine_paths(self.path)
        with open(self.path, "rb") as fh:
            before = fh.read()
        report = FbxMedia.strip_machine_paths(self.path)
        self.assertEqual((report["document"], report["media"]), ([], []))
        with open(self.path, "rb") as fh:
            self.assertEqual(fh.read(), before)

    def test_an_ascii_write_is_stripped_as_text(self):
        """Maya's preset can write ASCII (no carrier ships then): the same
        rule, applied to the text, its line endings kept."""
        for newline in ("\n", "\r\n"):
            path = os.path.join(self.temp.dir_path(), "room_ascii.fbx")
            with open(path, "wb") as fh:
                fh.write(ASCII_FBX.replace("\n", newline).encode("utf-8"))
            report = FbxMedia.strip_machine_paths(path)
            with open(path, "rb") as fh:
                text = fh.read().decode("utf-8")
            self.assertEqual(text.count("\r\n"), ASCII_FBX.count("\n") if newline == "\r\n" else 0)
            self.assertNotIn("producer", text)
            self.assertIn('P: "DocumentUrl", "KString", "Url", "", ""', text)
            self.assertIn('P: "Original|ApplicationVendor", "KString", "", "", "Autodesk"', text)
            self.assertIn('Filename: "Wood_BaseColor.png"', text)
            self.assertIn('RelativeFilename: "Wood_BaseColor.png"', text)
            self.assertIn('FileName: "Wood_BaseColor.png"', text)
            self.assertEqual(text.count('Filename: "D:/library/Library_Rough.png"'), 1)
            self.assertIn("iVBORw0KGgo", text, "the embedded bytes stay")
            self.assertEqual(
                report,
                {
                    "document": ["DocumentUrl", "Original|ApplicationActiveProject",
                                 "Original|FileName", "SrcDocumentUrl"],
                    "media": ["Wood_BaseColor.png"],
                    "kept": ["Library_Rough.png"],
                    "audio": [],
                },
            )

    def test_an_audio_clip_keeps_its_relative_path_and_loses_its_absolute_one(self):
        """A Time Editor clip Maya writes with its FBX Audio include on names
        its sound twice: an absolute ``Path`` (the producer's folders) and a
        ``RelPath`` beside the FBX. Measured 2026-11-27 (Maya 2025, FBX
        2020.3.6): Maya's import finds the sound through ``RelPath`` with the
        original folder gone and with ``Path`` blank, and no engine reads the
        layer, so the absolute path is blanked like the header's."""
        absolute, relative = "C:\\Users\\producer\\proj\\sound\\beep.wav", "..\\sound\\beep.wav"

        def p(*values):
            return ("P", list(values), [])

        binary = _write_fbx(os.path.join(self.temp.dir_path(), "clip.fbx"), [
            ("Objects", [], [("Audio", [9001, b"beepClip\x00\x01Audio", b"Clip"], [
                ("Properties70", [], [
                    p(b"Path", b"KString", b"XRefUrl", b"", absolute.encode()),
                    p(b"RelPath", b"KString", b"XRefUrl", b"", relative.encode()),
                ]),
            ])]),
        ])
        report = FbxMedia.strip_machine_paths(binary)
        rows = {}
        for record in FbxFile.load(binary).iter_objects():
            for child in record["children"]:
                for row in child["children"]:
                    rows[bytes(row["props"][0]).decode()] = bytes(row["props"][4]).decode()
        self.assertEqual(rows, {"Path": "", "RelPath": relative})
        self.assertEqual(report["audio"], ["beep.wav"])
        text = (
            "; FBX 7.7.0 project file\nObjects:  {\n"
            '\tAudio: 301, "Audio::beepClip", "Clip" {\n\t\tProperties70:  {\n'
            f'\t\t\tP: "Path", "KString", "XRefUrl", "", "{absolute}"\n'
            f'\t\t\tP: "RelPath", "KString", "XRefUrl", "", "{relative}"\n'
            "\t\t}\n\t}\n}\n"
        )
        ascii_path = os.path.join(self.temp.dir_path(), "clip_ascii.fbx")
        with open(ascii_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        report = FbxMedia.strip_machine_paths(ascii_path)
        with open(ascii_path, encoding="utf-8", newline="") as fh:
            stripped = fh.read()
        self.assertIn('P: "Path", "KString", "XRefUrl", "", ""', stripped)
        self.assertIn(f'P: "RelPath", "KString", "XRefUrl", "", "{relative}"', stripped)
        self.assertNotIn("producer", stripped)
        self.assertEqual(report["audio"], ["beep.wav"])

    def test_a_sound_the_file_carries_is_named_by_its_file_alone(self):
        """The SDK embeds a sound's bytes in its first clip and gives each
        further one an empty ``Content`` under the same ``Path``: every clip of
        a carried sound is named by the bare file name, as a carried map is, so
        no folder of the producer's rides and the clips still share a name.
        Added: 2026-12-06"""
        absolute, relative = "C:\\Users\\producer\\proj\\beep.wav", "..\\proj\\beep.wav"

        def p(key, value):
            return ("P", [key, b"KString", b"XRefUrl", b"", value.encode()], [])

        def clip(uid, content):
            rows = ("Properties70", [], [p(b"Path", absolute), p(b"RelPath", relative)])
            return ("Audio", [uid, b"beep\x00\x01Audio", b"Clip"], [rows, ("Content", content, [])])

        binary = _write_fbx(
            os.path.join(self.temp.dir_path(), "carried.fbx"),
            [("Objects", [], [clip(9001, [b"RIFF....WAVE"]), clip(9002, [])])],
        )
        report = FbxMedia.strip_machine_paths(binary)
        rows = [
            (bytes(row["props"][0]).decode(), bytes(row["props"][4]).decode())
            for record in FbxFile.load(binary).iter_objects()
            for child in record["children"]
            for row in child["children"]
        ]
        self.assertEqual(rows, [("Path", "beep.wav"), ("RelPath", "beep.wav")] * 2)
        self.assertEqual((report["media"], report["audio"]), (["beep.wav"], []))

        def text_clip(uid, content):
            return (
                f'\tAudio: {uid}, "Audio::beep", "Clip" {{\n\t\tProperties70:  {{\n'
                f'\t\t\tP: "Path", "KString", "XRefUrl", "", "{absolute}"\n'
                f'\t\t\tP: "RelPath", "KString", "XRefUrl", "", "{relative}"\n'
                f"\t\t}}\n{content}\t}}\n"
            )

        ascii_path = os.path.join(self.temp.dir_path(), "carried_ascii.fbx")
        with open(ascii_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(
                "; FBX 7.7.0 project file\nObjects:  {\n"
                + text_clip(301, '\t\tContent: ,\n\t\t"UklGRg=="\n')
                + text_clip(302, "\t\tContent: \n")
                + "}\n"
            )
        report = FbxMedia.strip_machine_paths(ascii_path)
        with open(ascii_path, encoding="utf-8", newline="") as fh:
            stripped = fh.read()
        self.assertNotIn("producer", stripped)
        self.assertEqual(stripped.count('"XRefUrl", "", "beep.wav"'), 4)
        self.assertEqual((report["media"], report["audio"]), (["beep.wav"], []))

    def test_a_carried_file_keeps_the_name_a_reader_binds(self):
        """A reader binds a carried file by the last segment of a Video's
        ``RelativeFilename`` or an Audio's ``RelPath`` (the format guide);
        where the absolute field ends in another name, the strip names every
        field by the bound one, so the name a reader binds is unchanged.
        Added: 2026-12-09"""
        video_abs, video_rel = "C:/Users/producer/maps/wood_src.png", "maps/Wood_BaseColor.png"
        audio_abs, audio_rel = "C:\\Users\\producer\\sound\\take3.wav", "..\\sound\\beep.wav"

        def p(key, value):
            return ("P", [key, b"KString", b"XRefUrl", b"", value.encode()], [])

        binary = _write_fbx(os.path.join(self.temp.dir_path(), "bound.fbx"), [
            ("Objects", [], [
                ("Video", [7001, b"wood\x00\x01Video", b"Clip"], [
                    ("Filename", [video_abs.encode()], []),
                    ("RelativeFilename", [video_rel.encode()], []),
                    ("Content", [Raw(b"\x89PNG....")], []),
                ]),
                ("Texture", [8001, b"wood\x00\x01Texture", b""], [
                    ("FileName", [video_abs.encode()], []),
                    ("RelativeFilename", [video_rel.encode()], []),
                ]),
                ("Audio", [9001, b"beep\x00\x01Audio", b"Clip"], [
                    ("Properties70", [], [p(b"Path", audio_abs), p(b"RelPath", audio_rel)]),
                    ("Content", [b"RIFF....WAVE"], []),
                ]),
            ]),
            ("Connections", [], [("C", [b"OO", 7001, 8001], [])]),
        ])
        report = FbxMedia.strip_machine_paths(binary)
        named = {}
        for record in FbxFile.load(binary).iter_objects():
            for child in record["children"]:
                if child["name"] in ("Filename", "FileName", "RelativeFilename"):
                    named[(record["name"], child["name"])] = bytes(child["props"][0]).decode()
                for row in child["children"]:
                    named[(record["name"], bytes(row["props"][0]).decode())] = bytes(row["props"][4]).decode()
        self.assertEqual(
            named,
            {
                ("Video", "Filename"): "Wood_BaseColor.png",
                ("Video", "RelativeFilename"): "Wood_BaseColor.png",
                ("Texture", "FileName"): "Wood_BaseColor.png",
                ("Texture", "RelativeFilename"): "Wood_BaseColor.png",
                ("Audio", "Path"): "beep.wav",
                ("Audio", "RelPath"): "beep.wav",
            },
        )
        self.assertEqual(report["media"], ["Wood_BaseColor.png", "beep.wav"])

        ascii_path = os.path.join(self.temp.dir_path(), "bound_ascii.fbx")
        with open(ascii_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(
                "; FBX 7.7.0 project file\nObjects:  {\n"
                '\tVideo: 201, "Video::wood", "Clip" {\n'
                f'\t\tFilename: "{video_abs}"\n\t\tRelativeFilename: "{video_rel}"\n'
                '\t\tContent: ,\n\t\t"iVBORw0KGgo="\n\t}\n'
                '\tAudio: 301, "Audio::beep", "Clip" {\n\t\tProperties70:  {\n'
                f'\t\t\tP: "Path", "KString", "XRefUrl", "", "{audio_abs}"\n'
                f'\t\t\tP: "RelPath", "KString", "XRefUrl", "", "{audio_rel}"\n'
                '\t\t}\n\t\tContent: ,\n\t\t"UklGRg=="\n\t}\n}\n'
            )
        report = FbxMedia.strip_machine_paths(ascii_path)
        with open(ascii_path, encoding="utf-8", newline="") as fh:
            stripped = fh.read()
        self.assertIn('\tFilename: "Wood_BaseColor.png"', stripped)
        self.assertIn('RelativeFilename: "Wood_BaseColor.png"', stripped)
        self.assertEqual(stripped.count('"XRefUrl", "", "beep.wav"'), 2)
        self.assertNotIn("wood_src", stripped)
        self.assertEqual(report["media"], ["Wood_BaseColor.png", "beep.wav"])

    def test_a_file_that_is_no_fbx_is_refused(self):
        path = os.path.join(self.temp.dir_path(), "notes.txt")
        with open(path, "w") as fh:
            fh.write("not an fbx")
        with self.assertRaises(ValueError):
            FbxMedia.strip_machine_paths(path)


class TestFbxMediaIsAFacade(unittest.TestCase):
    """FbxMedia is a facade over one part per job, not one class of every job:
    the container's helpers are its base, each job a collaborator built on the
    class it is read through, and every public call the facade's own.
    Added: 2026-12-08"""

    PARTS = ("_deformation", "_embedded", "_plain", "_records", "_stated", "_takes", "_surgery")

    def test_the_facade_inherits_the_container_alone(self):
        from pythontk.file_utils.mesh_convert.fbx._codec import _FbxMediaInternal

        self.assertEqual(FbxMedia.__bases__, (_FbxMediaInternal,))
        inherited = sorted(
            name
            for name in dir(FbxMedia)
            if not name.startswith("_") and name not in vars(FbxMedia) and callable(getattr(FbxMedia, name))
        )
        self.assertEqual(inherited, [], "every public call is the facade's own")

    def test_every_job_is_a_part(self):
        from pythontk.core_utils.class_property import ClassProperty

        parts = sorted(name for name, value in vars(FbxMedia).items() if isinstance(value, ClassProperty))
        self.assertEqual(parts, sorted(self.PARTS))

    def test_every_delegation_forwards_its_parts_signature(self):
        """The facade's copy of a signature cannot drift from its part's:
        the same names, kinds and defaults, in the same order."""
        import inspect

        def shape(call):
            return [(p.name, p.kind, p.default) for p in inspect.signature(call).parameters.values()]

        checked = 0
        for part_name in self.PARTS:
            part = getattr(FbxMedia, part_name)
            for name, member in vars(type(part)).items():
                if name.startswith("_") or not (callable(member) or isinstance(member, staticmethod)):
                    continue
                self.assertEqual(shape(getattr(FbxMedia, name)), shape(getattr(part, name)), name)
                checked += 1
        self.assertGreater(checked, 40)

    def test_a_subclass_override_reaches_a_parts_own_calls(self):
        tmp = TempArtifacts("fbx_media_facade", policy="scoped")
        self.addCleanup(tmp.cleanup)
        path = build_stingray_fbx(os.path.join(tmp.dir_path(), "m.fbx"), {}, name="m")

        class Stop(Exception):
            pass

        class Sub(FbxMedia):
            @classmethod
            def _load(cls, *args, **kwargs):
                raise Stop()

        with self.assertRaises(Stop):
            Sub.embedded(path)

    #: The private calls one part makes into another, as (caller, part, name):
    #: each would pull its helpers down into the base with it, so they stay
    #: declared here, and a new one is a choice made on purpose.
    CROSSINGS = {
        ("_deformation", "_takes", "_declare"),
        ("_records", "_embedded", "_add_media"),
        ("_records", "_takes", "_hold"),
        ("_records", "_takes", "_moved"),
        ("_surgery", "_embedded", "_dependency_names"),
        ("_surgery", "_embedded", "_video_records"),
        ("_surgery", "_records", "_drop_channel"),
    }

    def _part_trees(self):
        """``{part accessor: parsed source of its module}``."""
        import ast
        import inspect

        return {
            name: ast.parse(inspect.getsource(sys.modules[type(getattr(FbxMedia, name)).__module__]))
            for name in self.PARTS
        }

    def test_the_base_reads_only_its_own_names(self):
        """The container's code reaches nothing above it: every name the base
        reads on its class, and every one ``_TakeCurves`` reads on the class it
        is handed, is the base's own, not a name only the facade or a part holds."""
        import ast
        import inspect

        from pythontk.file_utils.mesh_convert.fbx import _codec

        tree = ast.parse(inspect.getsource(_codec))
        reach = {"_FbxMediaInternal": ("cls",), "_TakeCurves": ("media",)}
        missing = set()
        for cls in (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in reach):
            for node in ast.walk(cls):
                if not isinstance(node, ast.Attribute):
                    continue
                held = node.value
                through = (isinstance(held, ast.Name) and held.id in reach[cls.name]) or (
                    cls.name == "_TakeCurves"
                    and isinstance(held, ast.Attribute)
                    and held.attr == "_media"
                    and isinstance(held.value, ast.Name)
                    and held.value.id == "self"
                )
                if through and not hasattr(_codec._FbxMediaInternal, node.attr):
                    missing.add(f"{cls.name}: {node.attr}")
        self.assertEqual(sorted(missing), [])

    def test_the_parts_cross_only_where_declared(self):
        """A part reaches another part's privates only at the declared
        crossings (:attr:`CROSSINGS`)."""
        import ast

        found = set()
        for name, tree in self._part_trees().items():
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr in self.PARTS
                    and isinstance(node.value.value, ast.Attribute)
                    and node.value.value.attr == "_fm"
                ):
                    found.add((name, node.value.attr, node.attr))
        self.assertEqual(found, self.CROSSINGS)

    def test_no_part_reads_a_public_name_on_itself(self):
        """A part reads every public name through the facade (``self._fm``),
        never on itself, so an override or a patch on ``FbxMedia`` reaches the
        call a part makes as surely as a caller's."""
        import ast

        public = {name for name in dir(FbxMedia) if not name.startswith("_")}
        found = set()
        for name, tree in self._part_trees().items():
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self"
                    and node.attr in public
                ):
                    found.add(f"{name}: self.{node.attr}")
        self.assertEqual(sorted(found), [])

    def test_a_subclass_override_reaches_a_public_call_inside_another(self):
        """``keep_takes`` drops the undeclared takes through ``drop_takes``:
        a subclass's ``drop_takes`` is the one it calls."""
        tmp = TempArtifacts("fbx_media_facade", policy="scoped")
        self.addCleanup(tmp.cleanup)
        path = build_animated_fbx(
            os.path.join(tmp.dir_path(), "split.fbx"),
            ["Take 001", "Shot_A"],
            declared=["Shot_A"],
        )
        dropped = []

        class Sub(FbxMedia):
            @classmethod
            def drop_takes(cls, *args, **kwargs):
                dropped.append(kwargs.get("names"))
                return super().drop_takes(*args, **kwargs)

        self.assertEqual(Sub.keep_takes(path, ["Shot_A"])["takes"], ["Take 001"])
        self.assertEqual(dropped, [["Take 001"]])


if __name__ == "__main__":
    unittest.main()

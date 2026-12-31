# !/usr/bin/python
# coding=utf-8
"""Unit tests for GlbReader, FbxFile and ExportVerifier.

Fixtures are built byte-by-byte in the test — a minimal but well-formed GLB
(JSON + BIN chunks, animation, skin, images) and a minimal binary FBX
(64-bit record layout) — so the suite needs no checked-in binaries and no
network.

Run with:
    python -m pytest test_export_verify.py -v
    python test_export_verify.py
"""

import json
import math
import os
import shutil
import struct
import zlib
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from conftest import placed
from pythontk.file_utils.mesh_convert.export_verify import (
    ExportVerifier,
    FAIL,
    PASS,
    SKIP,
    WARN,
    _main,
)
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.file_utils.mesh_convert.export_fingerprint import ExportFingerprint
from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord
from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit, _SamplerBatch
from pythontk.file_utils.mesh_convert.glb.reader import GlbReader
from pythontk.math_utils.quaternion import Quaternion


# ---------------------------------------------------------------------------
# GLB fixture builder
# ---------------------------------------------------------------------------


def _pad4(data: bytes, pad: bytes) -> bytes:
    return data + pad * (-len(data) % 4)


def build_glb(
    path: str,
    nan_output: bool = False,
    drop_ibm: bool = False,
    stub_skin: bool = False,
    bad_skeleton: bool = False,
    undeclared_basisu: bool = False,
    clip_end: float = 0.5,
    clip_name: str = "Shot_1",
    record_fps: float = None,
    hold_frames: float = 0.0,
    hold_moves: bool = False,
    record_clips=None,
    record_version=None,
    record_on_carrier: bool = False,
) -> str:
    """Write a tiny, valid GLB: two nodes, one clip, one skin, two images.

    *record_fps* carries the ``animation`` record in the root ``extras``, as
    the conversion carries it: the scene's rate and one shot per name of
    *record_clips* (default: the one clip's), in *record_version* (default:
    the declared one) -- or, with *record_on_carrier*, as its JSON text on a
    ``data_export`` carrier node alone, as FBX2glTF transcribes it before the
    carry."""
    bin_parts = []
    views = []
    accessors = []

    def accessor(values, type_, component=5126, fmt="f"):
        flat = [c for v in values for c in (v if isinstance(v, tuple) else (v,))]
        payload = _pad4(struct.pack(f"<{len(flat)}{fmt}", *flat), b"\x00")
        offset = sum(len(p) for p in bin_parts)
        bin_parts.append(payload)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(payload)})
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[type_]
        columns = [flat[i::width] for i in range(width)]
        accessors.append(
            {
                "bufferView": len(views) - 1,
                "componentType": component,
                "count": len(values),
                "type": type_,
                "min": [min(c) for c in columns],
                "max": [max(c) for c in columns],
            }
        )
        return len(accessors) - 1

    key_times = [0.0, clip_end]
    translate_values = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
    scale_values = [(1.0, 1.0, 1.0), (3.0, 3.0, 3.0)]
    if nan_output:
        scale_values[1] = (float("nan"), 3.0, 3.0)
    if hold_frames:
        # A bake's trailing pad: one more key further down the timeline that
        # REPEATS the last pose, so the clip occupies frames it does not
        # animate. With hold_moves it genuinely animates instead.
        key_times.append(clip_end + hold_frames / 30.0)
        translate_values.append((7.0, 0.0, 0.0) if hold_moves else translate_values[-1])
        scale_values.append(scale_values[-1])
    times = accessor(key_times, "SCALAR")
    translations = accessor(translate_values, "VEC3")
    scales = accessor(scale_values, "VEC3")
    ibm = accessor([tuple(float(r == c) for r in range(4) for c in range(4))], "MAT4")
    positions = accessor([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], "VEC3")

    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
    ktx2 = b"\xabKTX 20\xbb\r\n\x1a\n" + b"\x00" * 8
    images = []
    for payload, mime in ((png, "image/png"), (ktx2, "image/ktx2")):
        offset = sum(len(p) for p in bin_parts)
        bin_parts.append(_pad4(payload, b"\x00"))
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(payload)})
        images.append({"bufferView": len(views) - 1, "mimeType": mime})

    gltf = {
        "asset": {"version": "2.0", "generator": "test"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"name": "root", "children": [1], "translation": [0.0, 1.0, 0.0]},
            {"name": "arm", "mesh": 0, "skin": 0},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": positions}}]}],
        "skins": [{"joints": [1], "inverseBindMatrices": ibm}],
        "images": images,
        "textures": [
            {"source": 0, "extensions": {"KHR_texture_basisu": {"source": 1}}}
        ],
        "materials": [{"name": "mat"}],
        "extensionsUsed": [] if undeclared_basisu else ["KHR_texture_basisu"],
        "animations": [
            {
                "name": clip_name,
                "channels": [
                    {
                        "sampler": 0,
                        "target": {"node": 1, "path": "translation"},
                    },
                    {"sampler": 1, "target": {"node": 1, "path": "scale"}},
                ],
                "samplers": [
                    {"input": times, "output": translations},
                    {
                        "input": times,
                        "output": scales,
                        "interpolation": "STEP",
                    },
                ],
            }
        ],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": sum(len(p) for p in bin_parts)}],
    }
    if drop_ibm:
        gltf["skins"][0].pop("inverseBindMatrices")
    if stub_skin:
        # Converter-style bookkeeping: IBM-less and referenced by nothing.
        gltf["skins"].append({"joints": [0]})
    if bad_skeleton:
        # A skeleton the skin's joints do not hang under: a stray root node.
        gltf["nodes"].append({"name": "stray"})
        gltf["scenes"][0]["nodes"].append(len(gltf["nodes"]) - 1)
        gltf["skins"][0]["skeleton"] = len(gltf["nodes"]) - 1
    if record_fps is not None:
        record = {
            "version": record_version or SceneRecords.SHOTS.version,
            "fps": record_fps,
            "shots": [{"clip": name} for name in record_clips or [clip_name]],
        }
        if record_on_carrier:
            props = {SceneRecords.SHOTS.key: {"type": "eFbxString", "value": json.dumps(record)}}
            gltf["nodes"].append(
                {"name": "data_export", "extras": {"fromFBX": {"userProperties": props}}}
            )
            gltf["scenes"][0]["nodes"].append(len(gltf["nodes"]) - 1)
        else:
            gltf["extras"] = {SceneRecords.SHOTS.key: record}

    json_chunk = _pad4(json.dumps(gltf).encode("utf-8"), b" ")
    bin_chunk = _pad4(b"".join(bin_parts), b"\x00")
    body = (
        struct.pack("<I4s", len(json_chunk), b"JSON")
        + json_chunk
        + struct.pack("<I4s", len(bin_chunk), b"BIN\x00")
        + bin_chunk
    )
    with open(path, "wb") as handle:
        handle.write(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    return path


# ---------------------------------------------------------------------------
# FBX fixture builder (64-bit record layout, version 7700)
# ---------------------------------------------------------------------------


class Longs(list):
    """An array property written with the ``l`` (int64 array) tag -- a
    curve's ``KeyTime``. *compress* writes it zlib-encoded, as Maya does."""

    def __init__(self, values, compress=False):
        super().__init__(values)
        self.compress = compress


def _fbx_prop(value) -> bytes:
    if isinstance(value, bytes):
        return b"S" + struct.pack("<I", len(value)) + value
    if isinstance(value, Longs):
        data = struct.pack(f"<{len(value)}q", *value)
        if value.compress:
            data = zlib.compress(data)
        return (
            b"l"
            + struct.pack("<III", len(value), int(value.compress), len(data))
            + data
        )
    if isinstance(value, int):
        return b"L" + struct.pack("<q", value)
    if isinstance(value, float):
        return b"D" + struct.pack("<d", value)
    raise TypeError(type(value))


def _fbx_record(name: str, props, children, offset: int) -> bytes:
    prop_bytes = b"".join(_fbx_prop(p) for p in props)
    name_bytes = name.encode("ascii")
    header_len = 24 + 1 + len(name_bytes)
    body = b""
    child_offset = offset + header_len + len(prop_bytes)
    for child in children:
        chunk = _fbx_record(child[0], child[1], child[2], child_offset)
        body += chunk
        child_offset += len(chunk)
    if children:
        body += b"\x00" * 25  # nested NULL sentinel
    end = offset + header_len + len(prop_bytes) + len(body)
    return (
        struct.pack("<QQQB", end, len(props), len(prop_bytes), len(name_bytes))
        + name_bytes
        + prop_bytes
        + body
    )


def _takes_section(windows):
    """The ``Takes`` section declaring each take's window, ``{take: (first
    frame, last frame)}`` at the fixtures' 30 fps -- what
    ``FbxFile.take_windows`` reads."""
    return (
        "Takes",
        [],
        [
            (
                "Take",
                [take.encode()],
                [
                    ("LocalTime", [first * TICK, last * TICK], []),
                    ("ReferenceTime", [first * TICK, last * TICK], []),
                ],
            )
            for take, (first, last) in windows.items()
        ],
    )


def build_fbx(path: str, takes=("Shot_1",), windows=None) -> str:
    """Write a tiny, valid binary FBX with Objects + Connections sections,
    and a ``Takes`` section declaring *windows* (``{take: (first, last)}``
    frames) when given."""
    objects_children = [
        ("Model", [1001, b"cube\x00\x01Model", b"Mesh"], []),
        ("AnimationCurveNode", [2001, b"T\x00\x01AnimCurveNode", b""], []),
    ]
    for i, take in enumerate(takes):
        objects_children.append(
            (
                "AnimationStack",
                [3001 + i, take.encode() + b"\x00\x01AnimStack", b""],
                [],
            )
        )
    roots = [
        ("Objects", [], objects_children),
        ("Connections", [], [("C", [b"OO", 2001, 1001], [])]),
    ]
    if windows:
        roots.append(_takes_section(windows))
    payload = b""
    offset = len(b"Kaydara FBX Binary  \x00\x1a\x00") + 4
    for name, props, children in roots:
        chunk = _fbx_record(name, props, children, offset)
        payload += chunk
        offset += len(chunk)
    payload += b"\x00" * 25  # top-level NULL sentinel
    with open(path, "wb") as handle:
        handle.write(b"Kaydara FBX Binary  \x00\x1a\x00")
        handle.write(struct.pack("<I", 7700))
        handle.write(payload)
    return path


#: FBX ticks per frame at the fixtures' 30 fps.
TICK = 46186158000 // 30


def build_take_fbx(path: str, takes, names=None, windows=None) -> str:
    """A binary FBX whose takes animate real curves.

    *takes* is ``{take: {(model, channel): (first_frame, last_frame)}}``; each
    curve gets a key on every frame of its span (zlib-encoded, as Maya writes
    them), wired stack <- layer <- curve node (on the model's
    ``Lcl Translation``) <- curve, the graph a DCC writes. A key
    ``(model, channel, layer)`` keys its curve on that layer of the take
    instead of ``BaseLayer``. *names* writes a model under another display
    name -- ``{"b": "a"}`` is two models both called ``a``, uids 1000 and
    1001 in sorted key order. *windows* (``{take: (first, last)}`` frames) is
    each take's declared window; a take it does not name declares its curves'
    extent, and one with no curve declares none.
    """
    names = names or {}
    declared = {
        take: (min(f for f, _ in curves.values()), max(last for _, last in curves.values()))
        for take, curves in takes.items()
        if curves
    }
    declared.update(windows or {})
    models = sorted({key[0] for curves in takes.values() for key in curves})
    model_ids = {model: 1000 + i for i, model in enumerate(models)}
    objects = [
        (
            "Model",
            [uid, names.get(model, model).encode() + b"\x00\x01Model", b"Mesh"],
            [],
        )
        for model, uid in model_ids.items()
    ]
    connections = []
    uid = 5000
    for take, curves in takes.items():
        stack, layer = uid, uid + 1
        uid += 2
        objects += [
            ("AnimationStack", [stack, take.encode() + b"\x00\x01AnimStack", b""], []),
            ("AnimationLayer", [layer, b"BaseLayer\x00\x01AnimLayer", b""], []),
        ]
        connections.append(("C", [b"OO", layer, stack], []))
        layers = {"BaseLayer": layer}
        for (model, channel, *on), (first, last) in curves.items():
            layer_name = on[0] if on else "BaseLayer"
            if layer_name not in layers:
                layers[layer_name] = uid
                uid += 1
                objects.append(
                    (
                        "AnimationLayer",
                        [uid - 1, layer_name.encode() + b"\x00\x01AnimLayer", b""],
                        [],
                    )
                )
                connections.append(("C", [b"OO", uid - 1, stack], []))
            layer = layers[layer_name]
            node, curve = uid, uid + 1
            uid += 2
            times = Longs(range(first * TICK, (last + 1) * TICK, TICK), compress=True)
            objects += [
                ("AnimationCurveNode", [node, b"T\x00\x01AnimCurveNode", b""], []),
                (
                    "AnimationCurve",
                    [curve, b"\x00\x01AnimCurve", b""],
                    [("KeyTime", [times], [])],
                ),
            ]
            connections += [
                ("C", [b"OO", node, layer], []),
                ("C", [b"OP", node, model_ids[model], b"Lcl Translation"], []),
                ("C", [b"OP", curve, node, channel.encode()], []),
            ]
    roots = [
        ("Objects", [], objects),
        ("Connections", [], connections),
        _takes_section(declared),
    ]
    payload = b""
    offset = len(b"Kaydara FBX Binary  \x00\x1a\x00") + 4
    for name, props, children in roots:
        chunk = _fbx_record(name, props, children, offset)
        payload += chunk
        offset += len(chunk)
    payload += b"\x00" * 25
    with open(path, "wb") as handle:
        handle.write(b"Kaydara FBX Binary  \x00\x1a\x00")
        handle.write(struct.pack("<I", 7700))
        handle.write(payload)
    return path


def build_truncated_fbx(path: str, inside: bytes = b"KeyTime") -> str:
    """A take FBX cut short part way through the first record named *inside*:
    by default inside its zlib-encoded key array, the cut a span read
    decompresses; ``b"Connections"`` cuts where nothing is decoded at all."""
    build_take_fbx(
        path, {"Take 001": {("lift", "d|Y"): (1, 2000), ("door", "d|Y"): (1, 2000)}}
    )
    with open(path, "rb") as handle:
        data = handle.read()
    at = data.index(inside) + len(inside)
    cut = data.index(b"\x78\x9c", at) + 40 if inside == b"KeyTime" else at + 30
    with open(path, "wb") as handle:
        handle.write(data[:cut])
    return path


def build_sidecar(path: str, clips, fps=30.0, version=None, record_fps=None) -> str:
    """*clips* are the shots the run declares, by clip name (a
    ``{"name": ...}`` take entry reads as its name): the ``animation``
    record's shots, one take each. *fps* is the scene's rate, which the
    record states (*record_fps*, when it states another); the
    ``render_effects`` record states none. *version* writes the record in another
    schema -- version 1 also stated each shot's range and the rate."""
    names = [c["name"] if isinstance(c, dict) else c for c in clips]
    shots = {
        "version": SceneRecords.SHOTS.version if version is None else version,
        "fps": fps if record_fps is None else record_fps,
        "shots": [{"clip": name} for name in names],
    }
    if version == 1:
        shots["fps"] = fps
        for entry in shots["shots"]:
            entry.update(start=0, end=15)
    data_export = {
        SceneRecords.SHOTS.key: shots,
        "render_effects": {"version": SceneRecords.VISIBILITY.version, "tracks": []},
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "format": 3,
                "hierarchy": {"paths": ["root", "root|arm"]},
                "data_export": data_export,
            },
            handle,
        )
    return path


# ---------------------------------------------------------------------------


class _FixtureCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="export_verify_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def path(self, name: str) -> str:
        return os.path.join(self.tmp, name)


class TestGlbReader(_FixtureCase):
    def setUp(self):
        super().setUp()
        self.reader = GlbReader.load(build_glb(self.path("asset.glb")))

    def test_counts_and_mimes(self):
        counts = self.reader.counts()
        self.assertEqual(counts["nodes"], 2)
        self.assertEqual(counts["animations"], 1)
        self.assertEqual(self.reader.image_mimes(), {"image/png": 1, "image/ktx2": 1})

    def test_accessor_decode(self):
        spans = self.reader.clip_spans()
        self.assertIn("Shot_1", spans)
        translations = self.reader.accessor(1)
        self.assertEqual(translations, [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)])

    def test_an_accessor_whose_bytes_are_not_in_the_bin_is_unreadable(self):
        """Added 2026-09-23: a view on another buffer, an embedded buffer that
        names an external file, or a compressed view decoded the BIN's bytes
        at its offsets -- plausible numbers, none of them the accessor's. Now
        the "unreadable" None every caller already handles."""
        view = self.reader.gltf["accessors"][1]["bufferView"]
        cases = {
            "another buffer": lambda g: g["bufferViews"][view].update(buffer=1),
            "external": lambda g: g["buffers"][0].update(uri="asset.bin"),
            "compressed": lambda g: g["bufferViews"][view].update(
                extensions={"EXT_meshopt_compression": {}}
            ),
        }
        for name, edit in cases.items():
            with self.subTest(name):
                reader = GlbReader.load(self.path("asset.glb"))
                edit(reader.gltf)
                self.assertIsNone(reader.accessor(1))

    def test_motion_span_drops_a_trailing_hold(self):
        """A held pose occupies frames without animating them."""
        reader = GlbReader.load(
            build_glb(self.path("held.glb"), clip_end=0.5, hold_frames=48)
        )
        span = reader.motion_span("Shot_1")
        self.assertIsNotNone(span)
        self.assertAlmostEqual(span[0], 0.0, places=6)
        self.assertAlmostEqual(span[1], 0.5, places=6)
        # The KEY extent still runs out to the pad -- the two differ, which
        # is the whole point of measuring motion separately.
        self.assertAlmostEqual(reader.clip_spans()["Shot_1"][1], 2.1, places=5)

    def test_motion_span_keeps_a_tail_that_actually_moves(self):
        reader = GlbReader.load(
            build_glb(
                self.path("moving.glb"),
                clip_end=0.5,
                hold_frames=48,
                hold_moves=True,
            )
        )
        self.assertAlmostEqual(reader.motion_span("Shot_1")[1], 2.1, places=5)

    def test_motion_span_sees_motion_that_accumulates_below_the_tolerance(self):
        """A slow pan is motion, even when no single step clears the threshold.

        ``motion_span`` compared each key only against the one before it, so a
        channel drifting by less than *tolerance* per key read as perfectly
        static however far it traveled. Measured: 400 keys stepping 0.0005
        each -- half the 1e-3 default -- move 0.2 m in total (a 13-second
        camera pan) and the method returned ``None``. The same 0.2 m delivered
        as one jump between two keys was detected, so the gate's answer
        depended on how the motion was distributed, not whether it happened.

        This matters because ``check_clips_vs_takes`` FAILs on motion past the
        last take and only WARNs on an inert margin -- so a slow drift out
        there was reported as a held pose and shipped.
        """
        reader = self._stub_reader(
            times=[(i / 30.0,) for i in range(400)],
            values=[(i * 0.0005, 0.0, 0.0) for i in range(400)],
        )
        span = reader.motion_span(0)
        self.assertIsNotNone(
            span, "0.2 m of travel reported as static because each step was small"
        )
        # Motion runs essentially the whole clip: it starts near the top and
        # continues to the end.
        self.assertLess(span[0], 0.5)
        self.assertGreater(span[1], 12.0)

    def test_motion_span_still_locates_a_single_late_jump(self):
        """The drift fix must not smear a discrete move across the clip: a
        channel that holds and then jumps once still reports only the jump."""
        reader = self._stub_reader(
            times=[(i / 30.0,) for i in range(400)],
            values=[(0.0, 0.0, 0.0)] * 399 + [(0.2, 0.0, 0.0)],
        )
        span = reader.motion_span(0)
        self.assertIsNotNone(span)
        self.assertAlmostEqual(span[0], 398 / 30.0, places=6)
        self.assertAlmostEqual(span[1], 399 / 30.0, places=6)

    def test_motion_span_drops_a_leading_hold_too(self):
        """Symmetry: a clip that waits, moves, then holds reports only the
        middle. The trailing half was covered; the leading half was not."""
        values = [(0.0, 0.0, 0.0)] * 10 + [(1.0, 0.0, 0.0)] * 10
        reader = self._stub_reader(
            times=[(i / 30.0,) for i in range(20)], values=values
        )
        span = reader.motion_span(0)
        self.assertAlmostEqual(span[0], 9 / 30.0, places=6)
        self.assertAlmostEqual(span[1], 10 / 30.0, places=6)

    @staticmethod
    def _stub_reader(times, values, interpolation="LINEAR"):
        """A GlbReader whose two decode seams are stubbed -- no file needed,
        so a sampler shape can be stated directly."""
        reader = GlbReader.__new__(GlbReader)
        reader.animation = lambda key: {
            "samplers": [{"input": 0, "output": 1, "interpolation": interpolation}]
        }
        reader.accessor = lambda i: times if i == 0 else values
        return reader

    def test_motion_span_is_none_when_nothing_moves(self):
        """No motion at all is not a zero-length span -- it is no span."""
        reader = GlbReader.load(self.path("asset.glb"))
        # Every channel changes by less than the threshold it is judged on.
        self.assertIsNone(reader.motion_span("Shot_1", tolerance=10.0))

    def test_sampler_frames_folds_multi_element_keys(self):
        """A key is not always one element -- and the ones that are not are
        exactly the channels a naive length check drops.

        ``weights`` stores one scalar per morph target per key, so a two-target
        channel has twice as many outputs as inputs; CUBICSPLINE triples any
        of them into (in-tangents, values, out-tangents). Comparing raw output
        counts against key counts skipped both, which would have read a morph
        animation as perfectly still.
        """
        fold = GlbReader._sampler_frames
        times = [(0.0,), (1.0,)]

        # Two morph targets, LINEAR: four scalars fold into two poses.
        self.assertEqual(
            fold(times, [(0.0,), (1.0,), (0.5,), (0.25,)], "LINEAR"),
            [(0.0, 1.0), (0.5, 0.25)],
        )
        # CUBICSPLINE VEC3: the middle of each triple is the pose.
        cubic = [
            (9.0, 9.0, 9.0),
            (1.0, 2.0, 3.0),
            (8.0, 8.0, 8.0),
            (7.0, 7.0, 7.0),
            (4.0, 5.0, 6.0),
            (6.0, 6.0, 6.0),
        ]
        self.assertEqual(
            fold(times, cubic, "CUBICSPLINE"),
            [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)],
        )
        # Ragged or impossible pairings are refused, never guessed at.
        self.assertIsNone(fold(times, [(0.0,), (1.0,), (2.0,)], "LINEAR"))
        self.assertIsNone(fold(times, [(0.0,), (1.0,)], "CUBICSPLINE"))
        self.assertIsNone(fold([], [(0.0,)], "LINEAR"))

    def test_motion_span_on_an_unknown_clip_is_none(self):
        self.assertIsNone(self.reader.motion_span("nope"))

    def test_sample_linear_midpoint(self):
        value = self.reader.sample("Shot_1", "arm", "translation", 0.25)
        self.assertAlmostEqual(value[0], 1.0, places=6)

    def test_sample_step_holds_previous_key(self):
        value = self.reader.sample("Shot_1", "arm", "scale", 0.49)
        self.assertEqual(value, (1.0, 1.0, 1.0))
        value = self.reader.sample("Shot_1", "arm", "scale", 0.5)
        self.assertEqual(value, (3.0, 3.0, 3.0))

    def test_sample_lands_on_a_step_key_whose_time_is_not_representable(self):
        """A frame that falls exactly ON a STEP key must read that key.

        glTF stores key times as float32 while callers compute the sample time
        in double (``(frame - zero) / fps``). For any frame whose time is not
        exactly representable the two differ in the last bits -- measured at
        6.4e-08 s for frame 356 of a 30 fps clip -- so an exact ``==`` compare
        falls through to "hold the previous key" and reports the transition one
        frame late. On a visibility channel, which ships as STEP zero-scale
        keys, that reads as a one-frame pop that is not in the file.
        """
        end = 88 / 30.0  # frame 88 at 30 fps: not exactly representable
        reader = GlbReader.load(build_glb(self.path("stepkey.glb"), clip_end=end))
        self.assertEqual(reader.sample("Shot_1", "arm", "scale", end), (3.0, 3.0, 3.0))

    def test_sample_rotation_is_a_slerp_along_the_shorter_arc(self):
        """glTF interpolates a LINEAR rotation spherically, the shorter way
        round. Component by component, a 90 degree key read halfway came back
        at 0.92 of unit length, and a key stored as its negative (the same
        rotation) swung through the long way."""
        half = math.sqrt(0.5)
        want = (0.0, 0.0, math.sin(math.radians(22.5)), math.cos(math.radians(22.5)))
        for label, end in (
            ("90 degrees about z", (0.0, 0.0, half, half)),
            ("the same key, negated", (0.0, 0.0, -half, -half)),
        ):
            with self.subTest(label):
                reader = GlbReader.__new__(GlbReader)
                reader.animation = lambda key: {
                    "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}],
                    "samplers": [{"input": 0, "output": 1}],
                }
                reader.accessor = lambda i, end=end: (
                    [(0.0,), (1.0,)] if i == 0 else [(0.0, 0.0, 0.0, 1.0), end]
                )
                got = reader.sample(0, 0, "rotation", 0.5)
                self.assertAlmostEqual(math.sqrt(sum(c * c for c in got)), 1.0, places=6)
                # q and -q are one rotation: compare by |dot|.
                self.assertAlmostEqual(abs(sum(a * b for a, b in zip(got, want))), 1.0, places=6)

    def test_world_position_composes_parent(self):
        # arm rides root's static +1 Y; at t=0.25 its own X is 1.0.
        x, y, z = self.reader.world_position("arm", time=0.25, animation="Shot_1")
        self.assertAlmostEqual(x, 1.0, places=6)
        self.assertAlmostEqual(y, 1.0, places=6)
        self.assertAlmostEqual(z, 0.0, places=6)

    def test_matrix_node_wins_over_animation_args(self):
        """A ``matrix`` node keeps its static matrix even when sampling args
        are supplied — glTF forbids animating such a node, and the TRS
        fallback would silently compose identity instead."""
        gltf = self.reader.gltf
        gltf["nodes"].append(
            {
                "name": "matrix_node",
                # column-major: translation (5, 6, 7)
                "matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1],
            }
        )
        gltf["scenes"][0]["nodes"].append(2)
        self.reader._names = None  # rebuild the name cache
        position = self.reader.world_position(
            "matrix_node", time=0.25, animation="Shot_1"
        )
        self.assertEqual(position, (5.0, 6.0, 7.0))

    def test_clip_end_frames(self):
        low, high, end_frame = self.reader.clip_spans(fps=30.0)["Shot_1"]
        self.assertEqual((low, high, end_frame), (0.0, 0.5, 15))

    def test_nan_findings_shallow_vs_deep(self):
        """Bounds-only misses a NaN the writer's min/max skipped; deep finds it.

        Python's ``min``/``max`` (and many writers') simply skip NaN, so the
        fixture's stamped bounds are clean while the data is poisoned — the
        exact writer-dependent gap the two tiers exist for.
        """
        self.assertEqual(self.reader.nan_findings(deep=True), [])
        bad = GlbReader.load(build_glb(self.path("nan.glb"), nan_output=True))
        self.assertEqual(bad.nan_findings(), [])  # bounds look clean
        self.assertTrue(bad.nan_findings(deep=True))


class TestFbxSkinningMethods(unittest.TestCase):
    """How each skin deforms, as the file states it (``SkinningType``): Maya
    writes it, and an importer that reads none deforms every skin linearly.
    Added: 2026-12-15"""

    @staticmethod
    def _file(skins):
        """An FBX holding a skinned mesh per ``(uid, model name, SkinningType)``,
        ``None`` a skin that states none."""

        def record(name, props, children=()):
            return {"name": name, "props": list(props), "children": list(children)}

        objects, links = [], []
        for uid, name, word in skins:
            objects += [
                record("Model", [uid, name + b"\x00\x01Model", b"Mesh"]),
                record("Geometry", [uid + 1, b"\x00\x01Geometry", b"Mesh"]),
                record(
                    "Deformer",
                    [uid + 2, b"\x00\x01Deformer", b"Skin"],
                    [record("SkinningType", [word])] if word else [],
                ),
            ]
            links += [(uid + 1, uid), (uid + 2, uid + 1), (uid, 0)]
        wires = [record("C", [b"OO", child, parent]) for child, parent in links]
        return FbxFile("x.fbx", 7500, [record("Objects", [], objects), record("Connections", [], wires)])

    def test_each_method_by_its_mesh(self):
        held = self._file(
            [
                (10, b"lin", b"Linear"),
                (20, b"dqs", b"DualQuaternion"),
                (30, b"mix", b"Blend"),
                (40, b"unsaid", None),
                (50, b"odd", b"SomethingNew"),
            ]
        )
        self.assertEqual(
            held.skinning_methods(),
            {"lin": "classicLinear", "dqs": "dualQuaternion", "mix": "weightBlended"},
        )

    def test_a_name_the_file_repeats_is_told_by_its_id(self):
        held = self._file([(10, b"hose", b"Linear"), (20, b"hose", b"DualQuaternion")])
        self.assertEqual(
            held.skinning_methods(), {"hose#10": "classicLinear", "hose#20": "dualQuaternion"}
        )


class TestFbxFile(_FixtureCase):
    def setUp(self):
        super().setUp()
        self.fbx = FbxFile.load(build_fbx(self.path("asset.fbx"), ("Shot_1", "Shot_2")))

    def test_version_and_sections(self):
        self.assertEqual(self.fbx.version, 7700)
        self.assertIsNotNone(self.fbx.section("Objects"))
        self.assertIsNotNone(self.fbx.section("Connections"))

    def test_census_and_takes(self):
        census = self.fbx.objects_census()
        self.assertEqual(census["Model"], 1)
        self.assertEqual(census["AnimationStack"], 2)
        self.assertEqual(self.fbx.take_names(), ["Shot_1", "Shot_2"])

    def test_connections(self):
        rows = self.fbx.connections()
        self.assertEqual(rows, [("OO", 2001, 1001, None)])

    def test_user_property_items_lists_every_user_property_in_file_order(self):
        """``(object, property, value)`` for every user property a kind of
        object carries, in one pass and file order -- a module's carrier,
        written ahead of the scene's, first -- each value as
        ``user_properties`` returns it. Added: 2026-10-20"""
        from test_fbx_media import build_carrier_fbx

        shots, lightmaps = SceneRecords.SHOTS.key, SceneRecords.LIGHTMAPS.key
        path = build_carrier_fbx(
            self.path("carriers.fbx"),
            {shots: {"version": 1}, "glow_weight": 0.5},
            others={"MOD:data_export": {lightmaps: {"version": 2}}},
        )
        fbx = FbxFile.load(path)
        items = fbx.user_property_items()
        self.assertEqual(
            items,
            [
                ("MOD:data_export", lightmaps, b'{"version": 2}'),
                ("data_export", shots, b'{"version": 1}'),
                ("data_export", "glow_weight", b"0.5"),
            ],
        )
        self.assertEqual(
            [value for _owner, key, value in items if key == shots],
            fbx.user_properties(shots),
        )
        self.assertEqual(fbx.user_property_items("Texture"), [])

    def test_a_carrier_under_a_group_is_named_with_its_path(self):
        """``object_path`` / ``user_properties(paths=True)`` /
        ``user_property_items(paths=True)``: a Model wired under another is
        named with the Models above it (``Module|data_export``), one at the
        scene root by its name alone -- what tells a grouped module's
        own-named carrier from the scene's. Added: 2026-11-08"""
        from test_fbx_media import build_carrier_fbx

        lightmaps = SceneRecords.LIGHTMAPS.key
        path = build_carrier_fbx(
            self.path("grouped.fbx"),
            {lightmaps: {"by": "scene"}},
            others={"data_export": {lightmaps: {"by": "module"}}},
            parents={"data_export": "Module"},
        )
        fbx = FbxFile.load(path)
        models = {
            fbx.object_path(record)
            for record in fbx.iter_objects()
            if record["name"] == "Model"
        }
        self.assertEqual(models, {"Crate", "Module", "Module|data_export", "data_export"})
        self.assertEqual(
            fbx.user_properties(lightmaps, named=True, paths=True),
            [
                ("Module|data_export", b'{"by": "module"}'),
                ("data_export", b'{"by": "scene"}'),
            ],
        )
        self.assertEqual(
            [owner for owner, _ in fbx.user_properties(lightmaps, named=True)],
            ["data_export", "data_export"],
            "without paths the two read alike",
        )
        self.assertEqual(
            [owner for owner, _key, _value in fbx.user_property_items(paths=True)],
            ["Module|data_export", "data_export"],
        )

    def test_raw_payloads_can_be_skipped_without_changing_the_census(self):
        """``raw_payloads=False`` leaves embedded media on disk -- a census
        that counts nodes and takes has no reason to hold hundreds of MB."""
        from test_fbx_media import build_fbx as build_media_fbx, png_bytes

        path = build_media_fbx(self.path("media.fbx"), {"wall.png": png_bytes((8, 8))})
        full, lean = FbxFile.load(path), FbxFile.load(path, raw_payloads=False)
        self.assertEqual(full.objects_census(), lean.objects_census())
        content = [
            child["props"][0]
            for fbx in (full, lean)
            for record in fbx.iter_objects()
            if record["name"] == "Video"
            for child in record["children"]
            if child["name"] == "Content"
        ]
        self.assertIsInstance(content[0], bytes)
        self.assertEqual(content[1], ("RAW", len(content[0])))

    def test_take_curves_reads_each_take_s_channels_and_their_spans(self):
        """The census a take split is judged by -- read from the key times
        alone (``span_arrays``), with the same answer a full decode gives."""
        path = build_take_fbx(
            self.path("takes.fbx"),
            {
                "Take 001": {("lift", "d|Y"): (1, 100), ("door", "d|Y"): (1, 100)},
                "A02": {("door", "d|Y"): (51, 100)},
            },
        )
        lean = FbxFile.load(path, span_arrays=("KeyTime",), raw_payloads=False)
        full = FbxFile.load(path, decode_arrays=("KeyTime",))
        curves = lean.take_curves()

        self.assertEqual(curves, full.take_curves())
        self.assertEqual(
            curves["A02"],
            {("door", "Lcl Translation", "d|Y"): (51 * TICK, 100 * TICK, 50)},
        )
        self.assertEqual(len(curves["Take 001"]), 2)

    def test_take_spans_is_each_take_s_key_extent_over_every_curve(self):
        """What FBX2glTF sizes a take by: the first and last key of ANY curve
        in it, whatever the take declares (measured 2026-10-04 on FBX2glTF
        0.13.1: a camera's focal length keyed at 3 opened a take whose
        transforms start at 10, and the take's own 1-120 span was ignored).
        So the converter rebases each clip onto exactly this first key."""
        path = build_take_fbx(
            self.path("spans.fbx"),
            {
                "Take 001": {("lift", "d|Y"): (10, 100), ("door", "d|Y"): (3, 120)},
                "A02": {("door", "d|Y"): (51, 100)},
            },
        )
        spans = FbxFile.load(
            path, span_arrays=("KeyTime",), raw_payloads=False
        ).take_spans()

        second = TICK / FbxFile.TICKS_PER_SECOND
        self.assertEqual(sorted(spans), ["A02", "Take 001"])
        self.assertAlmostEqual(spans["Take 001"][0], 3 * second)
        self.assertAlmostEqual(spans["Take 001"][1], 120 * second)
        self.assertAlmostEqual(spans["A02"][0], 51 * second)

    def test_take_spans_leaves_out_a_take_it_cannot_measure(self):
        """Read without key times, nothing can be measured -- and nothing is
        guessed."""
        path = build_take_fbx(self.path("spans.fbx"), {"T": {("a", "d|X"): (1, 10)}})
        self.assertEqual(FbxFile.load(path).take_spans(), {})

    def test_take_curves_without_key_times_still_counts_them(self):
        path = build_take_fbx(self.path("takes.fbx"), {"T": {("a", "d|X"): (1, 10)}})
        self.assertEqual(
            FbxFile.load(path).take_curves()["T"],
            {("a", "Lcl Translation", "d|X"): (None, None, 10)},
        )

    def test_same_named_targets_and_layered_curves_all_count(self):
        """A channel was keyed by its target's NAME, so a later curve replaced
        an earlier one: two models sharing a name (a production 12-shot Maya
        FBX holds 478 such names -- each referenced module brings its own), or
        one channel keyed on two layers. ``take_spans`` then measured whichever
        curve was written last: a stack keyed 1-100 measured 5-50, the origin
        every clip is cut against (2026-10-04 review). A name that is not
        unique among the targets is labeled ``name#uid``; a channel keyed on
        two layers is their union."""
        second = TICK / FbxFile.TICKS_PER_SECOND
        wide, narrow = (("a", "d|Y"), (1, 100)), (("b", "d|Y"), (5, 50))
        for order in ((wide, narrow), (narrow, wide)):
            with self.subTest("twins", order=[key for key, _ in order]):
                path = build_take_fbx(
                    self.path("twins.fbx"), {"Take 001": dict(order)}, names={"b": "a"}
                )
                fbx = FbxFile.load(path, span_arrays=("KeyTime",))
                self.assertEqual(
                    sorted(fbx.take_curves()["Take 001"]),
                    [
                        ("a#1000", "Lcl Translation", "d|Y"),
                        ("a#1001", "Lcl Translation", "d|Y"),
                    ],
                )
                first, last = fbx.take_spans()["Take 001"]
                self.assertAlmostEqual(first, 1 * second)
                self.assertAlmostEqual(last, 100 * second)
        base, layer = (("a", "d|Y"), (10, 50)), (("a", "d|Y", "Layer1"), (1, 100))
        for order in ((base, layer), (layer, base)):
            with self.subTest("layers", order=[key for key, _ in order]):
                path = build_take_fbx(self.path("layers.fbx"), {"T": dict(order)})
                self.assertEqual(
                    FbxFile.load(path, span_arrays=("KeyTime",)).take_curves()["T"],
                    {("a", "Lcl Translation", "d|Y"): (1 * TICK, 100 * TICK, 141)},
                )

    def test_a_truncated_file_is_refused_wherever_it_is_cut(self):
        """``ValueError``, as documented, whatever the cut lands in. Inside a
        zlib-encoded key array the span read raised ``zlib.error`` -- past
        every caller's ``(OSError, ValueError)``, out of a conversion's
        timeout budget (2026-10-04 review); anywhere else the reader parsed
        what was left and called the file sound."""
        for inside in (b"KeyTime", b"Connections"):
            path = build_truncated_fbx(self.path("cut.fbx"), inside)
            for kwargs in ({}, {"span_arrays": ("KeyTime",)}, {"decode_arrays": True}):
                with self.subTest(inside=inside, read=kwargs):
                    with self.assertRaises(ValueError) as caught:
                        FbxFile.load(path, raw_payloads=False, **kwargs)
                    self.assertIn("Truncated or corrupt FBX", str(caught.exception))

    def test_not_an_fbx(self):
        junk = self.path("junk.fbx")
        with open(junk, "wb") as handle:
            handle.write(b"not an fbx")
        self.assertFalse(FbxFile.is_fbx(junk))
        with self.assertRaises(ValueError):
            FbxFile.load(junk)


class TestFbxCurveEvaluation(unittest.TestCase):
    """The curve evaluator ``take_layout`` judges takes by: an FBX curve read
    the way Maya's importer reads it. Each key's ``KeyAttrFlags`` picks the
    segment after it -- constant, linear or cubic -- and a cubic key's slopes
    are STORED (user / broken tangents, value per second) or, for Maya's
    spline / clamped / auto keys, COMPUTED: Maya writes those slopes as 0 and
    recomputes them on import (measured, Maya 2025 / FBX 2020.3.6)."""

    @staticmethod
    def _curve(keys, flags, data=None, clamp=0.05):
        from test_fbx_media import FRAME, packed_weights

        data = data or [(0.0, 0.0, packed_weights(), 0.0)] * len(keys)
        return FbxFile._key_curve(
            {
                "KeyTime": [round(f * FRAME) for f, _ in keys],
                "KeyValueFloat": [v for _, v in keys],
                "KeyAttrFlags": list(flags),
                "KeyAttrDataFloat": [x for d in data for x in d],
                "KeyAttrRefCount": [1] * len(keys),
            },
            clamp=clamp,
        )

    @staticmethod
    def _at(curve, frame):
        from test_fbx_media import FRAME

        return FbxFile._evaluate_curve(curve, round(frame * FRAME))

    def test_constant_holds_and_constant_next_jumps(self):
        from test_fbx_media import CONSTANT, CONSTANT_NEXT

        curve = self._curve(
            [(0, 1.0), (10, 5.0), (20, 2.0)],
            [CONSTANT, CONSTANT | CONSTANT_NEXT, CONSTANT],
        )
        self.assertEqual(
            [self._at(curve, f) for f in (-3, 0, 5, 10, 15, 20, 30)],
            [1.0, 1.0, 1.0, 5.0, 2.0, 2.0, 2.0],
        )

    def test_linear_interpolates_in_time(self):
        from test_fbx_media import LINEAR

        curve = self._curve([(0, 0.0), (10, 10.0), (20, 0.0)], [LINEAR] * 3)
        self.assertAlmostEqual(self._at(curve, 2.5), 2.5)
        self.assertAlmostEqual(self._at(curve, 17), 3.0)

    def test_cubic_is_hermite_on_the_stored_slopes(self):
        """A user tangent's slopes are the stored ones, in value per SECOND:
        RightSlope on the key, the next key's left slope (NextLeftSlope) on
        the key before it."""
        from test_fbx_media import CUBIC, USER, packed_weights

        w = packed_weights()
        curve = self._curve(
            [(0, 0.0), (10, 10.0)],
            [CUBIC | USER] * 2,
            [(30.0, -30.0, w, 0.0), (0.0, 0.0, w, 0.0)],
        )
        # Hermite at the midpoint: mean + dt * (m0 - m1) / 8, dt = 1/3 s.
        self.assertAlmostEqual(self._at(curve, 5), 5.0 + (1 / 3) * 60.0 / 8)
        self.assertAlmostEqual(self._at(curve, 0), 0.0)
        self.assertAlmostEqual(self._at(curve, 10), 10.0)

    def test_weights_of_a_third_are_the_unweighted_curve(self):
        from test_fbx_media import (
            CUBIC,
            USER,
            WEIGHTED_NEXT_LEFT,
            WEIGHTED_RIGHT,
            packed_weights,
        )

        keys = [(0, 0.0), (10, 10.0)]
        data = [(30.0, -30.0, packed_weights(), 0.0), (0.0, 0.0, packed_weights(), 0.0)]
        plain = self._curve(keys, [CUBIC | USER] * 2, data)
        weighted = self._curve(
            keys, [CUBIC | USER | WEIGHTED_RIGHT | WEIGHTED_NEXT_LEFT] * 2, data
        )
        long_out = self._curve(
            keys,
            [CUBIC | USER | WEIGHTED_RIGHT | WEIGHTED_NEXT_LEFT] * 2,
            [(30.0, -30.0, packed_weights(0.8, 0.1), 0.0)] + data[1:],
        )
        for frame in (1, 2.5, 5, 7.5, 9):
            self.assertAlmostEqual(
                self._at(weighted, frame), self._at(plain, frame), places=3
            )
        # Weighted, time itself bends: the Bezier through (0, 0), (0.8, 8),
        # (0.9, 11), (1, 10) in (segment fraction, value), read at time 0.5
        # off a dense polyline of the curve -- an independent reference.
        right, left = int(0.8 * 9999) / 9999, int(0.1 * 9999) / 9999
        y1, y2 = 30.0 * right / 3, 10.0 + 30.0 * left / 3
        points = []
        for n in range(20001):
            s = n / 20000
            a = 1 - s
            points.append(
                (
                    3 * a * a * s * right + 3 * a * s * s * (1 - left) + s**3,
                    3 * a * a * s * y1 + 3 * a * s * s * y2 + 10.0 * s**3,
                )
            )
        (x0, v0), (x1, v1) = next(
            (p, q) for p, q in zip(points, points[1:]) if p[0] <= 0.5 <= q[0]
        )
        reference = v0 + (v1 - v0) * (0.5 - x0) / (x1 - x0)
        self.assertAlmostEqual(self._at(long_out, 5), reference, places=5)
        self.assertGreater(abs(reference - self._at(plain, 5)), 1.0)

    def test_computed_slopes_are_maya_s(self):
        """Maya's three computed tangents, per key (value per frame here, at
        30 fps): spline is the central difference (an end, its one secant);
        clamped is spline but flat beside a neighbor closer than 0.05 in
        Maya's internal unit -- radians on a rotation, so 2.865 degrees in the
        file; auto is flat at an end or an extremum, else spline capped at
        three times either side's secant (no overshoot)."""
        from test_fbx_media import (
            AUTO,
            CLAMP,
            CLAMP_PROGRESSIVE,
            CUBIC,
            TIME_INDEPENDENT,
        )

        keys = [(0, 1.0), (2, 1.5), (3, 4.0), (8, 4.2), (9, 0.0), (17, 0.1), (18, 6.0)]
        spline = CUBIC | AUTO | TIME_INDEPENDENT
        expected = {
            spline: [0.25, 1.0, 0.45, -0.666667, -0.455556, 0.666667, 5.9],
            spline | CLAMP: [0.25, 1.0, 0.45, -0.666667, -0.455556, 0.666667, 5.9],
            spline | CLAMP_PROGRESSIVE: [0.0, 0.75, 0.12, 0.0, 0.0, 0.0375, 0.0],
        }
        for flags, slopes in expected.items():
            curve = self._curve(keys, [flags] * len(keys))
            got = [FbxFile._out_slope(curve, i) / 30 for i in range(len(keys))]
            for i, (a, b) in enumerate(zip(got, slopes)):
                self.assertAlmostEqual(a, b, places=5, msg=(hex(flags), i))
            for i in range(1, len(keys)):
                self.assertAlmostEqual(
                    FbxFile._in_slope(curve, i), FbxFile._out_slope(curve, i)
                )
        clamped = self._curve(
            [(0, 0.0), (10, 5.0), (20, 5.04), (30, 10.0)], [spline | CLAMP] * 4
        )
        self.assertEqual([FbxFile._out_slope(clamped, i) for i in (1, 2)], [0.0, 0.0])
        rotation = self._curve(
            [(0, 0.0), (10, 5.0), (20, 7.8), (30, 20.0)],
            [spline | CLAMP] * 4,
            clamp=FbxFile._clamp_threshold("Lcl Rotation"),
        )
        self.assertEqual(FbxFile._out_slope(rotation, 1), 0.0)
        self.assertNotEqual(
            FbxFile._out_slope(
                self._curve(
                    [(0, 0.0), (10, 5.0), (20, 7.8), (30, 20.0)], [spline | CLAMP] * 4
                ),
                1,
            ),
            0.0,
        )

    def test_a_maya_written_file_evaluates_as_maya_reads_it(self):
        """Every tangent type Maya's exporter writes -- auto, spline, clamped
        (translation and rotation), linear, step, step-next, flat, plateau,
        broken fixed and weighted -- against Maya's own samples of the same
        file after re-importing it (``test_assets/fbx/maya_tangents.json``)."""
        folder = os.path.join(os.path.dirname(__file__), "test_assets", "fbx")
        with open(os.path.join(folder, "maya_tangents.json"), encoding="utf-8") as fh:
            truth = json.load(fh)
        model = FbxFile.load(os.path.join(folder, "maya_tangents.fbx"))._take_model()
        curves = {
            model["labels"][key]: channel["curve"]
            for key, channel in model["takes"][0]["channels"].items()
        }
        props = {"t": "Lcl Translation", "r": "Lcl Rotation", "s": "Lcl Scaling"}
        tick = FbxFile.TICKS_PER_SECOND / truth["fps"]
        samples = 0
        for name, entry in truth["curves"].items():
            node, attr = name.split(".")
            curve = curves[f"{node}.{props[attr[0]]}.d|{attr[1].upper()}"]
            first = entry["frames"][0]
            for i, value in enumerate(entry["values"]):
                frame = first + i * truth["step"]
                got = FbxFile._evaluate_curve(curve, round(frame * tick))
                self.assertAlmostEqual(got, value, delta=1e-6, msg=(name, frame))
                samples += 1
        self.assertEqual(len(truth["curves"]), 14)
        self.assertGreater(samples, 1400)

    def test_a_maya_written_curve_reads_as_the_key_curve_maya_plays(self):
        """``FbxFile.key_curve`` -- the file's keys, tangents, weights and
        steps as a host-free curve, on a reader's frames -- plays Maya's own
        samples of the same file, every tangent type, at its key times."""
        folder = os.path.join(os.path.dirname(__file__), "test_assets", "fbx")
        with open(os.path.join(folder, "maya_tangents.json"), encoding="utf-8") as fh:
            truth = json.load(fh)
        model = FbxFile.load(os.path.join(folder, "maya_tangents.fbx"))._take_model()
        curves = {
            model["labels"][key]: channel["curve"]
            for key, channel in model["takes"][0]["channels"].items()
        }
        props = {"t": "Lcl Translation", "r": "Lcl Rotation", "s": "Lcl Scaling"}
        tick = FbxFile.TICKS_PER_SECOND / truth["fps"]
        weighted = 0
        for name, entry in truth["curves"].items():
            node, attr = name.split(".")
            prop = props[attr[0]]
            stored = curves[f"{node}.{prop}.d|{attr[1].upper()}"]
            counts = [b - a for a, b in zip(stored.starts, [*stored.starts[1:], len(stored.times)])]
            arrays = {
                "KeyTime": stored.times,
                "KeyValueFloat": stored.values,
                "KeyAttrFlags": stored.flags,
                "KeyAttrDataFloat": [x for run in stored.data for x in run],
                "KeyAttrRefCount": counts,
            }
            curve = FbxFile.key_curve(arrays, prop, fps=truth["fps"], offset=0.0)
            self.assertEqual(curve.times(), [t / tick for t in stored.times], name)
            weighted += curve.weighted
            first = entry["frames"][0]
            for i, value in enumerate(entry["values"]):
                frame = first + i * truth["step"]
                self.assertAlmostEqual(curve.evaluate(frame), value, delta=1e-5, msg=(name, frame))
        self.assertGreater(weighted, 0, "the fixture's weighted curve reads weighted")

    def test_a_gap_before_a_one_key_seam_meets_the_key_that_is_kept(self):
        """Bug (review 2026-10-12): the run-wise union of following takes
        joined a gap to the next curve -- a ONE-key one seaming into the curve
        after it, whose seam keeps that curve's key and drops its own -- so
        the key before the gap took the dropped key's slope.  A [0, 3], B one
        key at 9 (+300/s), C [9, 12] (-300/s): A's last segment read +300 at
        9.  The key-by-key union is the reference."""
        from test_fbx_media import CUBIC, USER, packed_weights

        w = packed_weights()
        a = self._curve(
            [(0, 0.0), (3, 3.0)], [CUBIC | USER] * 2, [(0.0,) * 2 + (w, 0.0)] * 2
        )
        b = self._curve([(9, 10.0)], [CUBIC | USER], [(300.0, 300.0, w, 0.0)])
        c = self._curve(
            [(9, 10.0), (12, 0.0)],
            [CUBIC | USER] * 2,
            [(-300.0, -300.0, w, 0.0), (0.0, 0.0, w, 0.0)],
        )
        self.assertEqual(
            FbxFile._union_curves([a, b, c]), FbxFile._interleave_curves([a, b, c])
        )


class TestFbxTakeLayout(_FixtureCase):
    """``take_layout``: which of a file's takes, together, hold all its
    animation. One rule: the current take seeds the live set; a take that
    disagrees with it on a shared channel's overlap is stashed whole; one that
    agrees and adds keys is live; one that adds nothing is redundant."""

    T = ("cube", "Lcl Translation", "d|X")
    S = ("sphere", "Lcl Rotation", "d|Y")

    def _layout(self, takes, current=None, **kwargs):
        from test_fbx_media import build_curve_fbx

        path = build_curve_fbx(self.path("takes.fbx"), takes, current=current)
        return FbxFile.load(path).take_layout(**kwargs)

    @staticmethod
    def _verdict(layout):
        return layout["kind"], layout["live"], layout["redundant"], layout["stash"]

    @staticmethod
    def _frames(*args, **kwargs):
        from test_fbx_media import frames

        return frames(*args, **kwargs)

    def test_a_file_without_animation_is_none(self):
        layout = self._layout({})
        self.assertEqual(self._verdict(layout), ("none", [], [], []))
        self.assertEqual((layout["takes"], layout["current"]), ([], None))
        still = self._layout({"Take 001": {}})
        self.assertEqual(still["kind"], "none")
        self.assertEqual(still["live"], [])

    def test_one_take_is_single(self):
        layout = self._layout({"Take 001": {self.T: self._frames(1, 30)}})
        self.assertEqual(self._verdict(layout), ("single", ["Take 001"], [], []))
        self.assertEqual(layout["current"], "Take 001")
        (take,) = layout["takes"]
        self.assertEqual((take["name"], take["index"]), ("Take 001", 1))
        self.assertAlmostEqual(take["start"], 1 / 30)
        self.assertAlmostEqual(take["end"], 30 / 30)

    def _cover_and_slices(self):
        motion = {
            "Take 001": {
                self.T: self._frames(1, 100),
                self.S: self._frames(1, 100, lambda f: -f),
            }
        }
        for name, (a, b) in (("early", (1, 30)), ("late", (50, 70))):
            motion[name] = {
                self.T: self._frames(a, b),
                self.S: self._frames(a, b, lambda f: -f),
            }
        return motion

    def test_a_covering_take_is_covered_wherever_it_sits(self):
        """Maya's split beside its whole-timeline take [Take 001, early, late],
        and the same with the cover last: the slices add nothing."""
        takes = self._cover_and_slices()
        layout = self._layout(takes)
        self.assertEqual(
            self._verdict(layout), ("covered", ["Take 001"], ["early", "late"], [])
        )
        last = {name: takes[name] for name in ("early", "late", "Take 001")}
        layout = self._layout(last, current="early")
        self.assertEqual(
            self._verdict(layout), ("covered", ["Take 001"], ["early", "late"], [])
        )
        self.assertEqual([t["index"] for t in layout["takes"]], [1, 2, 3])

    def test_a_sparse_cover_is_judged_by_its_own_interpolation(self):
        """A Blender push: a simplified whole-scene take (two linear keys)
        over per-frame shots. Its keys agree with theirs only through its
        interpolation; stepped, the same keys disagree."""
        from test_fbx_media import CONSTANT, packed_weights

        shots = {
            "early": {self.T: self._frames(1, 30)},
            "late": {self.T: self._frames(50, 70)},
        }
        linear = {"Scene": {self.T: [(1, 0.5), (100, 50.0)]}, **shots}
        self.assertEqual(
            self._verdict(self._layout(linear)),
            ("covered", ["Scene"], ["early", "late"], []),
        )
        data = [(0.0, 0.0, packed_weights(), 0.0)] * 2
        stepped = {
            "Scene": {
                self.T: {
                    "keys": [(1, 0.5), (100, 50.0)],
                    "flags": [CONSTANT] * 2,
                    "data": data,
                }
            },
            **shots,
        }
        self.assertEqual(
            self._verdict(self._layout(stepped)),
            ("conflicted", ["Scene"], [], ["early", "late"]),
        )

    def test_shots_only_windows_are_merged(self):
        """Per-frame keys at each shot's own frames, every node in every take
        (still where idle), gaps between; a take that animates nothing is
        redundant."""
        takes = {
            "A": {
                self.T: self._frames(1, 30),
                self.S: self._frames(1, 30, lambda f: 2.0),
            },
            "B": {
                self.T: self._frames(41, 60),
                self.S: self._frames(41, 60, lambda f: f),
            },
            "Still": {},
            "C": {
                self.T: self._frames(71, 90, lambda f: 9.0),
                self.S: self._frames(71, 90),
            },
        }
        layout = self._layout(takes)
        self.assertEqual(
            self._verdict(layout), ("merged", ["A", "B", "C"], ["Still"], [])
        )
        self.assertEqual(
            [(t["name"], t["index"]) for t in layout["takes"]],
            [("A", 1), ("B", 2), ("Still", 3), ("C", 4)],
        )
        still = layout["takes"][2]
        self.assertEqual((still["start"], still["end"]), (None, None))

    def test_a_gap_zero_seam_is_a_seam_not_a_conflict(self):
        """Touching at one frame with one value is a seam; with two values the
        later take is stashed, and the layout says where."""
        seam = {
            "A": {self.T: self._frames(1, 50)},
            "B": {self.T: self._frames(50, 100)},
        }
        self.assertEqual(
            self._verdict(self._layout(seam)), ("merged", ["A", "B"], [], [])
        )
        jump = {
            "A": {self.T: self._frames(1, 50)},
            "B": {self.T: self._frames(50, 100, lambda f: f * 0.5 + 1.0)},
        }
        layout = self._layout(jump)
        self.assertEqual(self._verdict(layout), ("conflicted", ["A"], [], ["B"]))
        self.assertIn("frame 50", layout["conflicts"]["B"])
        self.assertIn("cube.Lcl Translation.d|X", layout["conflicts"]["B"])

    def test_per_object_stacks_are_merged(self):
        takes = {
            "cube|Action": {self.T: self._frames(1, 50)},
            "sphere|Action": {self.S: self._frames(1, 50, lambda f: -f)},
        }
        self.assertEqual(
            self._verdict(self._layout(takes)),
            ("merged", ["cube|Action", "sphere|Action"], [], []),
        )

    def test_a_clip_library_keeps_the_current_take_and_stashes_the_rest(self):
        """Same channel, same frames, different motion: alternatives. The
        file's current take plays (else the first); the rest go whole."""
        takes = {
            "Walk": {self.T: self._frames(1, 30)},
            "Run": {self.T: self._frames(1, 30, lambda f: f * 0.75)},
            "Idle": {
                self.T: self._frames(1, 30, lambda f: 0.0),
                self.S: self._frames(1, 30),
            },
        }
        self.assertEqual(
            self._verdict(self._layout(takes)),
            ("conflicted", ["Walk"], [], ["Run", "Idle"]),
        )
        self.assertEqual(
            self._verdict(self._layout(takes, current="Run")),
            ("conflicted", ["Run"], [], ["Walk", "Idle"]),
        )

    def test_a_take_adding_a_channel_only_it_animates_is_live(self):
        takes = {
            "Take 001": {self.T: self._frames(1, 100)},
            "X": {self.T: self._frames(1, 50), self.S: self._frames(1, 50)},
        }
        self.assertEqual(
            self._verdict(self._layout(takes)), ("merged", ["Take 001", "X"], [], [])
        )

    def test_values_match_within_a_relative_tolerance(self):
        """Absolute below 1, relative above: a float32 key at 10,000 carries
        about a thousandth, so an absolute 1e-4 would split one motion."""

        def seam(value_at_50, base=0.0):
            return {
                "A": {self.T: self._frames(1, 50, lambda f: base + f * 0.01)},
                "B": {
                    self.T: [(50, base + value_at_50)]
                    + self._frames(51, 60, lambda f: base + f * 0.01)
                },
            }

        self.assertEqual(self._layout(seam(0.50005))["kind"], "merged")
        self.assertEqual(self._layout(seam(0.5002))["kind"], "conflicted")
        self.assertEqual(self._layout(seam(0.75, base=10000.0))["kind"], "merged")
        self.assertEqual(
            self._layout(seam(0.75, base=10000.0), tolerance=0)["kind"], "conflicted"
        )

    def test_an_undecoded_file_reads_its_curves_itself(self):
        from test_fbx_media import build_curve_fbx

        path = build_curve_fbx(self.path("t.fbx"), self._cover_and_slices())
        decoded = FbxFile.load(path, decode_arrays=FbxFile.CURVE_ARRAYS)
        self.assertEqual(FbxFile.load(path).take_layout(), decoded.take_layout())
        spans = FbxFile.load(path, span_arrays=("KeyTime",))
        self.assertEqual(spans.take_layout(), decoded.take_layout())


class TestGlbTakes(_FixtureCase):
    """What a GLB's clips move, and which end on the next one's setup: as an
    FBX's takes say it (:class:`TestFbxTakeSetupJumps`), in glTF's own terms."""

    FPS = 30.0
    KINDS = {"translation": "VEC3", "rotation": "VEC4", "scale": "VEC3", "visible": "SCALAR"}

    def _glb(self, clips, rest=None):
        """*clips* ``{clip: {(node name, path): [values, a frame apart]}}`` as a
        GLB; path ``visible`` is ``KHR_node_visibility``'s channel."""
        names = list(dict.fromkeys(name for channels in clips.values() for name, _path in channels))
        nodes = [dict({"name": name.split("#")[0]}, **(rest or {}).get(name, {})) for name in names]
        edit = GlbEdit.new(
            self.path("takes.glb"),
            {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes},
        )
        batch = _SamplerBatch()
        planned = []
        for clip, channels in clips.items():
            for (name, path), rows in channels.items():
                flat = [c for row in rows for c in (row if isinstance(row, tuple) else (row,))]
                kind = batch.UNSIGNED_BYTE if path == "visible" else batch.FLOAT
                planned.append(
                    (clip, names.index(name), path, batch.slot([i / self.FPS for i in range(len(rows))]), batch.slot(flat, kind))
                )
        batch.commit(edit)
        animations = {clip: {"name": clip, "channels": [], "samplers": []} for clip in clips}
        gates = {(clip, name) for clip, channels in clips.items() for name, path in channels if path == "visible"}
        for clip, node, path, times, values in planned:
            held = "STEP" if (clip, names[node]) in gates and path in ("visible", "scale") else "LINEAR"
            sampler = batch.sampler(animations[clip], times, values, self.KINDS[path], held)
            target = {"node": node, "path": path}
            if path == "visible":
                pointer = f"/nodes/{node}/extensions/KHR_node_visibility/visible"
                target = {"path": "pointer", "extensions": {"KHR_animation_pointer": {"pointer": pointer}}}
            animations[clip]["channels"].append({"sampler": sampler, "target": target})
        edit.gltf["animations"] = list(animations.values())
        GlbEdit.write(edit)
        return GlbReader.load(self.path("takes.glb"))

    @staticmethod
    def _held_then(at, before=(0.0, 0.0, 0.0), after=(0.05, 0.0, 0.0), frames=110):
        return [before if i < at else after for i in range(frames + 1)]

    ONWARD = [(0.05 + i * 0.001, 0.0, 0.0) for i in range(60)]

    def test_a_clip_whose_last_change_jumps_onto_the_next_ones_first_pose(self):
        key = ("keys", "translation")
        reader = self._glb({"A01_1": {key: self._held_then(100)}, "A01_2": {key: self.ONWARD}})
        self.assertEqual(
            reader.take_setup_jumps(self.FPS),
            [{"take": "A01_1", "next": "A01_2", "target": "keys", "frame": 100, "shown": 10, "properties": ["translation"]}],
        )

    def test_a_turn_is_measured_as_an_angle_whichever_way_its_quaternion_is_signed(self):
        turned = tuple(Quaternion.from_axis_angle(1, 30.0))
        flipped = tuple(-v for v in turned)
        still, key = (0.0, 0.0, 0.0, 1.0), ("door", "rotation")
        jump = self._held_then(100, still, turned)
        (found,) = self._glb({"A": {key: jump}, "B": {key: [flipped] * 5}}).take_setup_jumps(self.FPS)
        self.assertEqual((found["frame"], found["properties"]), (100, ["rotation"]))
        signs = [turned if i % 2 else flipped for i in range(60)]
        self.assertEqual(self._glb({"A": {key: signs}, "B": {key: [turned] * 5}}).take_setup_jumps(self.FPS), [])

    def test_a_next_clip_that_leaves_the_node_alone_starts_it_at_rest(self):
        key, rest = ("keys", "translation"), {"keys": {"translation": [0.05, 0.0, 0.0]}}
        other = {("lamp", "translation"): self.ONWARD}
        (found,) = self._glb({"A": {key: self._held_then(100)}, "B": other}, rest).take_setup_jumps(self.FPS)
        self.assertEqual(found["target"], "keys")
        self.assertEqual(self._glb({"A": {key: self._held_then(100)}, "B": other}).take_setup_jumps(self.FPS), [])

    def test_hiding_a_node_is_no_setup_of_its_scale(self):
        """A GLB of ours states presence twice, as ``KHR_node_visibility`` and as
        a stepped scale; an FBX's jumps are its transforms' alone."""
        shown = [1 if i < 100 else 0 for i in range(111)]
        gate = {("lamp", "scale"): [(float(v),) * 3 for v in shown], ("lamp", "visible"): shown}
        gone = {("lamp", "scale"): [(0.0,) * 3] * 5, ("lamp", "visible"): [0] * 5}
        reader = self._glb({"A": gate, "B": gone})
        self.assertEqual(reader.take_setup_jumps(self.FPS), [])
        self.assertEqual([reader.moving_nodes(c) for c in ("A", "B")], [[0], []], "shown or hidden is moved")

    def test_a_node_is_moved_where_a_channel_of_it_changes(self):
        held = [(1.0, 0.0, 0.0)] * 5
        reader = self._glb({"A": {("keys", "translation"): self.ONWARD, ("lamp", "translation"): held}})
        self.assertEqual(reader.moving_nodes("A"), [0])

    def test_a_turn_signed_the_other_way_is_no_move(self):
        """A quaternion and its negative are one rotation. Added: 2026-12-06"""
        turned = tuple(Quaternion.from_axis_angle(1, 30.0))
        further = tuple(-v for v in Quaternion.from_axis_angle(1, 31.0))
        signs = [tuple(-v for v in turned) if i % 2 else turned for i in range(6)]
        reader = self._glb({"A": {("door", "rotation"): signs}, "B": {("door", "rotation"): signs + [further]}})
        self.assertEqual([reader.moving_nodes(c) for c in ("A", "B")], [[], [0]])

    def test_a_move_is_measured_in_the_worlds_unit(self):
        """A USD's GLB holds its stage's centimeters under a root scaled to
        meters: a rounding error of 50 of them is no move, 1 is."""
        near = [(50.0 + (0.0005 if i % 2 else 0.0), 0.0, 0.0) for i in range(60)]
        key = ("keys", "translation")
        for value, moves in ((near, []), ([(50.0 + i * 0.1, 0.0, 0.0) for i in range(60)], [0])):
            reader = self._glb({"A": {key: value}})
            reader.gltf["nodes"].append({"name": "root", "scale": [0.01] * 3, "children": [0]})
            reader._parents = None
            self.assertEqual(reader.moving_nodes("A"), moves)
        jump = self._held_then(100, after=(50.0005, 0.0, 0.0))
        reader = self._glb({"A": {key: jump}, "B": {key: [(50.0, 0.0, 0.0)] * 5}})
        self.assertEqual(reader.take_setup_jumps(self.FPS), [], "50 m, landing half a millimeter off")
        reader.gltf["nodes"].append({"name": "root", "scale": [0.01] * 3, "children": [0]})
        reader._parents = None
        self.assertEqual(len(reader.take_setup_jumps(self.FPS)), 1)

    def test_nodes_that_share_a_name_are_told_apart(self):
        clips = {
            "A": {("bolt", "translation"): self._held_then(100), ("bolt#2", "translation"): self._held_then(105)},
            "B": {("bolt", "translation"): self.ONWARD, ("bolt#2", "translation"): self.ONWARD},
        }
        found = self._glb(clips).take_setup_jumps(self.FPS)
        self.assertEqual([(j["target"], j["frame"]) for j in found], [("bolt#0", 100), ("bolt#1", 105)])


class TestFbxTakeSetupJumps(_FixtureCase):
    """``take_setup_jumps``: a take that ends on the NEXT take's setup.  Played
    alone (a clip per take, an interactive step), it shows the next step's
    first pose before its own step is over.

    Measured on a real course delivery (2026-11-22): the takes were ten
    frames apart, and a part held, then jumped onto the next take's first
    pose 11 and 21 frames before its take ended, or on its last frame --
    the jump keyed in the earlier take's tail, so no gap at the cut helps.
    Added: 2026-11-22
    """

    K = ("keys", "Lcl Translation", "d|Y")

    def _jumps(self, first, second, windows=None, **kwargs):
        from test_fbx_media import build_curve_fbx

        takes = {"A01_1": {self.K: first}, "A01_2": {self.K: second}}
        path = build_curve_fbx(self.path("takes.fbx"), takes, windows=windows)
        return FbxFile.load(path).take_setup_jumps(**kwargs)

    @staticmethod
    def _frames(*args, **kwargs):
        from test_fbx_media import frames

        return frames(*args, **kwargs)

    def _held_then(self, at, value=5.0):
        """Frames 0-110: 0 until *at*, *value* from it on."""
        return self._frames(0, 110, lambda f: value if f >= at else 0.0)

    def _onward(self, start=5.0):
        """Frames 120-230, from *start*, moving."""
        return self._frames(120, 230, lambda f: start + (f - 120) * 0.1)

    def test_a_take_whose_last_change_jumps_onto_the_next_takes_first_pose(self):
        (found,) = self._jumps(self._held_then(100), self._onward())
        self.assertEqual(
            found,
            {
                "take": "A01_1",
                "next": "A01_2",
                "target": "keys",
                "frame": 100,
                "shown": 10,
                "properties": ["Lcl Translation"],
            },
        )

    def test_a_jump_on_the_takes_last_frame(self):
        (found,) = self._jumps(self._held_then(110), self._onward())
        self.assertEqual((found["frame"], found["shown"]), (110, 0))

    def test_a_smooth_move_that_ends_where_the_next_take_begins_is_no_jump(self):
        ramp = self._frames(0, 110, lambda f: f * 5.0 / 110)
        self.assertEqual(self._jumps(ramp, self._onward()), [])

    def test_a_jump_that_lands_elsewhere_is_the_takes_own(self):
        self.assertEqual(self._jumps(self._held_then(100), self._onward(start=9.0)), [])

    def test_a_pose_shown_long_enough_is_an_action_of_its_own(self):
        early = self._held_then(40)  # shown 70 frames: over two seconds at 30 fps
        self.assertEqual(self._jumps(early, self._onward()), [])
        (found,) = self._jumps(early, self._onward(), hold=3.0)
        self.assertEqual(found["shown"], 70)

    def test_a_jump_the_take_moves_on_from_is_not_its_last_change(self):
        moved_on = self._frames(
            0, 110, lambda f: 0.0 if f < 100 else 5.0 if f < 105 else 5.0 + (f - 104)
        )
        self.assertEqual(self._jumps(moved_on, self._onward(start=11.0)), [])

    def test_the_takes_are_judged_in_timeline_order_by_their_windows(self):
        from test_fbx_media import build_curve_fbx

        takes = {"A01_2": {self.K: self._onward()}, "A01_1": {self.K: self._held_then(100)}}
        path = build_curve_fbx(self.path("takes.fbx"), takes)
        (found,) = FbxFile.load(path).take_setup_jumps()
        self.assertEqual((found["take"], found["next"]), ("A01_1", "A01_2"))

    def test_takes_that_each_start_at_zero_play_in_the_files_order(self):
        """A file whose takes share one start states no timeline: the longest
        read as a whole-timeline take beside its slices, and no jump was found."""
        from test_fbx_media import build_curve_fbx

        onward = self._frames(0, 60, lambda f: 5.0 + f * 0.1)
        takes = {"A02": {self.K: self._held_then(100)}, "A01": {self.K: onward}}
        path = build_curve_fbx(self.path("takes.fbx"), takes)
        (found,) = FbxFile.load(path).take_setup_jumps()
        self.assertEqual((found["take"], found["next"], found["frame"]), ("A02", "A01", 100))

    def test_a_take_covering_the_others_is_no_step_between_them(self):
        """A whole-timeline take beside its slices sorted between them and
        hid the jump from A01_1 to A01_2."""
        from test_fbx_media import build_curve_fbx

        first, second = self._held_then(100), self._onward()
        takes = {
            "A01_1": {self.K: first},
            "A01_2": {self.K: second},
            "Take 001": {self.K: first + second},
        }
        path = build_curve_fbx(self.path("takes.fbx"), takes)
        (found,) = FbxFile.load(path).take_setup_jumps()
        self.assertEqual((found["take"], found["next"]), ("A01_1", "A01_2"))

    def test_fewer_than_two_takes_have_no_next(self):
        from test_fbx_media import build_curve_fbx

        path = build_curve_fbx(self.path("one.fbx"), {"A01_1": {self.K: self._held_then(100)}})
        self.assertEqual(FbxFile.load(path).take_setup_jumps(), [])

    def test_a_change_below_the_tolerance_is_no_change(self):
        small = self._held_then(100, value=5.0)
        self.assertEqual(len(self._jumps(small, self._onward())), 1)
        # The jump is 5: a tolerance above it reads the take as held throughout.
        self.assertEqual(self._jumps(small, self._onward(), tolerance=6.0), [])

    def test_a_negative_hold_is_refused(self):
        with self.assertRaises(ValueError):
            self._jumps(self._held_then(100), self._onward(), hold=-1)


class TestFbxTakeChannels(_FixtureCase):
    """``check_fbx_take_channels``: a declared take that lost a channel to the
    split, or stops short of its window, is a shot an engine plays wrong."""

    WINDOWS = [
        {"name": "A01", "start": 1, "end": 50},
        {"name": "A02", "start": 51, "end": 100},
    ]

    def _run(self, takes, names=None, clips=None):
        fbx = build_take_fbx(
            self.path("asset.fbx"),
            takes,
            names=names,
            windows={w["name"]: (w["start"], w["end"]) for w in self.WINDOWS},
        )
        sidecar = build_sidecar(
            self.path("s.json"), self.WINDOWS if clips is None else clips
        )
        rows = (
            ExportVerifier(fbx=fbx, sidecar=sidecar)
            .run(["check_fbx_take_channels"])
            .rows
        )
        return [(row.status, row.detail) for row in rows]

    def _exact(self):
        """One take per shot, each keying every channel across its window."""
        keys = (("lift", "d|Y"), ("door", "d|Y"))
        return {
            "A01": {key: (1, 50) for key in keys},
            "A02": {key: (51, 100) for key in keys},
        }

    def test_exact_slices_pass(self):
        rows = self._run(self._exact())
        self.assertEqual([status for status, _ in rows], ["PASS"], rows)
        self.assertIn("2 take(s) carry all 2 animated channel(s)", rows[0][1])

    def test_a_channel_lost_to_the_split_fails_naming_it(self):
        """The measured loss: a node keyed only inside A01 has no channel in A02."""
        takes = self._exact()
        del takes["A02"][("lift", "d|Y")]
        rows = self._run(takes)
        self.assertEqual([status for status, _ in rows], ["FAIL"], rows)
        self.assertIn("A02", rows[0][1])
        self.assertIn("lift.Lcl Translation.d|Y", rows[0][1])

    def test_a_take_keyed_short_of_its_window_fails(self):
        """The other half: a take whose keys stop at its last in-window key."""
        takes = self._exact()
        takes["A01"][("door", "d|Y")] = (1, 40)
        rows = self._run(takes)
        self.assertEqual([status for status, _ in rows], ["FAIL"], rows)
        self.assertIn("short of the take's 1-50 window", rows[0][1])

    def test_no_shots_declared_has_no_takes_to_slice(self):
        rows = self._run({"Take 001": {("lift", "d|Y"): (1, 100)}}, clips=[])
        self.assertEqual([status for status, _ in rows], ["SKIP"], rows)

    def test_a_take_with_no_curves_fails(self):
        """A shot's take whose stack carries no curve at all -- the split's
        worst case, every channel lost -- read as ABSENT: skipped as
        ``fbx_takes``' to name, and that gate checks names alone, so it passed
        both (2026-10-04 review). Present, it is judged like any take: it
        lacks every channel another shot's take animates. With every take
        hollow, nothing is animated anywhere: still shots."""
        takes = self._exact()
        takes["A02"] = {}
        rows = self._run(takes)
        self.assertEqual([status for status, _ in rows], ["FAIL"], rows)
        self.assertIn("A02: 2 channel(s)", rows[0][1])

        takes["A01"] = {}
        rows = self._run(takes)
        self.assertEqual([status for status, _ in rows], ["PASS"], rows)

    def test_a_twin_s_channel_lost_to_the_split_fails(self):
        """Two nodes sharing a name were one channel to the gate, so a shot
        that lost one twin's curve still held the other's and passed."""
        takes = {
            "A01": {("a", "d|Y"): (1, 50), ("b", "d|Y"): (1, 50)},
            "A02": {("a", "d|Y"): (51, 100)},
        }
        rows = self._run(takes, names={"b": "a"})
        self.assertEqual([status for status, _ in rows], ["FAIL"], rows)
        self.assertIn("A02: 1 channel(s)", rows[0][1])
        self.assertIn("a#1001.Lcl Translation.d|Y", rows[0][1])


class TestExportVerifier(_FixtureCase):
    def _good_pair(self):
        glb = build_glb(self.path("asset.glb"))
        fbx = build_take_fbx(
            self.path("asset.fbx"), {"Shot_1": {("cube", "d|X"): (0, 15)}}
        )
        build_sidecar(
            self.path(".asset.scene_data.json"),
            [{"name": "Shot_1", "start": 0, "end": 15}],
        )
        return glb, fbx

    def test_good_pair_passes(self):
        glb, fbx = self._good_pair()
        report = ExportVerifier(glb=glb, fbx=fbx).run()
        self.assertTrue(report.ok, report.summary())
        statuses = {row.check: row.status for row in report.rows}
        self.assertEqual(statuses["clips_vs_takes"], PASS)
        self.assertEqual(statuses["fbx_takes"], PASS)

    # ---- one take per shot (2026-11-05) -----------------------------------

    def _per_shot(self, takes=("Shot_1",), clips=("Shot_1",)):
        """A GLB whose clips are *clips* and an FBX whose takes are *takes*,
        beside a record declaring the one shot ``Shot_1``."""
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        glb = build_glb(self.path("asset.glb"), clip_name=clips[0])
        if len(clips) > 1:
            with MeshConvert.open_glb(glb) as edit:
                first = edit.gltf["animations"][0]
                for name in clips[1:]:
                    edit.gltf["animations"].append({**first, "name": name})
                edit.dirty = True
        fbx = build_take_fbx(
            self.path("asset.fbx"), {take: {("cube", "d|X"): (0, 15)} for take in takes}
        )
        build_sidecar(self.path(".asset.scene_data.json"), ["Shot_1"])
        return glb, fbx

    def test_one_take_per_shot_passes(self):
        glb, fbx = self._per_shot()
        report = ExportVerifier(glb=glb, fbx=fbx).run(
            ["check_clips_vs_takes", "check_fbx_takes", "check_cross_clips"]
        )
        self.assertTrue(report.ok, report.summary())
        self.assertEqual({r.status for r in report.rows}, {PASS}, report.summary())

    def test_a_take_no_node_is_keyed_in_fails(self):
        """An importer makes no clip of a take that keys no node (measured in
        an engine's importer, 2026-12-06), so a shot that only fades or speaks would
        play nowhere: the exporters hold it (``FbxMedia.hold_takes``)."""
        self._per_shot()
        fbx = build_fbx(self.path("asset.fbx"), ("Shot_1",))
        report = ExportVerifier(fbx=fbx).run(["check_fbx_takes"])
        self.assertEqual([r.status for r in report.rows], [FAIL], report.summary())
        self.assertIn("no node is keyed in ['Shot_1']", report.rows[0].detail)

    def test_a_whole_timeline_take_beside_the_shots_fails(self):
        """A file of shots carries one take per shot and no other: the
        whole-timeline take Maya writes beside a split (``Take 001``), or a
        clip converted from it, is named as what should not be there."""
        glb, fbx = self._per_shot(
            takes=("Shot_1", "Take 001"), clips=("Shot_1", "Take 001")
        )
        report = ExportVerifier(glb=glb, fbx=fbx).run(
            ["check_clips_vs_takes", "check_fbx_takes"]
        )
        rows = {row.check: row for row in report.rows}
        self.assertEqual(rows["fbx_takes"].status, FAIL, report.summary())
        self.assertEqual(rows["clips_vs_takes"].status, FAIL, report.summary())
        for row in rows.values():
            self.assertIn("'Take 001'", row.detail)
            self.assertIn("no whole-timeline take", row.detail)

    def test_a_version_1_record_is_refused_with_its_fix(self):
        """A record of the schema that stated ranges and clip modes is not
        read as this one: every gate reading the shots FAILs, naming the
        version and the cure -- a re-export."""
        glb, fbx = self._per_shot()
        build_sidecar(self.path(".asset.scene_data.json"), ["Shot_1"], version=1)
        report = ExportVerifier(glb=glb, fbx=fbx).run(
            ["check_clips_vs_takes", "check_fbx_takes", "check_fbx_take_channels"]
        )
        self.assertEqual([r.status for r in report.rows], [FAIL] * 3, report.summary())
        for row in report.rows:
            self.assertIn(
                f"the delivery's {SceneRecords.SHOTS.key} record is version 1 and this "
                f"reads version {SceneRecords.SHOTS.version} only: nothing of it is read; "
                "export the delivery again",
                row.detail,
            )

    # ---- the rate the record states (2026-11-05) ---------------------------

    def _rated_fbx(self):
        """A real FBX of one take, ``Shot_1``, at 30 fps (``TimeMode`` 6)."""
        from test_fbx_media import build_curve_fbx

        return build_curve_fbx(
            self.path("asset.fbx"),
            {"Shot_1": {("cube", "Lcl Translation", "d|X"): [(0, 0.0), (15, 1.0)]}},
        )

    def test_the_records_rate_is_the_fbxs_time_mode(self):
        """The ``animation`` record states the scene's rate for a reader that
        has none of its own (a GLB's); the FBX states its own, and the two
        must agree -- read off the sidecar's record and the GLB's alike."""
        fbx = self._rated_fbx()
        glb = build_glb(self.path("asset.glb"), record_fps=30.0)
        build_sidecar(self.path(".asset.scene_data.json"), ["Shot_1"], fps=30.0)
        report = ExportVerifier(glb=glb, fbx=fbx).run(["check_animation_rate"])
        self.assertEqual([r.status for r in report.rows], [PASS], report.summary())

    def test_a_record_stating_another_rate_than_the_fbx_fails(self):
        fbx = self._rated_fbx()
        glb = build_glb(self.path("asset.glb"), record_fps=24.0)
        build_sidecar(
            self.path(".asset.scene_data.json"), ["Shot_1"], fps=30.0, record_fps=25.0
        )
        report = ExportVerifier(glb=glb, fbx=fbx).run(["check_animation_rate"])
        self.assertEqual([r.status for r in report.rows], [FAIL, FAIL], report.summary())
        details = " ".join(r.detail for r in report.rows)
        for stated in ("24", "25"):
            self.assertIn(stated, details)
        self.assertIn("30", details)

    def test_the_rate_gate_skips_without_an_fbx_or_a_stated_rate(self):
        glb = build_glb(self.path("asset.glb"), record_fps=30.0)
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_animation_rate"])
        self.assertEqual([r.status for r in report.rows], [SKIP])
        report = ExportVerifier(fbx=self._rated_fbx(), sidecar=None).run(
            ["check_animation_rate"]
        )
        self.assertEqual([r.status for r in report.rows], [SKIP])

    def test_the_glbs_clips_are_its_records_shots_by_name(self):
        """Every shot the GLB's record names plays the animation of its clip's
        name: the join every reader makes."""
        glb = build_glb(self.path("asset.glb"), record_fps=30.0)
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_shot_clips"])
        self.assertEqual([r.status for r in report.rows], [PASS], report.summary())
        glb = build_glb(
            self.path("other.glb"), record_fps=30.0, record_clips=["Shot_1", "Shot_2"]
        )
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_shot_clips"])
        self.assertEqual([r.status for r in report.rows], [FAIL], report.summary())
        self.assertIn("Shot_2", report.rows[0].detail)
        plain = build_glb(self.path("plain.glb"))
        report = ExportVerifier(glb=plain, sidecar=None).run(["check_glb_shot_clips"])
        self.assertEqual([r.status for r in report.rows], [SKIP])

    def test_a_glb_record_of_another_version_fails_the_gates_that_read_it(self):
        """The GLB's ``animation`` record of another version was passed over
        in silence: the shot-clip gate SKIPped as if the file carried none and
        the rate gate held nothing to the FBX. Each gate reading it FAILs with
        the one sentence every reader says (``SceneRecords.accepted``), as the
        sidecar's record does. Added: 2026-12-04"""
        spec = SceneRecords.SHOTS
        glb = build_glb(self.path("asset.glb"), record_fps=30.0, record_version=spec.version - 1)
        refusal = (
            f"the delivery's {spec.key} record is version {spec.version - 1} and this reads "
            f"version {spec.version} only: nothing of it is read; export the delivery again"
        )
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_shot_clips"])
        self.assertEqual([(r.status, r.detail) for r in report.rows], [(FAIL, refusal)])
        report = ExportVerifier(glb=glb, fbx=self._rated_fbx(), sidecar=None).run(
            ["check_animation_rate"]
        )
        self.assertEqual(
            [(r.status, r.detail) for r in report.rows],
            [(FAIL, f"the GLB's record: {refusal}")],
        )

    def test_a_record_only_a_carrier_holds_is_not_what_a_viewer_reads(self):
        """The gates hold what a viewer of the GLB reads: the root extras'
        record alone (the WebXR viewer reads nothing else). A GLB whose
        ``animation`` record rode only a converted carrier PASSed both gates,
        read through the carrier fallback a build's passes use, while a
        viewer gets no record from it. Added: 2026-12-04"""
        glb = build_glb(self.path("asset.glb"), record_fps=30.0, record_on_carrier=True)
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_shot_clips"])
        self.assertEqual(
            [(r.status, r.detail) for r in report.rows],
            [(SKIP, f"no data_export.{SceneRecords.SHOTS.key} record")],
        )
        report = ExportVerifier(glb=glb, fbx=self._rated_fbx(), sidecar=None).run(
            ["check_animation_rate"]
        )
        self.assertEqual(
            [(r.status, r.detail) for r in report.rows], [(SKIP, "no record states a rate")]
        )

    def test_a_sidecar_record_a_reader_refuses_fails_the_rate_gate(self):
        """The sidecar's ``animation`` record of another version is no rate
        a reader reads: the gate FAILs with the one sentence every reader
        says, named as the sidecar's, beside the GLB's record it still
        holds to the FBX. Added: 2026-12-04"""
        spec = SceneRecords.SHOTS
        build_sidecar(self.path(".asset.scene_data.json"), ["Shot_1"], version=spec.version - 1)
        glb = build_glb(self.path("asset.glb"), record_fps=30.0)
        report = ExportVerifier(glb=glb, fbx=self._rated_fbx()).run(["check_animation_rate"])
        self.assertEqual(
            [(r.status, r.detail) for r in report.rows],
            [
                (
                    FAIL,
                    f"the sidecar's record: the delivery's {spec.key} record is version "
                    f"{spec.version - 1} and this reads version {spec.version} only: "
                    "nothing of it is read; export the delivery again",
                )
            ],
        )

    def test_the_retired_clip_origin_gate_is_gone(self):
        """No clip is cut from a whole-timeline stack, so there is no origin
        to judge: the gate retired with it (its moved-names row names the
        gate that judges each clip against its own take)."""
        import pythontk

        glb, fbx = self._per_shot()
        verifier = ExportVerifier(glb=glb, fbx=fbx)
        self.assertNotIn("check_clip_origin", verifier.gate_names())
        self.assertEqual(
            pythontk.MOVED_NAMES["ExportVerifier.check_clip_origin"][0],
            "pythontk.ExportVerifier.check_clips_vs_takes",
        )

    def test_fps_comes_from_the_sidecar_not_a_hardcoded_30(self):
        """Every frame a gate quotes is scaled by the rate it assumes.

        ``TaskManager.verify_deliverables`` passes only paths, so a 24 or 60
        fps scene was measured at 30 and every frame count came out wrong by
        the ratio. The rate rides the ``animation`` record (the
        ``render_effects`` and ``audio`` records state none).
        """
        glb = build_glb(self.path("asset.glb"), clip_end=1.0)  # 1 second
        fbx = build_fbx(self.path("asset.fbx"), ("Shot_1",), windows={"Shot_1": (0, 30)})
        build_sidecar(self.path(".asset.scene_data.json"), ["Shot_1"], fps=24.0)
        verifier = ExportVerifier(glb=glb, fbx=fbx)
        self.assertEqual(verifier.fps, 24.0)
        # 1 s of clip against the take's 0-30 window at 30 fps: 1 s too.
        report = verifier.run(["check_clips_vs_takes"])
        self.assertTrue(report.ok, report.summary())

    def test_a_sidecar_may_be_handed_over_as_its_data(self):
        """A run that leaves its records out of the file writes none to a
        sidecar either, and its takes are still held to the shots it
        published. Added: 2026-12-07"""
        with open(build_sidecar(self.path("held.json"), ["A01"], fps=24.0), encoding="utf-8") as handle:
            held = json.load(handle)
        verifier = ExportVerifier(glb=build_glb(self.path("asset.glb")), sidecar=held)
        self.assertEqual(verifier.fps, 24.0)
        rows = verifier.run(["check_clips_vs_takes"]).rows
        self.assertTrue(rows and all(row.status != "SKIP" for row in rows), rows)

    def test_explicit_fps_overrides_the_sidecar(self):
        glb = build_glb(self.path("asset.glb"))
        build_sidecar(self.path(".asset.scene_data.json"), [], fps=24.0)
        self.assertEqual(ExportVerifier(glb=glb, fps=60.0).fps, 60.0)

    def test_fps_falls_back_to_30_without_a_sidecar(self):
        glb = build_glb(self.path("asset.glb"))
        self.assertEqual(ExportVerifier(glb=glb, sidecar=None).fps, 30.0)

    def test_a_versioned_deliverable_finds_the_manifest_its_series_shares(self):
        """The exporters key a versioned export's sidecar to the BASE stem, so a
        series diffs against one baseline. Discovery looked for
        '.asset_v003.scene_data.json' alone, so the gates that catch a dropped
        take SKIPped for every versioned deliverable checked from disk."""
        glb = build_glb(self.path("asset_v003.glb"))
        shared = build_sidecar(self.path(".asset.scene_data.json"), [])
        self.assertEqual(ExportVerifier(glb=glb).sidecar_path, shared)

    def test_a_deliverable_s_own_sidecar_wins_over_its_series(self):
        glb = build_glb(self.path("asset_v003.glb"))
        build_sidecar(self.path(".asset.scene_data.json"), [])
        own = build_sidecar(self.path(".asset_v003.scene_data.json"), [])
        self.assertEqual(ExportVerifier(glb=glb).sidecar_path, own)

    def test_the_series_fallback_strips_only_a_trailing_version(self):
        glb = build_glb(self.path("arch_v2_proxy.glb"))
        build_sidecar(self.path(".arch.scene_data.json"), [])
        self.assertIsNone(ExportVerifier(glb=glb).sidecar_path)

    def test_a_truncated_fbx_fails_its_container_gate_with_the_reason(self):
        """Cut inside a key array, the reader's ``zlib.error`` escaped as
        "check raised"; cut anywhere else, the gate PASSed the remains."""
        for inside in (b"KeyTime", b"Connections"):
            with self.subTest(inside=inside):
                fbx = build_truncated_fbx(self.path("cut.fbx"), inside)
                report = ExportVerifier(fbx=fbx, sidecar=None).run(
                    ["check_fbx_container"]
                )
                self.assertEqual([row.status for row in report.rows], [FAIL])
                self.assertIn("Truncated or corrupt FBX", report.rows[0].detail)

    def test_nan_fails_animation_gate(self):
        glb = build_glb(self.path("asset.glb"), nan_output=True)
        report = ExportVerifier(glb=glb, sidecar=None).run()
        self.assertFalse(report.ok)
        self.assertIn(
            FAIL,
            [r.status for r in report.rows if r.check == "glb_animation"],
        )

    def test_missing_ibm_fails_skins_gate(self):
        glb = build_glb(self.path("asset.glb"), drop_ibm=True)
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_skins"])
        self.assertFalse(report.ok)

    def test_stub_skins_warn_not_fail(self):
        """An IBM-less skin nothing references is converter noise: WARN only.

        Pinned from the tool's first production run — FBX2glTF wrote 93 such
        stubs and the raw-count gate failed a deliverable whose 7 real skins
        were all perfectly bound.
        """
        glb = build_glb(self.path("asset.glb"), stub_skin=True)
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_skins"])
        self.assertTrue(report.ok, report.summary())
        self.assertIn("WARN", [row.status for row in report.rows])

    def test_a_skeleton_that_is_not_its_joints_root_fails_skins_gate(self):
        """glTF requires ``skin.skeleton`` to be a common root of the joints.

        three.js never reads the field, so no viewer shows a bad one: a
        production assembly shipped 7 skins naming a joint their other joints
        do not hang under, caught only by the Khronos validator
        (SKIN_SKELETON_INVALID x7, 2026-09-14).
        """
        glb = build_glb(self.path("asset.glb"), bad_skeleton=True)
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_skins"])
        self.assertFalse(report.ok, report.summary())
        failed = [row.detail for row in report.rows if row.status == FAIL]
        self.assertTrue(any("skeleton" in detail for detail in failed), failed)

    def test_undeclared_basisu_fails_images_gate(self):
        glb = build_glb(self.path("asset.glb"), undeclared_basisu=True)
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_images"])
        self.assertFalse(report.ok)

    def test_image_bytes_are_reported_and_warned_past_a_limit(self):
        """The GLB's own image bytes are what a web deliverable ships.

        A scene exporter's per-map size check failed a production export on a
        57 MB source PNG that the GLB carried as a 3.12 MB KTX2 -- only the
        written file can say what an image costs. The gate reports the bytes
        and never fails: the file already shipped.
        Added: 2026-09-13
        """
        glb = build_glb(self.path("asset.glb"))  # a 16-byte PNG, a 20-byte KTX2
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_image_bytes"])
        self.assertEqual([row.status for row in report.rows], [PASS], report.summary())
        self.assertIn("2 image(s)", report.rows[0].detail)
        self.assertIn("image 1", report.rows[0].detail, "the largest is named")

        report = ExportVerifier(glb=glb, sidecar=None, max_image_bytes=16).run(
            ["check_glb_image_bytes"]
        )
        self.assertTrue(report.ok, report.summary())
        warned = [row for row in report.rows if row.status == WARN]
        self.assertEqual(len(warned), 1, report.summary())
        self.assertIn("image 1", warned[0].detail)
        self.assertNotIn("image 0", warned[0].detail, "16 bytes is not past 16")

    def _drop_png_fallback(self, glb: str, *, require: bool) -> str:
        """Strip the texture's PNG twin, as drop_glb_texture_fallbacks does.

        *require* decides whether the file then DECLARES that a reader without
        the extension cannot open it -- the one fact that tells a deliberate
        delivery mode apart from a broken one.
        """
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        with MeshConvert.open_glb(glb) as edit:
            del edit.gltf["textures"][0]["source"]
            if require:
                edit.gltf["extensionsRequired"] = ["KHR_texture_basisu"]
            edit.dirty = True
        return glb

    def test_a_missing_fallback_warns_while_basisu_is_optional(self):
        """Optional means a stock reader is promised a picture, and there is
        none: that is a real defect, and the gate must keep saying so."""
        glb = self._drop_png_fallback(build_glb(self.path("asset.glb")), require=False)
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_images"])
        self.assertIn(WARN, [row.status for row in report.rows], report.summary())

    def test_a_missing_fallback_passes_once_basisu_is_REQUIRED(self):
        """The shape ``drop_glb_texture_fallbacks`` produces on purpose.

        Shipping one encoding instead of two is the whole saving; once the
        file declares the extension REQUIRED it has stopped promising anything
        it cannot deliver. Warning on it every run is how a reader learns to
        scroll past the gate that would name a real one.
        """
        glb = self._drop_png_fallback(build_glb(self.path("asset.glb")), require=True)
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_images"])
        self.assertTrue(report.ok, report.summary())
        self.assertNotIn(WARN, [row.status for row in report.rows], report.summary())
        self.assertIn(PASS, [row.status for row in report.rows])

    def test_a_declared_requirement_is_stated_not_warned(self):
        """The handoff gate restated ``verify_glb``'s extension prerequisite
        as a WARN -- on every WebP deliverable, and on every KTX2 one once the
        web policy stopped writing fallback twins -- while ``glb_images``
        PASSes the same fact as the declared contract. The prerequisite is the
        extension gates' to state; the reader's own notes still warn.
        """
        from unittest.mock import patch

        from pythontk.core_utils.engines.scene_export.handoff_record import (
            HandoffRecord,
        )
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        glb = self._drop_png_fallback(build_glb(self.path("asset.glb")), require=True)
        verified = MeshConvert.verify_glb(glb)
        self.assertTrue(
            any("KHR_texture_basisu" in note for note in verified["notes"]),
            f"precondition: verify_glb states the prerequisite: {verified['notes']}",
        )
        verified["notes"].append("a note the reader owns")
        with MeshConvert.open_glb(glb) as edit:  # the gate skips a GLB with none
            extras = edit.gltf.setdefault("extras", {})
            extras[HandoffRecord.KEY] = HandoffRecord.block("glb", [])
            edit.dirty = True

        with patch.object(MeshConvert, "verify_glb", return_value=verified):
            report = ExportVerifier(glb=glb, sidecar=None).run(
                ["check_glb_handoff", "check_glb_extensions"]
            )

        warned = [row.detail for row in report.rows if row.status == WARN]
        self.assertIn("a note the reader owns", warned)
        self.assertFalse(
            any("KHR_texture_basisu" in detail for detail in warned), warned
        )
        extensions = [row for row in report.rows if row.check == "glb_extensions"]
        self.assertEqual([row.status for row in extensions], [PASS])
        self.assertIn("required=['KHR_texture_basisu']", extensions[0].detail)

    def test_the_handoff_gate_runs_the_recipients_reader(self):
        """``check_glb_handoff`` hands a GLB that says what it is -- its
        note, ``asset.extras.handoff`` -- to ``verify_glb``: a problem FAILs,
        a clean report PASSes, and a GLB that carries no note is skipped.
        Added: 2026-10-20"""
        from unittest.mock import patch

        from pythontk.core_utils.engines.scene_export.handoff_record import (
            HandoffRecord,
        )
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        def rows(glb):
            report = ExportVerifier(glb=glb, sidecar=None).run(["check_glb_handoff"])
            return [(row.status, row.check, row.detail) for row in report.rows]

        glb = build_glb(self.path("asset.glb"))
        self.assertEqual(rows(glb), [(SKIP, "glb_handoff", HandoffRecord.PLAIN)])
        # Records and no note WARN, as the FBX's gate does (2026-12-06, review).
        unnoted = build_glb(self.path("unnoted.glb"))
        with MeshConvert.open_glb(unnoted) as edit:
            SceneRecords.put_glb_block(
                edit.gltf,
                SceneRecords.SHADOWS,
                {"version": SceneRecords.SHADOWS.version, "planes": []},
            )
            edit.dirty = True
        self.assertEqual(rows(unnoted), [(WARN, "glb_handoff", HandoffRecord.UNNOTED)])
        with MeshConvert.open_glb(glb) as edit:
            MeshConvert.embed_glb_handoff(edit, HandoffRecord.block("glb", []))
        problem = "the note states no 'left_out'"
        for verified, expected in (
            ({"problems": [], "notes": []}, (PASS, "note verified")),
            ({"problems": [problem], "notes": []}, (FAIL, problem)),
        ):
            with (
                self.subTest(expected=expected[0]),
                patch.object(MeshConvert, "verify_glb", return_value=verified),
            ):
                self.assertEqual(rows(glb), [(expected[0], "glb_handoff", expected[1])])

    def test_take_length_mismatch_fails(self):
        """Each clip is as long as its take: a 1 s clip of a 15-frame take."""
        glb = build_glb(self.path("asset.glb"), clip_end=1.0)  # 30 frames
        fbx = build_fbx(self.path("asset.fbx"), ("Shot_1",), windows={"Shot_1": (0, 15)})
        build_sidecar(self.path(".asset.scene_data.json"), ["Shot_1"])
        report = ExportVerifier(glb=glb, fbx=fbx).run(["check_clips_vs_takes"])
        self.assertFalse(report.ok)
        self.assertIn("Shot_1: 30f vs its take's 15f", report.rows[0].detail)

    def test_a_clip_as_long_as_its_take_passes(self):
        glb = build_glb(self.path("asset.glb"), clip_end=0.5)  # 15 frames
        fbx = build_fbx(self.path("asset.fbx"), ("Shot_1",), windows={"Shot_1": (10, 25)})
        build_sidecar(self.path(".asset.scene_data.json"), ["Shot_1"])
        report = ExportVerifier(glb=glb, fbx=fbx).run(["check_clips_vs_takes"])
        self.assertEqual([r.status for r in report.rows], [PASS], report.summary())

    def test_a_declared_shot_with_no_clip_fails(self):
        glb = build_glb(self.path("asset.glb"), clip_name="Shot_1")
        build_sidecar(self.path(".asset.scene_data.json"), ["Shot_1", "Shot_2"])
        report = ExportVerifier(glb=glb).run(["check_clips_vs_takes"])
        self.assertEqual([r.status for r in report.rows], [FAIL], report.summary())
        self.assertIn("declared but absent: ['Shot_2']", report.rows[0].detail)

    def test_corrupt_sidecar_degrades_to_skip(self):
        """A broken sidecar must never crash the run — its gates SKIP with
        the reason instead."""
        glb = build_glb(self.path("asset.glb"))
        bad = self.path(".asset.scene_data.json")
        with open(bad, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        report = ExportVerifier(glb=glb).run(["check_clips_vs_takes"])
        self.assertTrue(report.ok, report.summary())
        self.assertEqual(report.rows[0].status, SKIP)
        self.assertIn("unreadable", report.rows[0].detail)

    def test_no_sidecar_skips_not_fails(self):
        glb = build_glb(self.path("asset.glb"))
        report = ExportVerifier(glb=glb, sidecar=None).run(["check_clips_vs_takes"])
        self.assertTrue(report.ok)
        self.assertEqual(report.rows[0].status, SKIP)

    def test_baseline_clip_rename_fails(self):
        old = build_glb(self.path("old.glb"))
        new = build_glb(self.path("new.glb"), clip_name="Renamed")
        report = ExportVerifier(glb=new, sidecar=None, baseline_glb=old).run(
            ["check_baseline_diff"]
        )
        self.assertFalse(report.ok)

    def test_declared_take_missing_from_fbx_fails(self):
        glb, _ = self._good_pair()
        fbx = build_fbx(self.path("other.fbx"), ("Different",))
        report = ExportVerifier(glb=glb, fbx=fbx).run(["check_fbx_takes"])
        self.assertFalse(report.ok)

    def test_cli_exit_codes_and_json(self):
        glb, fbx = self._good_pair()
        self.assertEqual(_main([glb, fbx]), 0)
        bad = build_glb(self.path("bad.glb"), nan_output=True)
        self.assertEqual(_main([bad, "--sidecar", "none"]), 1)

    def test_cli_list_checks(self):
        glb, _ = self._good_pair()
        self.assertEqual(_main([glb, "--list-checks"]), 0)


class TestSidecarInTheStore(_FixtureCase):
    """The exporters keep a deliverable's record in the per-user store of its
    folder, nothing beside it (``SceneDataSidecarBase.store_dir``); one an
    earlier version left beside the deliverable still serves."""

    def setUp(self):
        super().setUp()
        from pythontk.core_utils.test_sandbox import TestSandbox

        sandbox = TestSandbox.user_config()
        sandbox.__enter__()
        self.addCleanup(sandbox.__exit__, None, None, None)

    def _stored(self, deliverable: str, name: str) -> str:
        from pythontk.core_utils.engines.scene_export.scene_data_sidecar import (
            SceneDataSidecarBase,
        )

        store = SceneDataSidecarBase.store_dir(deliverable)
        os.makedirs(store, exist_ok=True)
        return build_sidecar(os.path.join(store, name), [])

    def test_the_store_s_record_is_found(self):
        glb = build_glb(self.path("asset.glb"))
        stored = self._stored(glb, ".asset.scene_data.json")
        self.assertEqual(ExportVerifier(glb=glb).sidecar_path, stored)

    def test_the_store_wins_over_a_record_left_beside(self):
        glb = build_glb(self.path("asset_v003.glb"))
        build_sidecar(self.path(".asset_v003.scene_data.json"), [])
        stored = self._stored(glb, ".asset.scene_data.json")
        self.assertEqual(ExportVerifier(glb=glb).sidecar_path, stored)


class TestFbxDependenciesGate(_FixtureCase):
    """``fbx_dependencies``: every file an FBX's records name is inside it.

    The deliverable ships nothing beside it (the user's rule of 2026-10-05:
    every dependency embedded, zero sidecar files), so a map the records name
    and the file lacks is an engine import with no lightmap and a GLB built from
    the file with no lighting -- and nothing else says so.
    """

    RECORDS = {
        SceneRecords.LIGHTMAPS.key: {
            "version": SceneRecords.LIGHTMAPS.version,
            "objects": [{"name": "Crate", "map": "Crate_Lightmap.exr", "scaleOffset": [1.0, 1.0, 0.0, 0.0], "hierarchy": ["Crate"]}],
            "probe": {"map": "Room_Probe.exr", "position": [0, 0, 0]},
        },
        SceneRecords.SHADOWS.key: {
            "version": SceneRecords.SHADOWS.version,
            "planes": [{"name": "P", "silhouette": {"texture": "P_shadow.png"}}],
        },
    }

    def _fbx(self, embed=()):
        from test_fbx_media import build_carrier_fbx

        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        path = build_carrier_fbx(self.path("asset.fbx"), self.RECORDS)
        files = []
        for name in embed:
            files.append(self.path(name))
            with open(files[-1], "wb") as fh:
                fh.write(name.encode() * 4)
        if files:
            FbxMedia.embed(path, files=files)
        return path

    def _gate(self, fbx):
        rows = ExportVerifier(fbx=fbx, sidecar=None).run(["check_fbx_dependencies"])
        self.assertEqual(len(rows.rows), 1)
        return rows.rows[0]

    def test_every_named_file_inside_passes(self):
        row = self._gate(
            self._fbx(embed=("Crate_Lightmap.exr", "Room_Probe.exr", "P_shadow.png"))
        )
        self.assertEqual(row.status, PASS, row.detail)
        self.assertIn("3", row.detail)

    def test_a_named_file_the_fbx_lacks_fails_naming_it(self):
        row = self._gate(self._fbx(embed=("Crate_Lightmap.exr",)))
        self.assertEqual(row.status, FAIL)
        self.assertIn("Room_Probe.exr", row.detail)
        self.assertIn("P_shadow.png", row.detail)
        self.assertNotIn("Crate_Lightmap.exr", row.detail)

    def test_an_embedded_file_is_named_by_the_one_field_the_guide_names(self):
        """The format guide: a Video's file is the last segment of its
        ``RelativeFilename``, an Audio's of its ``RelPath``; a differing
        ``Filename`` or ``Path`` names nothing a reader binds. (The gate read
        ``Filename`` and ``Path`` first.)"""
        from test_fbx_media import Raw, _write_fbx

        def p(key, value):
            return ("P", [key, b"KString", b"XRefUrl", b"", value], [])

        objects = [
            (
                "Video",
                [9001, b"clip\x00\x01Video", b"Clip"],
                [
                    ("Filename", [b"C:/src/a.png"], []),
                    ("RelativeFilename", [b"maps\\b.png"], []),
                    ("Content", [Raw(b"bee")], []),
                ],
            ),
            (
                "Audio",
                [9002, b"clip\x00\x01Audio", b"Clip"],
                [
                    ("Properties70", [], [p(b"Path", b"C:/src/d.wav"), p(b"RelPath", b"e.wav")]),
                    ("Content", [Raw(b"RIFF e")], []),
                ],
            ),
        ]
        path = _write_fbx(self.path("fields.fbx"), [("Objects", [], objects)])
        names = ExportVerifier._embedded_names(FbxFile.load(path))
        self.assertEqual(names, ["b.png", "e.wav"])

    def test_a_modules_files_count_only_where_a_reader_binds_them(self):
        """The gate reads the records a reader reads (``FbxMedia.
        reader_records``): an assembly export that left a referenced module's
        objects out still carries the module's ``NS:data_export``, and the
        gate failed on maps no reader binds -- beside the scene's own record,
        or for nodes the file does not carry (BACKLOG 2026-10-09).
        Added: 2026-10-17"""
        from test_fbx_media import build_carrier_fbx

        module = {
            "version": SceneRecords.LIGHTMAPS.version,
            "objects": [{"name": "Gone", "map": "Gone_Lightmap.exr"}],
            "probe": {"map": "Module_Probe.exr", "position": [0, 0, 0]},
        }
        left_out = build_carrier_fbx(
            self.path("left_out.fbx"),
            {},
            others={"MOD:data_export": {SceneRecords.LIGHTMAPS.key: module}},
        )
        self.assertEqual(self._gate(left_out).status, SKIP)

        shadowed = build_carrier_fbx(
            self.path("shadowed.fbx"),
            self.RECORDS,
            others={"MOD:data_export": {SceneRecords.LIGHTMAPS.key: module}},
        )
        files = []
        for name in ("Crate_Lightmap.exr", "Room_Probe.exr", "P_shadow.png"):
            files.append(self.path(name))
            with open(files[-1], "wb") as fh:
                fh.write(name.encode() * 4)
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        FbxMedia.embed(shadowed, files=files)
        row = self._gate(shadowed)
        self.assertEqual(row.status, PASS, row.detail)

    def test_a_grouped_modules_carrier_is_never_the_scenes(self):
        """A grouped module's own ``data_export`` under a group -- ahead of
        the scene's in the file -- is a module's: the gate reads the scene's
        own record, so the module's map is no dependency (under the old
        first-in-file-order rule the gate failed on it). Added: 2026-11-08"""
        from test_fbx_media import build_carrier_fbx

        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        module = {
            "version": SceneRecords.LIGHTMAPS.version,
            "objects": [{"name": "Crate", "map": "Module_Lightmap.exr", "scaleOffset": [1.0, 1.0, 0.0, 0.0], "hierarchy": ["Crate"]}],
        }
        path = build_carrier_fbx(
            self.path("grouped.fbx"),
            self.RECORDS,
            others={"data_export": {SceneRecords.LIGHTMAPS.key: module}},
            parents={"data_export": "Module"},
        )
        files = []
        for name in ("Crate_Lightmap.exr", "Room_Probe.exr", "P_shadow.png"):
            files.append(self.path(name))
            with open(files[-1], "wb") as fh:
                fh.write(name.encode() * 4)
        FbxMedia.embed(path, files=files)
        row = self._gate(path)
        self.assertEqual(row.status, PASS, row.detail)

    def test_a_property_of_a_records_name_on_another_node_is_no_record(self):
        """An artist's attribute named like a record (``lightmaps`` on a mesh)
        is no record: every reader takes carriers alone, and the gate failed
        on the files it named. Added: 2026-11-08"""
        from test_fbx_media import build_carrier_fbx

        stray = {
            "version": SceneRecords.LIGHTMAPS.version,
            "objects": [{"name": "Lamp_geo", "map": "Stray_Lightmap.exr"}],
        }
        path = build_carrier_fbx(
            self.path("stray.fbx"), {}, others={"Lamp_geo": {SceneRecords.LIGHTMAPS.key: stray}}
        )
        self.assertEqual(self._gate(path).status, SKIP)

    def test_a_cues_sound_is_held_to_the_file_as_a_map_is(self):
        """The ``audio`` record's cues name their sounds by file name, and an
        FBX carries a sound in an ``Audio`` object, not a ``Video``: the gate
        reads both, so a cue with no sound in the file fails like a map's
        absence. Added: 2026-12-06"""
        from test_fbx_media import build_carrier_fbx

        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        cue = {"clip": "Open", "sound": "click.wav", "time": 0.0, "offset": 0.0, "stop": 0.5}
        record = {"version": SceneRecords.AUDIO.version, "cues": [cue]}
        path = build_carrier_fbx(
            self.path("sounds.fbx"), {SceneRecords.AUDIO.key: record}, takes=["Open"]
        )
        row = self._gate(path)
        self.assertEqual(row.status, FAIL, row.detail)
        self.assertIn("click.wav", row.detail)
        with open(self.path("click.wav"), "wb") as fh:
            fh.write(b"RIFF....WAVE")
        FbxMedia.embed(path, files=[self.path("click.wav")])
        row = self._gate(path)
        self.assertEqual(row.status, PASS, row.detail)

    def test_records_naming_nothing_and_no_fbx_skip(self):
        from test_fbx_media import build_carrier_fbx

        bare = build_carrier_fbx(self.path("bare.fbx"), {})
        self.assertEqual(self._gate(bare).status, SKIP)
        glb_only = ExportVerifier(glb=build_glb(self.path("only.glb")), sidecar=None)
        row = glb_only.run(["check_fbx_dependencies"]).rows[0]
        self.assertEqual(row.status, SKIP)


class TestFbxRenderEffectsGate(_FixtureCase):
    """``fbx_render_effects``: every curve the ``render_effects`` record
    states plays in the FBX -- its take one the file carries, its target a
    node (by the id it carries) or a material of the file (by its name).
    Added: 2026-11-05; the record's own curves since version 3 (2026-12-06)."""

    def _rows(self, record, nodes=(), materials=(), takes=()):
        from test_fbx_media import build_carrier_fbx

        channels = {SceneRecords.VISIBILITY.key: record} if record else {}
        fbx = build_carrier_fbx(
            self.path("effects.fbx"),
            channels,
            others={name: {} for name in nodes},
            materials=materials,
            takes=takes,
        )
        if record and record.get("curves"):
            FbxMedia.state_records(fbx, {key: json.dumps(held) for key, held in placed(channels).items()})
        report = ExportVerifier(fbx=fbx, sidecar=None).run(["check_fbx_render_effects"])
        return [(row.status, row.detail) for row in report.rows]

    @staticmethod
    def _record(*curves, materials=()):
        record = {
            "version": SceneRecords.VISIBILITY.version,
            "tracks": [],
            "curves": [
                {"clip": clip, "target": target, "channel": channel, "keys": [[0.0, 1.0, "linear"], [1.0, 0.0, "linear"]]}
                for clip, target, channel in curves
            ],
        }
        if materials:
            record["materials"] = [{"material": m} for m in materials]
        return record

    def test_the_record_is_the_scenes_own_never_a_grouped_modules(self):
        """The record the gate holds to the file is the one a reader applies:
        the root-level carrier's, never a grouped module's own
        ``data_export`` under a group, though it comes first in the file.
        Added: 2026-11-08"""
        from test_fbx_media import build_carrier_fbx

        key = SceneRecords.VISIBILITY.key
        own = self._record(("", "screen", "emission"))
        module = self._record(("", "Gone", "visibility"))
        fbx = build_carrier_fbx(
            self.path("grouped_effects.fbx"),
            {key: own},
            others={"data_export": {key: module}},
            parents={"data_export": "Module"},
            materials=["screen"],
        )
        report = ExportVerifier(fbx=fbx, sidecar=None).run(["check_fbx_render_effects"])
        rows = [(row.status, row.detail) for row in report.rows]
        self.assertEqual(rows, [(PASS, "1 curve(s), each on its node or material and take")])

    def test_every_curve_on_its_node_material_and_take_passes(self):
        record = self._record(("A01", "Crate", "visibility"), ("a01", "screen", "emission"))
        rows = self._rows(record, materials=["screen"], takes=["A01"])  # a take matched ignoring case
        self.assertEqual(rows, [(PASS, "2 curve(s), each on its node or material and take")])

    def test_a_namespaced_material_joins_by_its_leaf(self):
        """The record names a material as the delivery does, namespace
        included (``ns:screen``): it joins the file's by its leaf
        (``NodeNames.resolve``)."""
        self.assertEqual(
            self._rows(self._record(("", "ns:screen", "emission")), materials=["screen"]),
            [(PASS, "1 curve(s), each on its node or material and take")],
        )
        self.assertEqual(
            self._rows(self._record(("", "ns:screen", "emission"))),
            [(FAIL, "ns:screen's emission names no material of the file: it plays nowhere")],
        )

    def test_a_curve_in_a_take_the_file_lacks_fails(self):
        record = self._record(("A02", "Crate", "opacity"))
        self.assertEqual(
            self._rows(record, takes=["A01"]),
            [(FAIL, "Crate's opacity plays in 'A02', a take the file does not carry")],
        )
        self.assertEqual(
            self._rows(self._record(("", "Crate", "opacity")), takes=["A01", "A02"]),
            [(FAIL, "Crate's opacity plays in the file's one take, and the file carries 2")],
        )

    def test_a_node_no_id_points_at_fails(self):
        """A curve plays on the node that carries its id, whatever the others are
        called; a target the file lacks plays nowhere, and the cure is said."""
        nodes = ["a:box", "b:box"]
        self.assertEqual(
            self._rows(self._record(("", "a:box", "opacity")), nodes=nodes),
            [(PASS, "1 curve(s), each on its node or material and take")],
        )
        for name in ("Gone", "box"):
            with self.subTest(name=name):
                self.assertEqual(
                    self._rows(self._record(("", name, "visibility")), nodes=nodes),
                    [(FAIL, f"the delivery's render_effects record names {name}, which no object of the "
                      "delivery carries the id of: export it again with the Scene Exporter; its "
                      "visibility plays nowhere")],
                )

    def test_a_record_of_no_curve_passes(self):
        self.assertEqual(
            self._rows({"version": SceneRecords.VISIBILITY.version, "tracks": []}),
            [(PASS, "the record states no curve")],
        )

    def test_a_version_1_record_fails_naming_its_fix(self):
        rows = self._rows({"version": 1, "fps": 30.0, "tracks": []})
        self.assertEqual(
            rows,
            [
                (
                    FAIL,
                    f"the delivery's {SceneRecords.VISIBILITY.key} record is version 1 and "
                    f"this reads version {SceneRecords.VISIBILITY.version} only: nothing of "
                    f"it is read; export the delivery again with {SceneRecords.VISIBILITY.since} or later",
                )
            ],
        )

    def test_a_file_with_no_effect_skips(self):
        self.assertEqual(self._rows(None), [(SKIP, "the FBX carries no render effect")])


class TestFbxRecordsGate(_FixtureCase):
    """``fbx_records``: every record an FBX's carriers hold -- the scene's and
    every referenced module's -- is one the standard declares, in the version
    a reader reads and its declared shape (``SceneRecords.problems``), each
    problem said where the record rides. Added: 2026-10-20"""

    EFFECTS = {
        "version": SceneRecords.VISIBILITY.version,
        "tracks": [{"node": "Crate"}],
    }

    def _rows(self, channels, others=None):
        from test_fbx_media import build_carrier_fbx

        fbx = build_carrier_fbx(self.path("records.fbx"), channels, others=others)
        report = ExportVerifier(fbx=fbx, sidecar=None).run(["check_fbx_records"])
        return [(row.status, row.detail) for row in report.rows]

    def test_records_in_their_version_and_shape_pass(self):
        from pythontk.core_utils.engines.scene_export.handoff_record import (
            HandoffRecord,
        )

        effects = SceneRecords.VISIBILITY.key
        handoff = HandoffRecord.block("fbx", [effects], {"application": "maya"})
        rows = self._rows({effects: self.EFFECTS, HandoffRecord.KEY: handoff})
        self.assertEqual(
            rows, [(PASS, "2 record(s) in their declared version and shape")]
        )

    def test_a_retired_record_fails_naming_its_fix(self):
        """An FBX the old Emissive Groups wrote carries ``emissive_groups``:
        retired, its reader is told how to convert (2026-11-07)."""
        old = {"version": 2, "encoding": "vertex-color", "groups": [{"name": "a", "slot": 0}]}
        rows = self._rows({"emissive_groups": old})
        self.assertEqual(len(rows), 1, rows)
        self.assertEqual(rows[0][0], FAIL)
        self.assertIn("retired", rows[0][1])
        self.assertIn("convert_legacy", rows[0][1])

    def test_each_problem_is_said_where_the_record_rides(self):
        spec = SceneRecords.VISIBILITY
        stale = dict(self.EFFECTS, version=spec.version + 1)
        nameless = dict(self.EFFECTS, tracks=[{"visibility": [[0, 1]]}])
        rows = self._rows(
            {spec.key: stale}, others={"MOD:data_export": {spec.key: nameless}}
        )
        module = SceneRecords.problems(spec, nameless)
        scene = SceneRecords.problems(spec, stale)
        self.assertTrue(module and scene)
        self.assertEqual(
            rows,
            [(FAIL, f"MOD:data_export: {problem}") for problem in module]
            + [(FAIL, f"data_export: {problem}") for problem in scene],
        )

    def test_a_record_under_a_key_no_record_declares_fails(self):
        """A record by its shape -- an object stating a version -- under a key
        the standard does not declare is one no reader reads: an older file's
        (``lightmap_metadata``), which is re-exported. A carrier's other
        properties are no records."""
        rows = self._rows(
            {
                "lightmap_metadata": {"version": 1, "objects": []},
                "glow_weight": 0.5,
                "notes": {"text": "no version, no record"},
            }
        )
        self.assertEqual(
            rows, [(FAIL, "data_export: 'lightmap_metadata' is no declared record")]
        )

    def test_a_numeric_property_is_no_record_and_allocates_nothing(self):
        """REGRESSION (2026-10-24): both carrier gates read a property's value
        through ``bytes(value)``, which for an int is that many zero bytes --
        an int64 property raised OverflowError ("check raised"), and a large
        one allocated its count. A number is no record's text: passed over."""
        from types import SimpleNamespace

        held = [("data_export", "frame_count", 2**63 - 1), ("data_export", "slot", 3)]
        stand_in = SimpleNamespace(
            user_property_items=lambda: list(held),
            user_properties=lambda key, named=True, paths=False: [
                (owner, value) for owner, name, value in held
            ],
            object_names=lambda kind: [],
            iter_objects=lambda: iter(()),
        )
        verifier = ExportVerifier(fbx=self.path("held.fbx"), sidecar=None)
        verifier._fbx = stand_in  # parsed already: the path is never read
        rows = verifier.run(["check_fbx_records", "check_fbx_dependencies"]).rows
        self.assertEqual(
            [(row.check, row.status) for row in rows],
            [("fbx_records", SKIP), ("fbx_dependencies", SKIP)],
            [row.detail for row in rows],
        )

    def test_an_fbx_carrying_no_record_skips(self):
        self.assertEqual(self._rows({}), [(SKIP, "the FBX carries no record")])
        glb_only = ExportVerifier(glb=build_glb(self.path("only.glb")), sidecar=None)
        row = glb_only.run(["check_fbx_records"]).rows[0]
        self.assertEqual((row.status, row.detail), (SKIP, "no readable FBX"))


class TestFbxNoteGate(_FixtureCase):
    """``fbx_note``: the FBX's note against the records it holds -- the
    reader's four reports (``HandoffRecord.report``). Added: 2026-12-06"""

    EFFECTS = TestFbxRecordsGate.EFFECTS

    def _rows(self, channels, note=None):
        from test_fbx_media import build_carrier_fbx

        fbx = build_carrier_fbx(
            self.path("note.fbx"), channels, scene_info={"Original|ApplicationName": "Maya"}
        )
        if note is not None:
            FbxMedia.set_note(fbx, note)
        report = ExportVerifier(fbx=fbx, sidecar=None).run(["check_fbx_note"])
        return [(row.status, row.detail) for row in report.rows]

    def test_a_note_naming_what_the_file_holds_passes(self):
        effects = SceneRecords.VISIBILITY.key
        note = HandoffRecord.block("fbx", {effects: self.EFFECTS})
        self.assertEqual(
            self._rows({effects: self.EFFECTS}, note),
            [(PASS, "every record the note names is held")],
        )

    def test_a_record_the_note_names_and_the_file_lacks_fails(self):
        """The second report: a tool that strips the carrier and keeps the
        head (an optimizer, a re-save) leaves the note naming what is gone."""
        effects = SceneRecords.VISIBILITY.key
        note = HandoffRecord.block("fbx", {effects: self.EFFECTS, "audio": {"version": 1}})
        self.assertEqual(
            self._rows({effects: self.EFFECTS}, note),
            [(FAIL, f"audio: {HandoffRecord.MISSING}")],
        )

    def test_a_record_this_reader_does_not_declare_is_held_by_name(self):
        """A record a newer writer declared, which the note names and the
        carrier holds, is held (``HandoffRecord.sought``)."""
        channels = {SceneRecords.VISIBILITY.key: self.EFFECTS, "newer": {"version": 1}}
        self.assertEqual(
            self._rows(channels, HandoffRecord.block("fbx", channels)),
            [(PASS, "every record the note names is held")],
        )

    def test_records_with_no_note_warn_and_a_plain_file_skips(self):
        effects = SceneRecords.VISIBILITY.key
        self.assertEqual(
            self._rows({effects: self.EFFECTS}), [(WARN, HandoffRecord.UNNOTED)]
        )
        self.assertEqual(self._rows({}), [(SKIP, HandoffRecord.PLAIN)])

    def test_a_note_of_another_version_fails(self):
        note = dict(HandoffRecord.block("fbx", {}), version=HandoffRecord.VERSION + 1)
        rows = self._rows({}, note)
        self.assertEqual([status for status, _ in rows], [FAIL])
        self.assertIn(f"version {HandoffRecord.VERSION + 1}", rows[0][1])
        self.assertIn("update pythontk to read it", rows[0][1])


class TestExportFingerprint(_FixtureCase):
    """A fingerprint pins what an export wrote, so the same scene exported
    again after a code move diffs empty, and any change is named by path."""

    def test_a_glb_fingerprint_names_its_structure(self):
        found = ExportFingerprint.of(build_glb(self.path("a.glb")))
        self.assertEqual(sorted(found["nodes"]), ["root", "root/arm"])
        self.assertEqual(found["nodes"]["root"], {"translation": [0.0, 1.0, 0.0]})
        self.assertEqual(found["nodes"]["root/arm"], {"mesh": "mesh#0", "skin": "skin#0"})
        self.assertEqual(found["meshes"]["mesh#0"][0]["attributes"], {"POSITION": 3})
        self.assertEqual(
            found["skins"]["skin#0"],
            {"inverse_bind_matrices": True, "joints": ["root/arm"]},
        )
        clip = found["animations"]["Shot_1"]
        self.assertEqual(clip["span"], [0.0, 0.5])
        self.assertEqual(
            clip["channels"],
            {
                "root/arm|scale": {"interpolation": "STEP", "keys": 2},
                "root/arm|translation": {"interpolation": "LINEAR", "keys": 2},
            },
        )
        self.assertEqual(found["images"], ["image/ktx2", "image/png"])

    def test_the_same_export_diffs_empty_and_a_change_is_named(self):
        before = ExportFingerprint.of(build_glb(self.path("a.glb")))
        again = ExportFingerprint.of(build_glb(self.path("b.glb")))
        self.assertEqual(ExportFingerprint.diff(before, again), [])
        longer = ExportFingerprint.of(build_glb(self.path("c.glb"), clip_end=1.0))
        self.assertEqual(
            ExportFingerprint.diff(before, longer),
            ["animations/Shot_1/span[1]: 0.5 -> 1.0"],
        )
        renamed = ExportFingerprint.of(build_glb(self.path("d.glb"), clip_name="Shot_2"))
        self.assertEqual(
            ExportFingerprint.diff(before, renamed),
            ["animations/Shot_1: removed", "animations/Shot_2: added"],
        )

    def test_a_records_fields_are_pinned_not_just_its_name(self):
        """A record written with the right key but a wrong value -- the
        scene's frame rate -- is a difference; its text fields read as
        "text"."""
        at30 = ExportFingerprint.of(build_glb(self.path("a.glb"), record_fps=30.0))
        at24 = ExportFingerprint.of(build_glb(self.path("b.glb"), record_fps=24.0))
        shot = at30["extras"][SceneRecords.SHOTS.key]["shots"][0]
        self.assertEqual(shot, {"clip": "text"})
        self.assertEqual(
            ExportFingerprint.diff(at30, at24),
            [f"extras/{SceneRecords.SHOTS.key}/fps: 30.0 -> 24.0"],
        )

    def test_the_note_at_the_head_is_pinned_each_record_by_key(self):
        """The note rides at the head of the file, on no node
        (``HandoffRecord``): a fingerprint holds it, each record it names by
        key and a size by kind alone, as a size moves with a record's text; a
        file holding none says ``None``. Added: 2026-12-06"""
        from test_fbx_media import build_carrier_fbx

        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        audio = {"audio": {"version": 1, "cues": []}}
        info = {"Original|ApplicationName": "Modeler"}
        plain = build_carrier_fbx(self.path("p.fbx"), {}, scene_info=info)
        self.assertIsNone(ExportFingerprint.of(plain)["note"])
        fbx = build_carrier_fbx(self.path("n.fbx"), audio, scene_info=info)
        self.assertEqual(FbxMedia.set_note(fbx, HandoffRecord.block("fbx", audio)), "header")
        glb = build_glb(self.path("a.glb"))
        self.assertIsNone(ExportFingerprint.of(glb)["note"])
        with MeshConvert.open_glb(glb) as edit:
            HandoffRecord.put_glb_note(edit.gltf, HandoffRecord.block("glb", audio))
            edit.dirty = True
        for path in (fbx, glb):
            with self.subTest(path=os.path.basename(path)):
                note = ExportFingerprint.of(path)["note"]
                self.assertEqual(note["records"], {"audio": "size"})
                self.assertEqual(note["version"], SceneRecords.HANDOFF.version)

    def test_numbers_within_the_tolerance_are_equal(self):
        self.assertEqual(ExportFingerprint.diff({"a": [1.0]}, {"a": [1.0004]}), [])
        self.assertEqual(
            ExportFingerprint.diff({"a": [1.0]}, {"a": [1.01, 2.0]}),
            ["a: 1 item(s) -> 2", "a[0]: 1.0 -> 1.01"],
        )

    def test_an_fbx_fingerprint_reads_models_geometry_and_takes(self):
        path = build_take_fbx(self.path("t.fbx"), {"Shot_1": {("cube", "d|X"): (1, 10)}})
        found = ExportFingerprint.of(path)
        self.assertEqual(found["models"], {"cube": {"type": "Mesh"}})
        self.assertEqual(found["census"]["Model"], 1)
        self.assertEqual(
            found["takes"]["Shot_1"], {"cube|Lcl Translation|d|X": [0.0333, 0.3333, 10]}
        )

    def test_an_fbx_models_local_transform_is_pinned(self):
        """A Model's ``Lcl`` properties, each read off its own record, so two
        models of one name never trade transforms."""
        moved = [b"Lcl Translation", b"Lcl Translation", b"", b"A", 1.0, 2.0, 3.0]
        model = lambda uid, props: (  # noqa: E731
            "Model",
            [uid, b"cube\x00\x01Model", b"Mesh"],
            [("Properties70", [], [("P", props, [])])] if props else [],
        )
        roots = [("Objects", [], [model(1001, moved), model(1002, None)])]
        payload, offset = b"", len(b"Kaydara FBX Binary  \x00\x1a\x00") + 4
        for name, props, children in roots:
            chunk = _fbx_record(name, props, children, offset)
            payload += chunk
            offset += len(chunk)
        path = self.path("m.fbx")
        with open(path, "wb") as handle:
            handle.write(b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", 7700))
            handle.write(payload + b"\x00" * 25)
        self.assertEqual(
            ExportFingerprint.of(path)["models"],
            {
                "cube": {"Lcl Translation": [1.0, 2.0, 3.0], "type": "Mesh"},
                "cube#2": {"type": "Mesh"},
            },
        )

    def test_against_needs_a_baseline_and_update_writes_one(self):
        glb = build_glb(self.path("a.glb"))
        baseline = self.path(os.path.join("baselines", "a.json"))
        self.assertEqual(
            ExportFingerprint.against(glb, baseline),
            [f"no baseline at {baseline}: write one with update=True"],
        )
        self.assertEqual(ExportFingerprint.against(glb, baseline, update=True), [])
        self.assertEqual(ExportFingerprint.against(glb, baseline), [])
        with open(baseline, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["format"], "glb")

    def test_another_format_is_refused(self):
        with self.assertRaises(ValueError):
            ExportFingerprint.of(self.path("scene.obj"))


if __name__ == "__main__":
    unittest.main()

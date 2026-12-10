# !/usr/bin/python
# coding=utf-8
"""glTF -> FBX with no DCC in the loop: :meth:`MeshConvert.gltf_to_fbx`.

A host with no glTF importer of its own (Maya) brings a ``.glb`` in through an
FBX, and the preferred converter for that is a headless Blender. This is the
route for when there is no Blender, or when the Blender at hand refuses the file
(Blender 5.1 refuses any glTF that *requires* ``KHR_texture_basisu`` -- every
KTX2 deliverable this ecosystem ships). It writes the same payload the Blender
pull writes, so one consumer serves both producers: the FBX, its images on disk
named for the map type they feed (``<material>_ORM.png`` -- the consumer
classifies by filename), and a :class:`~pythontk.HandoffManifest` with
what FBX cannot hold: the PBR maps a game shader is rebuilt from, what each
Empty was, which nodes shared a mesh, and an animated file's clock.

With ``records``, the FBX is the delivery the glTF is, as a Scene Exporter's
own: each record the glTF holds on a root ``data_export`` carrier, its materials
stated as the ``materials`` record beside them, every file a record names
embedded, its note at the head, and finished by the passes every FBX deliverable
takes (:meth:`MeshConvert.finish_fbx_deliverable`). Objects and takes keep the
glTF's own names, which its records name them by.

Carried: triangle / strip / fan primitives, welded back into shared control
points (glTF splits a vertex wherever an attribute differs; the source mesh did
not); the node hierarchy and mesh instancing; normals, two UV sets and vertex
color; core metallic-roughness materials and their textures (PNG / JPEG copied,
KTX2 decoded through KTX-Software's ``ktx``); skins (Skin / Cluster deformers and
a bind pose); morph targets (BlendShape deformers); cameras; each animation as a
take, the first the current one -- translation, rotation, scale, a morph target's
weight, and what ``KHR_node_visibility`` shows and hides as ``Visibility``; and
LOD groups (``MSFT_lod``: the levels back in the node tree as ``<base>_LOD<n>``
under a ``<base>`` LodGroup at the file's switch heights, :meth:`GlbLods.expand`:
the names engines read and the attribute DCCs read). Each ``KHR_lights_punctual``
light is an FBX light by :attr:`MeshConvert.FBX_LIGHT_CONVENTION` (from the one
rule, ``MeshConvert.fbx_light_values``): one a delivery's GLB holds on a turned
``<node>_light`` child (``_Lights.place``) is its node's own, as the FBX the
GLB was converted from held it; any other is its node's, turned from glTF's -Z
to FBX's -Y by a ``PostRotation`` as a camera is, or a ``<node>_light`` child's
where that turn would turn what the node holds. A camera a delivery's GLB
holds on a turned ``<node>_camera`` child (``_Fbx2Gltf.held_camera``) is its
node's own in the same way, unturned. Not carried, and reported by
name: a light's range, an animated property of a material or a light, and
point / line primitives. A file that requires a geometry-compression extension
(Draco, meshopt) is refused: decoding those needs a DCC.

glTF places a skinned mesh's vertices by its joints alone, ignoring the mesh
node's own transform, so that mesh lands at the FBX root at identity. Its
children still inherit the transform: a skinned node with children gets a
``<name>_pivot`` Null in its place in the hierarchy, carrying the node's
transform -- and its animation -- with the children linked under it.

glTF and FBX share a coordinate system (right-handed, Y up). Lengths are written
in centimeters with ``UnitScaleFactor`` 1, so a Maya scene in its default unit
takes the file 1:1 and the importer converts for any other -- no root node
carries a compensating scale.
"""

import base64
import bisect
import json
import logging
import math
import os
import struct
import subprocess
from array import array
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import unquote

from pythontk.file_utils.mesh_convert._fbx_writer import (
    FBX_TICKS_PER_SECOND,
    FbxNode,
    FbxWriter,
)
from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.file_utils.lod_chain import LodChain
from pythontk.file_utils.mesh_convert._lights import _Lights
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit
from pythontk.file_utils.mesh_convert.glb.lods import GlbLods
from pythontk.math_utils.quaternion import Quaternion

logger = logging.getLogger(__name__)

#: Containers :meth:`MeshConvert.gltf_to_fbx` reads.
GLTF_EXTENSIONS = (".glb", ".gltf")

#: Required extensions whose payload this converter cannot decode: the geometry
#: itself is compressed, so there is nothing to convert without a native decoder.
GLTF_UNDECODABLE_EXTENSIONS = frozenset(
    {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}
)

#: Extensions read here, or safely ignored (a texture transform is dropped the
#: way the Blender route's texture manifest drops it).
_UNDERSTOOD_EXTENSIONS = frozenset(
    {
        "KHR_texture_basisu",
        "EXT_texture_webp",
        "KHR_texture_transform",
        "KHR_mesh_quantization",
        "KHR_materials_emissive_strength",
        "KHR_node_visibility",
        "KHR_animation_pointer",
        "KHR_lights_punctual",
        GlbLods.EXTENSION,
    }
)

#: glTF meters -> FBX centimeters.
_UNIT = 100.0

#: The film a camera's lens is stated on, millimeters high: glTF names an angle
#: and no film, FBX both.
_FILM_HEIGHT = 24.0

#: What a morph target that moves nothing moves a point by.
_ZERO = (0.0, 0.0, 0.0)

#: The mesh, the skin it is bound to, and the node that weighs its targets itself.
_GeometryKey = Tuple[int, Optional[int], Optional[int]]

#: The frame rates an animation's key spacing is snapped to (see ``_infer_fps``).
_STANDARD_RATES = (12, 15, 23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 72, 96, 120)
#: Used when the keys reveal no rate: both Maya and Blender default to it.
_DEFAULT_FPS = 24.0

#: ``GlobalSettings.TimeMode`` for the rates FBX names; anything else is custom.
_TIME_MODES = {
    120: 1,
    100: 2,
    60: 3,
    50: 4,
    48: 5,
    30: 6,
    29.97: 9,
    25: 10,
    24: 11,
    23.976: 13,
    96: 15,
    72: 16,
    59.94: 17,
}
_TIME_MODE_CUSTOM = 14

#: Key interpolation flags (``FbxAnimCurveDef``).
_KEY_CONSTANT = 0x00000002
_KEY_LINEAR = 0x00000004
#: ``KeyAttrDataFloat``'s third slot is two packed int16 tangent weights
#: (1/3 each) stored in a float's bits -- the value every exporter writes.
_KEY_DATA = (
    0.0,
    0.0,
    struct.unpack("<f", struct.pack("<i", 218434821))[0],
    0.0,
)

# Map-type filename suffixes by the role sets an image feeds. Same rules as the
# Blender pull template's ``_map_suffix`` (mayatk ``templates/_import_scene.py``),
# which ``test_scene_import`` holds this to -- the consumer classifies both
# producers' files with one taxonomy.
_ROLE_BASE = "Base Color"
_ROLE_ALPHA = "Alpha"
_ROLE_METALLIC = "Metallic"
_ROLE_ROUGHNESS = "Roughness"
_ROLE_OCCLUSION = "Occlusion"
_ROLE_NORMAL = "Normal"
_ROLE_EMISSION = "Emission Color"

# The channels each texture slot of a glTF material drives, in a reading's
# terms; the component each is read from is ``MaterialFamilies.GLTF_OUTPUTS``.
_SLOT_CHANNELS = {
    "base": ("baseColor", "opacity"),
    "mr": ("roughness", "metallic"),
    "normal": ("normal",),
    "occlusion": ("ambientOcclusion",),
    "emissive": ("emission",),
}

_IMAGE_KINDS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/ktx2": "ktx2",
    "image/webp": "webp",
}


def _map_suffix(roles) -> Optional[str]:
    """The canonical map-type name for an image feeding *roles*, or ``None``."""
    if _ROLE_BASE in roles:
        return "Base_Color"
    # Any two of occlusion / roughness / metallic in one image is an ORM:
    # R=AO, G=Roughness, B=Metallic is exactly glTF's own packing.
    if len(roles & {_ROLE_METALLIC, _ROLE_ROUGHNESS, _ROLE_OCCLUSION}) > 1:
        return "ORM"
    if _ROLE_METALLIC in roles:
        return "Metallic"
    if _ROLE_ROUGHNESS in roles:
        return "Roughness"
    if _ROLE_OCCLUSION in roles:
        return "Ambient_Occlusion"
    if _ROLE_NORMAL in roles:
        return "Normal_OpenGL"  # glTF normals are OpenGL-convention by spec
    if _ROLE_EMISSION in roles:
        return "Emissive"
    if _ROLE_ALPHA in roles:
        return "Opacity"
    return None


def _safe_name(name: str, fallback: str) -> str:
    """*name* as a node name every importer holds verbatim: each character
    outside ``[A-Za-z0-9_]`` folded to ``_``, a leading digit prefixed with
    ``_`` -- the fold the Blender pull applies at its source."""
    from pythontk.str_utils._str_utils import StrUtils

    safe = StrUtils.to_legal_name(str(name or "")) or fallback
    return ("_" + safe) if safe[:1].isdigit() else safe


def _unique(name: str, taken: set) -> str:
    """*name*, or ``name_001``... -- the first spelling *taken* lacks (added)."""
    unique, n = name, 1
    while unique in taken:
        unique, n = f"{name}_{n:03d}", n + 1
    taken.add(unique)
    return unique


# ---------------------------------------------------------------- matrix math
# Flat 16-float matrices in glTF's column-major layout: element (row r, col c)
# at ``m[c * 4 + r]``, translation at 12..14 -- the layout FBX stores too.


def _mat_mul(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [
        sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4))
        for c in range(4)
        for r in range(4)
    ]


def _mat_inverse(m: Sequence[float]) -> List[float]:
    """General 4x4 inverse (identity for a singular matrix)."""
    a = [[m[c * 4 + r] for c in range(4)] for r in range(4)]
    inv = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    for col in range(4):
        pivot = max(range(col, 4), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            return _identity()
        a[col], a[pivot] = a[pivot], a[col]
        inv[col], inv[pivot] = inv[pivot], inv[col]
        p = a[col][col]
        a[col] = [v / p for v in a[col]]
        inv[col] = [v / p for v in inv[col]]
        for r in range(4):
            if r != col and a[r][col]:
                f = a[r][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col])]
                inv[r] = [x - f * y for x, y in zip(inv[r], inv[col])]
    return [inv[r][c] for c in range(4) for r in range(4)]


def _identity() -> List[float]:
    return [1.0 if i % 5 == 0 else 0.0 for i in range(16)]


def _trs_matrix(t, q, s) -> List[float]:
    rot = Quaternion.to_matrix(Quaternion.normalize(q))
    m = _identity()
    for c in range(3):
        for r in range(3):
            m[c * 4 + r] = rot[r][c] * s[c]
    m[12], m[13], m[14] = t
    return m


def _decompose(m: Sequence[float]):
    """``(translation, rotation rows, scale)`` of affine matrix *m*:
    ``Quaternion.decompose``'s of one transform, without numpy, which this
    module runs without."""
    cols = [m[c * 4 : c * 4 + 3] for c in range(3)]
    scale = [math.sqrt(sum(v * v for v in col)) or 1.0 for col in cols]
    det = (
        cols[0][0] * (cols[1][1] * cols[2][2] - cols[2][1] * cols[1][2])
        - cols[1][0] * (cols[0][1] * cols[2][2] - cols[2][1] * cols[0][2])
        + cols[2][0] * (cols[0][1] * cols[1][2] - cols[1][1] * cols[0][2])
    )
    if det < 0:
        scale[0] = -scale[0]
    rot = [[cols[c][r] / scale[c] for c in range(3)] for r in range(3)]
    return list(m[12:15]), rot, scale


class _GltfDocument(object):
    """A glTF 2.0 document -- ``.glb`` or ``.gltf`` -- with its buffers resolved."""

    def __init__(self, path: str):
        self.path = path
        self.dir = os.path.dirname(path)
        self._bin = None
        if path.lower().endswith(".glb"):
            edit = GlbEdit.read(path)
            self.gltf = edit.gltf
            self._bin = edit.bin_data
        else:
            with open(path, "r", encoding="utf-8") as fh:
                self.gltf = json.load(fh)
        self._buffers: Dict[int, Any] = {}

    def _external(self, uri: str) -> bytes:
        if uri.startswith("data:"):
            return base64.b64decode(uri.split(",", 1)[1])
        with open(os.path.join(self.dir, unquote(uri)), "rb") as fh:
            return fh.read()

    def buffer(self, index: int):
        if index not in self._buffers:
            entry = (self.gltf.get("buffers") or [])[index]
            uri = entry.get("uri")
            if uri:
                data = self._external(uri)
            elif self._bin is not None:
                data = self._bin
            else:
                raise ValueError(f"buffer {index} has no data")
            self._buffers[index] = data
        return self._buffers[index]

    def _view(self, index: int) -> Tuple[Any, int, int, int]:
        view = (self.gltf.get("bufferViews") or [])[index]
        if view.get("extensions"):
            raise ValueError(
                f"bufferView {index} is compressed "
                f"({', '.join(view['extensions'])}); it needs a native decoder"
            )
        return (
            self.buffer(view.get("buffer", 0)),
            int(view.get("byteOffset", 0)),
            int(view.get("byteLength", 0)),
            int(view.get("byteStride") or 0),
        )

    def view(self, index: int) -> bytes:
        """The bytes of bufferView *index*."""
        blob, offset, length, _ = self._view(index)
        return bytes(blob[offset : offset + length])

    def accessor(self, index: int) -> List[Tuple[float, ...]]:
        """Accessor *index* as element tuples, ``normalized`` and ``sparse`` applied."""
        acc = (self.gltf.get("accessors") or [])[index]
        ctype = acc["componentType"]
        fmt, size = GlbEdit.ACCESSOR_COMPONENT_TYPES[ctype]
        width = GlbEdit.ACCESSOR_TYPE_COUNT[acc["type"]]
        count = int(acc["count"])
        if acc.get("bufferView") is not None:
            blob, offset, _, stride = self._view(acc["bufferView"])
            base = offset + int(acc.get("byteOffset", 0))
            element = width * size
            if not stride or stride == element:
                flat = list(struct.unpack_from(f"<{count * width}{fmt}", blob, base))
            else:
                flat = []
                for i in range(count):
                    flat.extend(
                        struct.unpack_from(f"<{width}{fmt}", blob, base + i * stride)
                    )
        else:
            flat = [0] * (count * width)
        sparse = acc.get("sparse")
        if sparse:
            n = int(sparse["count"])
            ind, val = sparse["indices"], sparse["values"]
            ifmt = GlbEdit.ACCESSOR_COMPONENT_TYPES[ind["componentType"]][0]
            blob, offset, _, _ = self._view(ind["bufferView"])
            indices = struct.unpack_from(
                f"<{n}{ifmt}", blob, offset + int(ind.get("byteOffset", 0))
            )
            blob, offset, _, _ = self._view(val["bufferView"])
            values = struct.unpack_from(
                f"<{n * width}{fmt}", blob, offset + int(val.get("byteOffset", 0))
            )
            for k, i in enumerate(indices):
                flat[i * width : (i + 1) * width] = values[k * width : (k + 1) * width]
        if acc.get("normalized"):
            if ctype in (5121, 5123):
                peak = float((1 << (size * 8)) - 1)
                flat = [v / peak for v in flat]
            elif ctype in (5120, 5122):
                peak = float((1 << (size * 8 - 1)) - 1)
                flat = [max(v / peak, -1.0) for v in flat]
        it = iter(flat)
        return list(zip(*[it] * width))

    def image(self, index: int) -> Tuple[Optional[bytes], str]:
        """``(bytes, kind)`` of image *index*; kind is png / jpg / ktx2 / webp."""
        entry = (self.gltf.get("images") or [])[index]
        data = None
        if entry.get("uri"):
            try:
                data = self._external(entry["uri"])
            except OSError:
                data = None
        elif entry.get("bufferView") is not None:
            data = self.view(entry["bufferView"])
        kind = _IMAGE_KINDS.get(entry.get("mimeType", ""))
        if kind is None and data:
            if data[:8] == b"\x89PNG\r\n\x1a\n":
                kind = "png"
            elif data[:2] == b"\xff\xd8":
                kind = "jpg"
            elif data[:12] == b"\xabKTX 20\xbb\r\n\x1a\n":
                kind = "ktx2"
            elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
                kind = "webp"
        return data, kind or "png"


class _GltfToFbx(object):
    """One conversion: the FBX records and the manifest sections for a document."""

    def __init__(
        self,
        doc: _GltfDocument,
        *,
        texture_dir: str,
        include_animation: bool,
        fps: Optional[float],
        carry_records: bool = False,
    ):
        self.doc = doc
        self.gltf = doc.gltf
        self.texture_dir = texture_dir
        self.carry_records = carry_records
        self.image_files: Dict[int, Optional[str]] = {}
        self.include_animation = include_animation
        self.fps = fps
        self._next_id = 1000000
        self.objects: List[FbxNode] = []
        self.links: List[Tuple[Any, ...]] = []
        self.counts: Dict[str, int] = {}
        self.skipped: Dict[str, List[str]] = {}
        self.report: Dict[str, Any] = {}
        self.takes: List[Tuple[str, float, float]] = []
        self.scene_section: Optional[Dict[str, Any]] = None
        #: The records the carrier holds (:meth:`_carrier`).
        self.held: Dict[str, Any] = {}

    # ------------------------------------------------------------ bookkeeping
    def _id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _object(self, record: FbxNode, kind: str) -> FbxNode:
        self.objects.append(record)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return record

    def _link(self, child: int, parent: int, prop: Optional[str] = None) -> None:
        self.links.append((child, parent, prop))

    def _skip(self, what: str, name: str) -> None:
        names = self.skipped.setdefault(what, [])
        if name not in names:
            names.append(name)

    def _label(self, name: Optional[str], fallback: str, taken: set) -> str:
        """*name* as its FBX object is named: the glTF's own, which its records
        name it by, in a delivery; else one every host holds verbatim and no
        other object has."""
        if self.carry_records:
            return str(name or fallback)
        return _unique(_safe_name(name, fallback), taken)

    # ------------------------------------------------------------ the run
    def build(self) -> None:
        self._check_extensions()
        # MSFT_lod's levels sit out of the node tree; FBX holds them as nodes.
        self.lod_groups = GlbLods.expand(self.gltf)
        nodes = self.gltf.get("nodes") or []
        self.order, self.parent = self._scene_order()
        if self.include_animation:
            self._check_animation_values()
        self.joints = {
            j for skin in self.gltf.get("skins") or [] for j in skin.get("joints") or []
        }
        self.lit = self._lights_held(nodes)
        self.viewed = self._cameras_held(nodes)
        taken: set = set()
        self.names: Dict[int, str] = {}
        for i in self.order:
            node = nodes[i]
            mesh = node.get("mesh")
            label = node.get("name") or (
                (self.gltf.get("meshes") or [])[mesh].get("name")
                if mesh is not None
                else None
            )
            group = self.parent.get(i)
            if group in self.lod_groups:
                # A level is named after its group, whose numbered tail (a
                # second instance's) goes before the suffix: still a level name.
                level = (nodes[group].get("children") or []).index(i)
                label = LodChain.level_name(self.names[group], level)
            self.names[i] = self._label(label, f"node{i}", taken)

        # An FBX's blend shapes are its mesh's: a node that weighs the targets
        # itself, at rest or in a clip, wears a mesh of its own.
        weighing = {i for i in self.order if nodes[i].get("weights")}
        if self.include_animation:
            weighing |= {
                (channel.get("target") or {}).get("node")
                for anim in self.gltf.get("animations") or []
                for channel in anim.get("channels") or []
                if (channel.get("target") or {}).get("path") == "weights"
            }
        self.geometries: Dict[_GeometryKey, Dict[str, Any]] = {}
        self.node_geometry: Dict[int, _GeometryKey] = {}
        for i in self.order:
            node = nodes[i]
            if node.get("mesh") is None:
                continue
            key = (node["mesh"], node.get("skin"), i if i in weighing else None)
            if key not in self.geometries:
                self.geometries[key] = self._geometry(
                    key[0], key[1], label=self.names[i], weights=node.get("weights")
                )
            if self.geometries[key] is not None:
                self.node_geometry[i] = key
        # Meshes that converted to nothing leave no geometry behind.
        self.geometries = {k: g for k, g in self.geometries.items() if g is not None}

        self._materials()
        self._models()
        if self.carry_records:
            self._carrier()
        self._skins()
        if self.include_animation:
            self._animation()
        elif self.gltf.get("animations"):
            self._skip("animations (include_animation=False)", "all")
        for what, names in self.skipped.items():
            logger.warning(
                "gltf_to_fbx: %s not carried: %s", what, ", ".join(names[:12])
            )
        self.report.update(
            skins=sum(1 for g in self.geometries.values() if g["skin"] is not None),
            nodes=len(self.order),
            meshes=len(self.geometries),
            materials=len(self.material_ids),
            skipped={k: list(v) for k, v in self.skipped.items()},
            lod_groups=sum(1 for i in self.lod_groups if i in self.model_ids),
        )

    def _lights_held(self, nodes: List[dict]) -> Dict[int, Tuple[dict, bool]]:
        """``{node: (what it states of its light, turned)}`` for each node of
        the scene a light is: its own light, turned from glTF's -Z to FBX's -Y
        (:meth:`_model`); or, for a node holding no mesh, camera, joint or LOD
        group, the light a child placed it (``_Lights.placed``), unturned:
        the FBX's light shines along its node's -Y, as the FBX a delivery's
        GLB was converted from holds it. That child is then no node of the
        FBX's (one a clip or a skin names stays one)."""
        lit: Dict[int, Tuple[dict, bool]] = {}
        for i in self.order:
            own = self._extension(nodes[i], _Lights.GLTF_LIGHTS)
            if own:
                lit[i] = (own, True)
        placed = self._fold(nodes, _Lights.placed, skip=set(lit))
        lit.update((i, (stated, False)) for i, stated in placed.items())
        return lit

    def _cameras_held(self, nodes: List[dict]) -> Dict[int, int]:
        """``{node: camera}`` for each node of the scene, but a lit one, whose
        camera a turned child holds (``_Fbx2Gltf.held_camera``) where the
        FBX-to-GLB conversion would have moved it there: the node keeps
        another child or a rotation key (``_Fbx2Gltf._hold_cameras``). The
        FBX's camera is the node's own again, unturned, looking down the
        node's +X with its children and keys as the FBX a delivery's GLB was
        converted from holds them. That child is then no node of the FBX's
        (one a clip or a skin names stays one). A camera-only child on a node
        with neither is the file's own node, as authored, and stays."""
        from pythontk.file_utils.mesh_convert._fbx2gltf import _Fbx2Gltf

        keyed = _Fbx2Gltf.rotation_keyed(self.gltf)
        unmoved = {i for i, node in enumerate(nodes) if i not in keyed and len(node.get("children") or ()) < 2}
        return self._fold(nodes, _Fbx2Gltf.held_camera, skip=set(self.lit) | unmoved)

    def _fold(self, nodes: List[dict], held: Callable[[dict, dict, int], Any], skip: Set[int]) -> Dict[int, Any]:
        """``{node: what *held* finds}`` for each node of the scene, but
        *skip*'s and one holding a mesh, camera, joint or LOD group, with
        exactly one child no clip or skin names in which ``held(node, child,
        node's index)`` finds something (not None); that child leaves the
        scene's order: it is no node of the FBX's."""
        named = {
            (channel.get("target") or {}).get("node")
            for anim in self.gltf.get("animations") or []
            for channel in anim.get("channels") or []
        } | self.joints
        found: Dict[int, Any] = {}
        folded = set()
        for i in self.order:
            node = nodes[i]
            if i in skip or any(node.get(key) is not None for key in ("mesh", "camera")):
                continue
            if i in self.joints or i in self.lod_groups:
                continue
            hits = [
                (c, held(node, nodes[c], i))
                for c in node.get("children") or []
                if isinstance(c, int) and 0 <= c < len(nodes) and c not in named
            ]
            hits = [(c, what) for c, what in hits if what is not None]
            if len(hits) == 1:
                found[i] = hits[0][1]
                folded.add(hits[0][0])
        if folded:
            self.order = [i for i in self.order if i not in folded]
            for child in folded:
                self.parent.pop(child, None)
        return found

    def _light_of(self, stated: dict, name: str) -> Optional[Dict[str, Any]]:
        """The punctual light *stated* names (``_Lights.gltf_punctual``), or
        None, the node *name* reported, where the file holds none it names.
        What it states an FBX light has no place for (a range) is reported."""
        held = ((self.gltf.get("extensions") or {}).get(_Lights.GLTF_LIGHTS) or {}).get("lights") or []
        which = stated.get("light")
        light = held[which] if isinstance(which, int) and 0 <= which < len(held) and isinstance(held[which], dict) else {}
        punctual = _Lights.gltf_punctual(light)
        if punctual is None:
            self._skip("lights", name)
        elif light.get("range") is not None:
            self._skip(f"light ranges ({_Lights.GLTF_LIGHTS})", name)
        return punctual

    def _check_extensions(self) -> None:
        required = set(self.gltf.get("extensionsRequired") or [])
        refused = sorted(required & GLTF_UNDECODABLE_EXTENSIONS)
        if refused:
            raise ValueError(
                f"{os.path.basename(self.doc.path)} requires {', '.join(refused)} "
                "(compressed geometry); it needs a DCC importer such as Blender's."
            )
        for ext in sorted(required - _UNDERSTOOD_EXTENSIONS):
            self._skip("required extensions (ignored)", ext)

    def _check_animation_values(self) -> None:
        """Refuse a channel this converts whose key times or values hold a NaN
        or an infinity, or whose key times do not increase -- glTF allows
        none of it -- naming its node, before anything is written."""
        animations = self.gltf.get("animations") or []
        if not animations:
            return
        nodes = self.gltf.get("nodes") or []
        scene = set(self.order)
        # The repair opens a .glb only; a .gltf is fixed where it was written.
        fix = (
            "repair the file (MeshConvert.fix_glb_nonfinite_keys) and convert it again"
            if self.doc.path.lower().endswith(".glb")
            else "fix it where it was written and convert it again"
        )
        for anim in animations:
            self._check_clip_values(anim, nodes, scene, fix)

    def _check_clip_values(self, anim, nodes, scene, fix) -> None:
        """:meth:`_check_animation_values`' one animation."""
        samplers = anim.get("samplers") or []
        for channel in anim.get("channels") or []:
            target = channel.get("target") or {}
            node, path = target.get("node"), target.get("path")
            index = channel.get("sampler")
            if (
                node not in scene
                or path not in ("translation", "rotation", "scale", "weights")
                or not isinstance(index, int)
                or not 0 <= index < len(samplers)
            ):
                continue
            sampler = samplers[index] or {}
            if not isinstance(sampler.get("input"), int) or not isinstance(
                sampler.get("output"), int
            ):
                continue
            name = nodes[node].get("name") or f"node{node}"
            where = f"{os.path.basename(self.doc.path)}: node {name!r}'s {path} channel"
            times = [t[0] for t in self.doc.accessor(sampler.get("input"))]
            bad = [k for k, t in enumerate(times) if not math.isfinite(t)]
            if bad:
                raise ValueError(
                    f"{where} holds {len(bad)} non-finite key time(s), the first "
                    f"at key {bad[0]}, which glTF does not allow; {fix}."
                )
            back = next(
                (k for k in range(1, len(times)) if times[k] <= times[k - 1]), None
            )
            if back is not None:
                raise ValueError(
                    f"{where}'s key times do not increase (key {back} at "
                    f"{times[back]:g} s after {times[back - 1]:g} s), which glTF "
                    "requires; fix them where the file was written and convert "
                    "it again."
                )
            values = self.doc.accessor(sampler.get("output"))
            bad = [k for k, v in enumerate(values) if not all(map(math.isfinite, v))]
            if bad:
                raise ValueError(
                    f"{where} holds {len(bad)} non-finite value(s), the first at "
                    f"element {bad[0]}, which glTF does not allow; {fix}."
                )

    def _scene_order(self) -> Tuple[List[int], Dict[int, int]]:
        """Nodes of the default scene (else the first: an FBX holds one scene,
        so a file's others are not converted), parents first, and each one's
        parent.
        The file's own records carrier (``SceneRecords.glb_carrier``) is no
        object of the scene: the FBX's is :meth:`_carrier`'s, never a
        second. In a delivery neither is a converter's root
        (``SceneRecords.GLB_CONVERTER_ROOT``) that places nothing: it stands for
        the FBX's own, and no record names a node under it."""
        from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords

        nodes = self.gltf.get("nodes") or []
        carrier = SceneRecords.glb_carrier(self.gltf)
        scenes = self.gltf.get("scenes") or []
        if scenes:
            index = self.gltf.get("scene", 0)
            roots = list(
                (scenes[index] if 0 <= index < len(scenes) else scenes[0]).get("nodes")
                or []
            )
        else:
            children = {c for n in nodes for c in n.get("children") or []}
            roots = [i for i in range(len(nodes)) if i not in children]
        if self.carry_records:
            roots = [c for i in roots for c in (self._converter_root(i) or [i])]
        order: List[int] = []
        parent: Dict[int, int] = {}
        seen = set()
        stack = [(r, None) for r in reversed(roots)]
        while stack:
            i, p = stack.pop()
            if i in seen or i == carrier or not 0 <= i < len(nodes):
                continue
            seen.add(i)
            order.append(i)
            if p is not None:
                parent[i] = p
            for c in reversed(nodes[i].get("children") or []):
                stack.append((c, i))
        return order, parent

    def _converter_root(self, i: int) -> List[int]:
        """The children a converter's root *i* stands for; ``[]`` where node *i*
        is not one, or places something itself."""
        from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords

        nodes = self.gltf.get("nodes") or []
        node = nodes[i] if 0 <= i < len(nodes) else {}
        rest = {"translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]}
        bare = not any(key in node for key in ("mesh", "camera", "matrix")) and all(
            list(node.get(key, value)) == value for key, value in rest.items()
        )
        return list(node.get("children") or []) if bare and node.get("name") == SceneRecords.GLB_CONVERTER_ROOT else []

    # ------------------------------------------------------------ geometry
    @staticmethod
    def _triangles(indices: Sequence[int], mode: int) -> List[Tuple[int, int, int]]:
        if mode == 4:
            return [tuple(indices[i : i + 3]) for i in range(0, len(indices) - 2, 3)]
        if mode == 5:  # strip: alternate winding
            return [
                (indices[i], indices[i + 1], indices[i + 2])
                if i % 2 == 0
                else (indices[i + 1], indices[i], indices[i + 2])
                for i in range(len(indices) - 2)
            ]
        return [  # fan
            (indices[0], indices[i], indices[i + 1]) for i in range(1, len(indices) - 1)
        ]

    def _geometry(
        self,
        mesh_index: int,
        skin_index: Optional[int],
        label: str,
        weights: Optional[Sequence[float]] = None,
    ) -> Optional[Dict[str, Any]]:
        """The ``Geometry`` of mesh *mesh_index* bound to *skin_index*, its
        blend shapes at *weights* (the mesh's own when ``None``)."""
        doc = self.doc
        mesh = (self.gltf.get("meshes") or [])[mesh_index]
        mesh_name = mesh.get("name") or label
        prims = []
        for prim in mesh.get("primitives") or []:
            if prim.get("mode", 4) not in (4, 5, 6):
                self._skip("point/line primitives", mesh_name)
            elif "POSITION" not in (prim.get("attributes") or {}):
                self._skip("primitives without positions", mesh_name)
            else:
                prims.append(prim)
        if not prims:
            return None
        attrs = [p["attributes"] for p in prims]
        uv_sets = 0
        while uv_sets < 2 and any(f"TEXCOORD_{uv_sets}" in a for a in attrs):
            uv_sets += 1
        has_color = any("COLOR_0" in a for a in attrs)
        skinned = skin_index is not None and any("JOINTS_0" in a for a in attrs)

        welded: Dict[Any, int] = {}
        vertices = array("d")
        polys = array("i")
        normals = array("d")
        poly_slots = array("i")
        uvs = [(array("d"), {}, array("i")) for _ in range(uv_sets)]
        colors = (array("d"), {}, array("i")) if has_color else None
        slots: List[Optional[int]] = []
        influences: Dict[int, Dict[int, float]] = {}
        # Per target: what it moves each point by, and turns its normal by.
        targets: List[Dict[int, Tuple[Any, Any]]] = [
            {} for _ in range(max(len(p.get("targets") or []) for p in prims))
        ]
        degenerate = 0

        def indexed(table, value):
            values, lookup, index = table
            at = lookup.get(value)
            if at is None:
                at = lookup[value] = len(lookup)
                values.extend(value)
            index.append(at)

        for prim in prims:
            a = prim["attributes"]
            positions = doc.accessor(a["POSITION"])
            prim_normals = doc.accessor(a["NORMAL"]) if "NORMAL" in a else None
            prim_uvs = [
                doc.accessor(a[f"TEXCOORD_{k}"]) if f"TEXCOORD_{k}" in a else None
                for k in range(uv_sets)
            ]
            prim_colors = doc.accessor(a["COLOR_0"]) if "COLOR_0" in a else None
            skin_sets = []
            if skinned:
                k = 0
                while f"JOINTS_{k}" in a and f"WEIGHTS_{k}" in a:
                    skin_sets.append(
                        (
                            doc.accessor(a[f"JOINTS_{k}"]),
                            doc.accessor(a[f"WEIGHTS_{k}"]),
                        )
                    )
                    k += 1
            morphs = [
                (
                    doc.accessor(target["POSITION"]) if "POSITION" in target else None,
                    doc.accessor(target["NORMAL"]) if "NORMAL" in target else None,
                )
                for target in prim.get("targets") or []
            ]

            local = []
            for v, pos in enumerate(positions):
                bound = None
                if skinned:
                    acc: Dict[int, float] = {}
                    for joints, ws in skin_sets:
                        for j, w in zip(joints[v], ws[v]):
                            if w > 0.0:
                                acc[int(j)] = acc.get(int(j), 0.0) + w
                    bound = tuple(sorted(acc.items()))
                key = (pos, bound)
                if morphs:  # points that part in a target are two points
                    key += (tuple(moves[v] if moves else None for moves, _turns in morphs),)
                cp = welded.get(key)
                if cp is None:
                    cp = welded[key] = len(welded)
                    vertices.extend((pos[0] * _UNIT, pos[1] * _UNIT, pos[2] * _UNIT))
                    for j, w in bound or ():
                        influences.setdefault(j, {})[cp] = w
                    for target, (moves, turns) in zip(targets, morphs):
                        move = moves[v] if moves else _ZERO
                        turn = turns[v] if turns else _ZERO
                        if any(move) or any(turn):
                            target[cp] = (move, turn)
                local.append(cp)

            if prim.get("indices") is not None:
                indices = [e[0] for e in doc.accessor(prim["indices"])]
            else:
                indices = list(range(len(positions)))
            material = prim.get("material")
            if material not in slots:
                slots.append(material)
            slot = slots.index(material)
            for tri in self._triangles(indices, prim.get("mode", 4)):
                c = [local[i] for i in tri]
                if c[0] == c[1] or c[1] == c[2] or c[0] == c[2]:
                    degenerate += 1
                    continue
                polys.extend((c[0], c[1], -c[2] - 1))
                poly_slots.append(slot)
                if prim_normals is not None:
                    for i in tri:
                        normals.extend(prim_normals[i])
                else:  # glTF: no normals means flat shading
                    p0, p1, p2 = (positions[i] for i in tri)
                    e1 = [p1[k] - p0[k] for k in range(3)]
                    e2 = [p2[k] - p0[k] for k in range(3)]
                    n = [
                        e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0],
                    ]
                    length = math.sqrt(sum(x * x for x in n)) or 1.0
                    normals.extend([x / length for x in n] * 3)
                for k, table in enumerate(uvs):
                    source = prim_uvs[k]
                    for i in tri:
                        # glTF's V runs down the image, FBX's up.
                        indexed(
                            table,
                            (source[i][0], 1.0 - source[i][1])
                            if source
                            else (0.0, 0.0),
                        )
                if colors is not None:
                    for i in tri:
                        rgba = tuple(prim_colors[i]) if prim_colors else (1.0, 1.0, 1.0)
                        indexed(colors, rgba + (1.0,) * (4 - len(rgba)))
        if degenerate:
            logger.debug(
                "gltf_to_fbx: %s: %d degenerate triangle(s) dropped",
                mesh_name,
                degenerate,
            )
        if not polys:
            return None

        geo_id = self._id()
        geo = self._object(
            FbxNode(
                "Geometry",
                FbxWriter.i64(geo_id),
                f"{mesh_name}\x00\x01Geometry",
                "Mesh",
            ),
            "Geometry",
        )
        geo.add("GeometryVersion", 124)
        geo.add("Vertices", FbxWriter.array("d", vertices))
        geo.add("PolygonVertexIndex", FbxWriter.array("i", polys))
        layer = geo.add("LayerElementNormal", 0)
        layer.add("Version", 101)
        layer.add("Name", "")
        layer.add("MappingInformationType", "ByPolygonVertex")
        layer.add("ReferenceInformationType", "Direct")
        layer.add("Normals", FbxWriter.array("d", normals))
        for k, (values, _, index) in enumerate(uvs):
            layer = geo.add("LayerElementUV", k)
            layer.add("Version", 101)
            layer.add("Name", f"map{k + 1}")
            layer.add("MappingInformationType", "ByPolygonVertex")
            layer.add("ReferenceInformationType", "IndexToDirect")
            layer.add("UV", FbxWriter.array("d", values))
            layer.add("UVIndex", FbxWriter.array("i", index))
        if colors is not None:
            layer = geo.add("LayerElementColor", 0)
            layer.add("Version", 101)
            layer.add("Name", "colorSet1")
            layer.add("MappingInformationType", "ByPolygonVertex")
            layer.add("ReferenceInformationType", "IndexToDirect")
            layer.add("Colors", FbxWriter.array("d", colors[0]))
            layer.add("ColorIndex", FbxWriter.array("i", colors[2]))
        has_materials = any(s is not None for s in slots)
        if has_materials:
            layer = geo.add("LayerElementMaterial", 0)
            layer.add("Version", 101)
            layer.add("Name", "")
            uniform = len(slots) == 1
            layer.add("MappingInformationType", "AllSame" if uniform else "ByPolygon")
            layer.add("ReferenceInformationType", "IndexToDirect")
            layer.add("Materials", FbxWriter.array("i", [0] if uniform else poly_slots))
        layer = geo.add("Layer", 0)
        layer.add("Version", 100)
        kinds = ["LayerElementNormal"]
        kinds += ["LayerElementUV"] if uv_sets else []
        kinds += ["LayerElementColor"] if colors is not None else []
        kinds += ["LayerElementMaterial"] if has_materials else []
        for kind in kinds:
            element = layer.add("LayerElement")
            element.add("Type", kind)
            element.add("TypedIndex", 0)
        for k in range(1, uv_sets):
            layer = geo.add("Layer", k)
            layer.add("Version", 100)
            element = layer.add("LayerElement")
            element.add("Type", "LayerElementUV")
            element.add("TypedIndex", k)
        return {
            "id": geo_id,
            "slots": slots if has_materials else [],
            "skin": skin_index if skinned else None,
            "influences": influences,
            "label": mesh_name,
            "shapes": self._shapes(geo_id, mesh, mesh_name, targets, weights),
        }

    def _shapes(self, geo_id: int, mesh: dict, label: str, targets, weights) -> List[int]:
        """*targets* as the geometry's ``BlendShape`` deformer, a channel each at
        its weight and named as the mesh names it (``extras.targetNames``, where
        every exporter writes them); the channels' ids, in target order."""
        if not targets:
            return []
        extras = mesh.get("extras")
        names = extras.get("targetNames") if isinstance(extras, dict) else None
        names = names if isinstance(names, list) else []
        weights = list(weights or mesh.get("weights") or ())
        blend_id = self._id()
        blend = self._object(
            FbxNode("Deformer", FbxWriter.i64(blend_id), f"{label}\x00\x01Deformer", "BlendShape"),
            "Deformer",
        )
        blend.add("Version", 100)
        self._link(blend_id, geo_id)
        channels: List[int] = []
        for k, moved in enumerate(targets):
            name = str(names[k]) if k < len(names) and names[k] else f"{label}_target{k}"
            percent = 100.0 * float(weights[k] if k < len(weights) else 0.0)
            channel_id, shape_id = self._id(), self._id()
            channel = self._object(
                FbxNode(
                    "Deformer", FbxWriter.i64(channel_id), f"{name}\x00\x01SubDeformer", "BlendShapeChannel"
                ),
                "Deformer",
            )
            channel.add("Version", 100)
            channel.add("DeformPercent", percent)
            channel.add("FullWeights", FbxWriter.array("d", [100.0]))
            channel.add("Properties70").p("DeformPercent", "Number", "", "A", percent)
            shape = self._object(
                FbxNode("Geometry", FbxWriter.i64(shape_id), f"{name}\x00\x01Geometry", "Shape"), "Geometry"
            )
            points = sorted(moved)
            shape.add("Version", 100)
            shape.add("Indexes", FbxWriter.array("i", points))
            shape.add("Vertices", FbxWriter.array("d", [v * _UNIT for p in points for v in moved[p][0]]))
            shape.add("Normals", FbxWriter.array("d", [v for p in points for v in moved[p][1]]))
            self._link(shape_id, channel_id)
            self._link(channel_id, blend_id)
            channels.append(channel_id)
        return channels

    # ------------------------------------------------------------ materials
    def _image_of(self, texture_ref: Optional[dict]) -> Optional[int]:
        """The image a material's texture reference resolves to -- the core
        ``source`` when it is one any reader opens, else a container extension's."""
        if not isinstance(texture_ref, dict):
            return None
        textures = self.gltf.get("textures") or []
        index = texture_ref.get("index")
        if not isinstance(index, int) or not 0 <= index < len(textures):
            return None
        texture = textures[index]
        ext = texture.get("extensions") or {}
        for key in ("KHR_texture_basisu", "EXT_texture_webp"):
            if texture.get("source") is None and key in ext:
                return ext[key].get("source")
        return texture.get("source")

    def _materials(self) -> None:
        materials = self.gltf.get("materials") or []
        used = []
        for geo in self.geometries.values():
            for slot in geo["slots"]:
                if slot not in used:
                    used.append(slot)
        taken: set = set()
        self.material_names: Dict[Optional[int], str] = {}
        for index in used:
            label = materials[index].get("name") if index is not None else "default"
            # One record entry per material: two of one name are told apart.
            named = self._label(label, f"material{index}", set())
            self.material_names[index] = _unique(named, taken)

        # Which images each material uses, and in which roles.
        refs: Dict[Optional[int], List[Tuple[str, int, set]]] = {}
        roles: Dict[Tuple[str, int], set] = {}
        for index in used:
            if index is None:
                continue
            mat = materials[index]
            pbr = mat.get("pbrMetallicRoughness") or {}
            base_roles = {_ROLE_BASE}
            if mat.get("alphaMode", "OPAQUE") != "OPAQUE":
                base_roles.add(_ROLE_ALPHA)
            for slot, ref, role_set in (
                ("base", pbr.get("baseColorTexture"), base_roles),
                (
                    "mr",
                    pbr.get("metallicRoughnessTexture"),
                    {_ROLE_METALLIC, _ROLE_ROUGHNESS},
                ),
                ("normal", mat.get("normalTexture"), {_ROLE_NORMAL}),
                ("occlusion", mat.get("occlusionTexture"), {_ROLE_OCCLUSION}),
                ("emissive", mat.get("emissiveTexture"), {_ROLE_EMISSION}),
            ):
                image = self._image_of(ref)
                if image is None:
                    continue
                refs.setdefault(index, []).append((slot, image, role_set))
                roles.setdefault((self.material_names[index], image), set()).update(
                    role_set
                )
        # First claim names the file: one image is one file, whatever shares it.
        classified: Dict[int, str] = {}
        for (name, image), role_set in roles.items():
            suffix = _map_suffix(role_set)
            if suffix and image not in classified:
                classified[image] = f"{name}_{suffix}"
        if self.carry_records:
            # The record states each map's role: a file keeps its image's own name.
            images = self.gltf.get("images") or []
            for image in list(classified):
                entry = images[image] if 0 <= image < len(images) else {}
                if entry.get("name") or not str(entry.get("uri") or "data:").startswith("data:"):
                    del classified[image]
        files = self._write_images(
            sorted({image for entries in refs.values() for _, image, _ in entries}),
            classified,
        )

        self.image_files = files
        self.material_ids: Dict[Optional[int], int] = {}
        self.manifest_materials: List[Dict[str, Any]] = []
        textures: Dict[str, int] = {}
        for index in used:
            mat = materials[index] if index is not None else {}
            name = self.material_names[index]
            pbr = mat.get("pbrMetallicRoughness") or {}
            # A material that names no color is glTF's default, white (what
            # its entry states too); a primitive with no material at all
            # gets a placeholder's gray.
            unnamed = (0.8, 0.8, 0.8, 1.0) if index is None else (1.0, 1.0, 1.0, 1.0)
            base = list(pbr.get("baseColorFactor") or unnamed)
            strength = (
                (mat.get("extensions") or {})
                .get("KHR_materials_emissive_strength", {})
                .get("emissiveStrength", 1.0)
            )
            emissive = [v * strength for v in mat.get("emissiveFactor") or (0, 0, 0)]
            mat_id = self._id()
            record = self._object(
                FbxNode(
                    "Material", FbxWriter.i64(mat_id), f"{name}\x00\x01Material", ""
                ),
                "Material",
            )
            record.add("Version", 102)
            record.add("ShadingModel", "lambert")
            record.add("MultiLayer", 0)
            props = record.add("Properties70")
            props.p("DiffuseColor", "Color", "", "A", *[float(v) for v in base[:3]])
            props.p("DiffuseFactor", "Number", "", "A", 1.0)
            if any(emissive):
                props.p(
                    "EmissiveColor", "Color", "", "A", *[float(v) for v in emissive]
                )
                props.p("EmissiveFactor", "Number", "", "A", 1.0)
            if mat.get("alphaMode") == "BLEND" and base[3] < 1.0:
                props.p("TransparentColor", "Color", "", "A", 1.0, 1.0, 1.0)
                props.p("TransparencyFactor", "Number", "", "A", 1.0 - float(base[3]))
            self.material_ids[index] = mat_id

            if index is None:
                continue  # no material of the file's to state
            listed: List[str] = []
            maps: List[Dict[str, Any]] = []
            unread: List[str] = []
            for slot, image, _ in refs.get(index) or ():
                # Each role glTF reads of the image; a base color's alpha is
                # the opacity only where the material blends or cuts out.
                channels = [
                    channel
                    for channel in _SLOT_CHANNELS[slot]
                    if channel != "opacity" or mat.get("alphaMode", "OPAQUE") != "OPAQUE"
                ]
                path = files.get(image)
                if not path:
                    # Said, so a receiver names it; the channel is still the
                    # image's, so no factor stands in for it.
                    unread.extend(f"{channel}: its image could not be decoded" for channel in channels)
                    continue
                if path not in listed:
                    listed.append(path)
                # Each by the component glTF reads it from.
                for channel in channels:
                    stated = {"channel": channel, "file": path}
                    if channel in MaterialFamilies.GLTF_OUTPUTS:
                        stated["output"] = MaterialFamilies.GLTF_OUTPUTS[channel]
                    maps.append(stated)
                prop = {
                    "base": "DiffuseColor",
                    "normal": "NormalMap",
                    "emissive": "EmissiveColor",
                }.get(slot)
                if prop:
                    if path not in textures:
                        textures[path] = self._texture(path)
                    self._link(textures[path], mat_id, prop)
            # The material's reading and what binds it; its objects are
            # added per model in ``_models``. Its values cross here alone: an
            # FBX lambert holds a color and no metal or roughness.
            props = MaterialFamilies.gltf_props(mat, notes=unread)
            reading = {"name": name, "family": "pbr", "props": props, "maps": maps}
            if unread:
                reading["unread"] = unread
            self.manifest_materials.append(
                MaterialReading.entry(
                    reading,
                    files=listed,
                    shader_type="gltf_pbr",
                )
            )
        self.report["textures"] = sum(1 for p in files.values() if p)
        self.report["textures_missing"] = sum(1 for p in files.values() if not p)

    def _write_images(
        self, images: List[int], classified: Dict[int, str]
    ) -> Dict[int, Optional[str]]:
        """Write each image to the texture dir as a file the host reads.

        PNG and JPEG are copied as they are. KTX2 is decoded through
        KTX-Software's ``ktx``, every map at once (:meth:`Ktx2Encoder.decode_all`),
        and WebP through Pillow, else FFmpeg: Maya reads neither container (a file
        node pointed at a ``.webp`` reports 0 x 0). Returns ``{image: path or
        None}``; a ``None`` is reported under ``textures (not decoded)``.
        """
        from pythontk.core_utils.app_launcher import AppLauncher
        from pythontk.file_utils.temp_artifacts import TempArtifacts
        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

        out: Dict[int, Optional[str]] = {}
        if not images:
            return out
        os.makedirs(self.texture_dir, exist_ok=True)
        entries = self.gltf.get("images") or []
        taken: set = set()
        failed: List[str] = []
        pending: List[Tuple[int, str, str, str]] = []  # image, stem, .ktx2, .png
        tmp = TempArtifacts("gltf_images", policy="scoped")
        try:
            for image in images:
                entry = entries[image] if 0 <= image < len(entries) else {}
                stem = classified.get(image) or _safe_name(
                    os.path.splitext(
                        os.path.basename(entry.get("name") or entry.get("uri") or "")
                    )[0],
                    f"image{image}",
                )
                data, kind = self.doc.image(image)
                if not data:
                    self._skip("unreadable images", stem)
                    out[image] = None
                    continue
                ext = kind if kind in ("png", "jpg") else "png"
                filename, n = f"{stem}.{ext}", 1
                while filename.lower() in taken:
                    filename, n = f"{stem}_{n}.{ext}", n + 1
                taken.add(filename.lower())
                path = os.path.join(self.texture_dir, filename)
                out[image] = path
                try:
                    if kind == "ktx2":
                        source = tmp.path(extension=".ktx2")
                        with open(source, "wb") as fh:
                            fh.write(data)
                        pending.append((image, stem, source, path))
                    elif kind == "webp":
                        self._decode_webp(data, path, tmp)
                    else:
                        with open(path, "wb") as fh:
                            fh.write(data)
                except (OSError, RuntimeError) as e:
                    failed.append(f"{stem} ({e})")
                    out[image] = None
            results = Ktx2Encoder.decode_all([(src, dst) for _, _, src, dst in pending])
            for (image, stem, _, _), result in zip(pending, results):
                if isinstance(result, Exception):
                    failed.append(f"{stem} ({result})")
                    out[image] = None
        finally:
            tmp.cleanup()
        if failed:
            self.skipped.setdefault("textures (not decoded)", []).extend(failed)
        return {
            image: AppLauncher.ansi_safe_path(path).replace("\\", "/") if path else None
            for image, path in out.items()
        }

    @staticmethod
    def _decode_webp(data: bytes, path: str, tmp) -> None:
        """Write WebP *data* to *path* as a PNG.

        Pillow where it imports, else FFmpeg (``VidUtils.resolve_ffmpeg``): mayapy
        ships no Pillow. The two decode identically (measured: a production
        lightmap atlas, every pixel equal).
        """
        try:
            from PIL import Image
        except ImportError:
            Image = None
        if Image is not None:
            import io

            with Image.open(io.BytesIO(data)) as im:
                im.save(path, format="PNG")
            return
        from pythontk.core_utils.app_launcher import AppLauncher
        from pythontk.vid_utils._vid_utils import VidUtils

        ffmpeg = VidUtils.resolve_ffmpeg(required=False)
        if not ffmpeg:
            raise RuntimeError("decoding WebP needs Pillow or FFmpeg")
        source = tmp.path(extension=".webp")
        with open(source, "wb") as fh:
            fh.write(data)
        try:
            result = AppLauncher.run(
                ffmpeg,
                args=["-y", "-loglevel", "error", "-i", source, path],
                timeout=120,
                hide_window=True,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("FFmpeg timed out decoding WebP") from None
        if result.returncode != 0 or not os.path.isfile(path):
            lines = ((result.stderr or "") + (result.stdout or "")).strip().splitlines()
            reason = lines[-1] if lines else f"exit {result.returncode}"
            raise RuntimeError(f"FFmpeg could not decode WebP: {reason}")

    def _texture(self, path: str) -> int:
        """A Texture + Video pair for the file at *path*, its bytes inside in a
        delivery; returns the texture id."""
        stem = os.path.splitext(os.path.basename(path))[0]
        content = None
        if self.carry_records:
            with open(path, "rb") as fh:
                content = fh.read()
            path = os.path.basename(path)
        tex_id, video_id = self._id(), self._id()
        texture = self._object(
            FbxNode("Texture", FbxWriter.i64(tex_id), f"{stem}\x00\x01Texture", ""),
            "Texture",
        )
        texture.add("Type", "TextureVideoClip")
        texture.add("Version", 202)
        texture.add("TextureName", f"{stem}\x00\x01Texture")
        texture.add("Properties70").p("UseMaterial", "bool", "", "", 1)
        texture.add("Media", f"{stem}\x00\x01Video")
        texture.add("FileName", path)
        texture.add("RelativeFilename", path)
        texture.add("ModelUVTranslation", 0.0, 0.0)
        texture.add("ModelUVScaling", 1.0, 1.0)
        texture.add("Texture_Alpha_Source", "None")
        texture.add("Cropping", 0, 0, 0, 0)
        video = self._object(
            FbxNode("Video", FbxWriter.i64(video_id), f"{stem}\x00\x01Video", "Clip"),
            "Video",
        )
        video.add("Type", "Clip")
        video.add("Properties70").p("Path", "KString", "XRefUrl", "", path)
        video.add("UseMipMap", 0)
        video.add("Filename", path)
        video.add("RelativeFilename", path)
        if content is not None:
            video.add("Content", FbxWriter.raw(content))
        self._link(video_id, tex_id)
        return tex_id

    # ------------------------------------------------------------ models
    def _rest(self, i: int) -> Tuple[List[float], Tuple[float, ...], List[float]]:
        """Node *i*'s local ``(translation (cm), XYZ Euler degrees, scale)``."""
        node = (self.gltf.get("nodes") or [])[i]
        if "matrix" in node:
            t, rot, s = _decompose(node["matrix"])
        else:
            t = list(node.get("translation") or (0.0, 0.0, 0.0))
            rot = Quaternion.to_matrix(
                Quaternion.normalize(node.get("rotation") or Quaternion.IDENTITY)
            )
            s = list(node.get("scale") or (1.0, 1.0, 1.0))
        # The spelling nearest zero: (360, 90, 360) is (0, 90, 0).
        euler = Quaternion.euler_near(
            "xyz", Quaternion.matrix_euler("xyz", rot), (0.0, 0.0, 0.0)
        )
        return [v * _UNIT for v in t], euler, s

    def _model(
        self,
        name: str,
        kind: str,
        parent_id: int,
        t,
        euler,
        s,
        heights=None,
        user=None,
        camera=None,
        visible=True,
        light=None,
        turned=True,
    ) -> int:
        """A *kind* (Mesh / LimbNode / Null / LodGroup / Camera / Light)
        ``Model`` at local ``t, euler, s``, linked under *parent_id* (0: the
        root), with the node attribute any but a Mesh carries (a LodGroup's:
        its *heights* as percent thresholds, a DCC's own writer's spelling,
        measured 2026-11-10; a Camera's: the glTF *camera*, *turned* from a
        glTF node's -Z to its own +X unless the node already looks down its
        +X; a Light's: the punctual *light*, *turned* from a glTF node's -Z to
        its own -Y unless the node already shines along its -Y), and *user*'s ``{name: value}``
        as user properties, as a DCC writes a custom attribute. Returns the
        model's id."""
        model_id = self._id()
        model = self._object(
            FbxNode("Model", FbxWriter.i64(model_id), f"{name}\x00\x01Model", kind),
            "Model",
        )
        model.add("Version", 232)
        props = model.add("Properties70")
        props.p("RotationActive", "bool", "", "", 1)
        props.p("InheritType", "enum", "", "", 1)
        props.p("DefaultAttributeIndex", "int", "Integer", "", 0)
        props.p("Lcl Translation", "Lcl Translation", "", "A", *[float(v) for v in t])
        props.p("Lcl Rotation", "Lcl Rotation", "", "A", *[float(v) for v in euler])
        props.p("Lcl Scaling", "Lcl Scaling", "", "A", *[float(v) for v in s])
        if kind == "Camera" and turned:
            # An FBX camera looks down its own +X, a glTF one down -Z; the turn
            # between them is the camera's, so its rotation stays the node's.
            props.p("PostRotation", "Vector3D", "Vector", "", 0.0, -90.0, 0.0)
        elif kind == "Light" and turned:
            # An FBX light shines along its own -Y, a glTF one along -Z: the
            # turn a GLB's light child takes from the one to the other.
            post = Quaternion.matrix_euler("xyz", Quaternion.to_matrix(_Lights.TURN))
            props.p("PostRotation", "Vector3D", "Vector", "", *(round(v, 9) + 0.0 for v in post))
        if not visible:
            props.p("Visibility", "Visibility", "", "A", 0.0)
        for key, value in (user or {}).items():
            if type(value) is int and not -(2**31) <= value < 2**31:
                # An FBX int holds 32 bits: the number as a double where one holds it exactly, else its digits.
                value = float(value) if abs(value) <= 2**53 else str(value)
            row = {bool: ("bool", ""), int: ("int", "Integer"), float: ("double", "Number")}.get(
                type(value), ("KString", "")
            )
            props.p(key, *row, "U", int(value) if isinstance(value, bool) else value)
        model.add("MultiLayer", 0)
        model.add("MultiTake", 0)
        model.add("Shading", True)
        model.add("Culling", "CullingOff")
        self._link(model_id, parent_id)
        if kind == "Mesh":
            return model_id
        attr_id = self._id()
        # A light's is named for its model, as a host's writer names it for its
        # shape: the FBX converter takes two of one name and type for one light.
        label = _unique(name, self.light_names) if kind == "Light" else ""
        attr = self._object(
            FbxNode(
                "NodeAttribute", FbxWriter.i64(attr_id), f"{label}\x00\x01NodeAttribute", kind
            ),
            "NodeAttribute",
        )
        if kind == "LimbNode":
            attr.add("Properties70").p("Size", "double", "Number", "", 33.333333)
            attr.add("TypeFlags", "Skeleton")
        elif kind == "LodGroup":
            from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

            lod = attr.add("Properties70")
            for row in FbxMedia.lod_group_rows(heights):
                lod.p(*row)
        elif kind == "Camera":
            self._camera(attr, camera or {})
        elif kind == "Light":
            self._light(attr, light)
        else:
            attr.add("TypeFlags", "Null")
            self.empties.append({"name": name, "display_type": "PLAIN_AXES"})
        self._link(attr_id, model_id)
        return model_id

    @staticmethod
    def _camera(attr: FbxNode, camera: dict) -> None:
        """The glTF *camera* as the ``Camera`` attribute *attr*: its angle as a
        lens on a film of its aspect, which every reader derives the angle from."""
        ortho = camera.get("type") == "orthographic"
        lens = camera.get(str(camera.get("type"))) or {}
        if ortho:
            wide, high = float(lens.get("xmag") or 1.0), float(lens.get("ymag") or 1.0)
            aspect, focal = abs(wide / high), 35.0
        else:
            aspect = float(lens.get("aspectRatio") or 16.0 / 9.0)
            half = math.tan(float(lens.get("yfov") or 0.8) / 2.0)
            focal = _FILM_HEIGHT / 2.0 / half
        film = (_FILM_HEIGHT * aspect / 25.4, _FILM_HEIGHT / 25.4)  # inches
        across = math.degrees(2.0 * math.atan(film[0] * 25.4 / 2.0 / focal))
        near = float(lens.get("znear") or 0.0)
        props = attr.add("Properties70")
        for key, value in (
            ("AspectWidth", 1000.0 * aspect),
            ("AspectHeight", 1000.0),
            ("FilmWidth", film[0]),
            ("FilmHeight", film[1]),
            ("FilmAspectRatio", aspect),
            ("NearPlane", near * _UNIT),
            # glTF's endless view: a file states a number.
            ("FarPlane", float(lens.get("zfar") or max(near, 0.1) * 1e5) * _UNIT),
            ("OrthoZoom", 2.0 * abs(wide) * _UNIT / FbxWriter.ZOOM_WIDTH if ortho else 1.0),
        ):
            props.p(key, "double", "Number", "", value)
        props.p("AspectRatioMode", "enum", "", "", 2)  # a fixed resolution's
        props.p("ApertureMode", "enum", "", "", 3)  # the angle is the focal length's
        props.p("GateFit", "enum", "", "", 2)  # the width's
        props.p("CameraProjectionType", "enum", "", "", 1 if ortho else 0)
        props.p("FieldOfView", "FieldOfView", "", "A", across)
        props.p("FocalLength", "Number", "", "A", focal)
        attr.add("TypeFlags", "Camera")
        attr.add("GeometryVersion", 124)

    @staticmethod
    def _light(attr: FbxNode, light: Dict[str, Any]) -> None:
        """The punctual *light* as the ``Light`` attribute *attr*, by
        :attr:`MeshConvert.FBX_LIGHT_CONVENTION` on this centimeter file, each
        row as the FBX SDK declares it (``FbxMedia.LIGHT_ROWS``)."""
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        props = attr.add("Properties70")
        for key, value in MeshConvert.fbx_light_values(light, 1.0 / _UNIT).items():
            values = value if isinstance(value, tuple) else (value,)
            # An enum and a switch are integers in the file, as the FBX SDK writes them.
            props.p(key, *FbxMedia.LIGHT_ROWS[key], *(int(v) if isinstance(v, int) else float(v) for v in values))
        attr.add("TypeFlags", "Light")
        attr.add("GeometryVersion", 124)

    def _carrier(self) -> None:
        """A root-level ``data_export`` carrier holding each record the glTF
        holds as it stands, its note (:meth:`MeshConvert.finish_fbx_deliverable`
        states it at the head), and the ``materials`` record its materials state
        (``MaterialFamilies.from_gltf``): each named as its FBX material, each
        map by the file it was written to."""
        from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord
        from pythontk.core_utils.engines.scene_export.scene_records import Scope, SceneRecords
        from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase

        held = SceneRecords.glb_held(self.gltf)
        names = {i: self.material_names[i] for i in self.material_ids if i is not None}
        if names:
            files = {i: os.path.basename(path) for i, path in self.image_files.items() if path}
            held[SceneRecords.MATERIALS.key] = MaterialFamilies.from_gltf(self.gltf, names=names, images=files)
        note = HandoffRecord.glb_note(self.gltf)
        if note:
            held[HandoffRecord.KEY] = note
        if not held:
            return
        self.held = held
        identity = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        texts = {key: r if isinstance(r, str) else json.dumps(r) for key, r in held.items()}
        self._model(SceneStoreBase.name(Scope.DELIVERABLE), "Null", 0, *identity, user=texts)
        self.empties.pop()  # a carrier is no empty of the scene's

    def write_record_files(self, folder: str) -> List[str]:
        """Write each file the records name that rides the glTF
        (``SceneRecords.GLB_MEDIA``: maps, probes, the sounds the cues play)
        into *folder*, in its own format: an HDR map's 8-bit web encoding is
        decoded back to OpenEXR. Returns the paths written; one that cannot be
        is warned."""
        from pythontk.audio_utils._audio_utils import AudioUtils
        from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
        from pythontk.file_utils.mesh_convert._media import _Media

        media = SceneRecords.GLB_MEDIA
        records = {key: record for key, record in self.held.items() if isinstance(record, dict)}
        sounds = AudioUtils.cue_sounds((records.get(SceneRecords.AUDIO.key) or {}).get("cues"))
        written: List[str] = []
        for name in [*SceneRecords.named_files(records), *sounds]:
            index = media.view(self.gltf, name)
            if index is None:
                continue  # a material's map, or a file that rides no view: said where it is embedded
            stated = (self.gltf["bufferViews"][index].get("extras")) or {}
            try:
                data = _Media.own_format(name, self.doc.view(index), stated)
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                logger.warning("gltf_to_fbx: %s is not carried: %s", name, error)
                continue
            written.append(os.path.join(folder, media.file_name(name)))
            with open(written[-1], "wb") as out:
                out.write(data)
        return written

    def _transform_model(self, i: Optional[int]) -> Optional[int]:
        """The model carrying node *i*'s own transform: a skinned mesh node's
        pivot (``None`` when it has none), else the node's model."""
        if i in self.skinned_nodes:
            return self.pivot_ids.get(i)
        return self.model_ids.get(i)

    def _models(self) -> None:
        nodes = self.gltf.get("nodes") or []
        self.model_ids: Dict[int, int] = {}
        self.pivot_ids: Dict[int, int] = {}
        self.empties: List[Dict[str, str]] = []
        self.light_names: set = set()
        self.skinned_nodes = {
            i
            for i, key in self.node_geometry.items()
            if self.geometries[key]["skin"] is not None
        }
        has_children = set(self.parent.values())
        taken = set(self.names.values())
        by_material = {e["name"]: e for e in self.manifest_materials}
        cameras = self.gltf.get("cameras") or []
        for i in self.order:
            name = self.names[i]
            heights = None
            node = nodes[i]
            held = self.viewed.get(i)  # its camera, a turned child's, folded back
            camera = node.get("camera") if held is None else held
            camera = cameras[camera] if isinstance(camera, int) and 0 <= camera < len(cameras) else None
            # What else the node states is the node's: under a camera's own turn
            # (``_model``) its children would be turned too. A folded one takes none.
            alone = camera is not None and (
                held is not None or node.get("mesh") is None and i not in has_children | self.joints
            )
            light, turned = None, held is None
            if i in self.lit:
                light, turned = self._light_of(self.lit[i][0], name), self.lit[i][1]
            stated = {
                "visible": self._extension(node, "KHR_node_visibility").get("visible") is not False,
                "user": self._user(node) if self.carry_records else None,
            }
            if i in self.node_geometry:
                kind = "Mesh"
            elif i in self.joints:
                kind = "LimbNode"
            elif i in self.lod_groups:
                kind, heights = "LodGroup", self.lod_groups[i]
            elif alone:
                kind = "Camera"
            elif light is not None and camera is None and not (turned and i in has_children):
                kind = "Light"  # as a camera: a light's turn would turn the node's children
            else:
                kind = "Null"
            parent = self.parent.get(i)
            parent_id = 0 if parent is None else self._transform_model(parent)
            if i in self.skinned_nodes:
                # glTF ignores a skinned mesh node's own transform: the joints
                # place every vertex. It lands at the root, at identity.
                identity = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
                model_id = self._model(name, kind, 0, *identity, **stated)
            else:
                model_id = self._model(
                    name, kind, parent_id, *self._rest(i), heights=heights, camera=camera, light=light, turned=turned, **stated
                )
            self.model_ids[i] = model_id
            if kind == "Mesh":
                geo = self.geometries[self.node_geometry[i]]
                self._link(geo["id"], model_id)
                for slot in geo["slots"]:
                    self._link(self.material_ids[slot], model_id)
                    entry = by_material.get(self.material_names[slot])
                    if entry is not None and name not in entry.setdefault("objects", []):
                        entry["objects"].append(name)
            if i in self.skinned_nodes and i in has_children:
                # Its children still inherit that transform: a Null pivot in
                # its place carries it (and its animation), and they link to it.
                pivot = _unique(f"{name}_pivot", taken)
                self.pivot_ids[i] = self._model(
                    pivot, "Null", parent_id, *self._rest(i)
                )
            identity = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
            if camera is not None and not alone:
                holder = self._transform_model(i) or model_id
                self._model(_unique(f"{name}_camera", taken), "Camera", holder, *identity, camera=camera)
            if light is not None and kind != "Light":
                holder = self._transform_model(i) or model_id
                child = _unique(f"{name}{_Lights.CHILD_SUFFIX}", taken)
                self._model(
                    child, "Light", holder, *identity, light=light, turned=turned
                )

    @staticmethod
    def _extension(node: dict, name: str) -> dict:
        """What *node* states through the extension *name*; ``{}`` for nothing."""
        stated = (node.get("extensions") or {}).get(name)
        return stated if isinstance(stated, dict) else {}

    @staticmethod
    def _user(node: dict) -> Dict[str, Any]:
        """*node*'s ``extras`` an FBX user property holds: a text, a number, a switch."""
        extras = node.get("extras")
        extras = extras if isinstance(extras, dict) else {}
        return {str(k): v for k, v in extras.items() if isinstance(v, (str, bool, int, float))}

    # ------------------------------------------------------------ skins
    def _skins(self) -> None:
        skins = self.gltf.get("skins") or []
        pose_nodes: Dict[int, List[float]] = {}
        unit = [_UNIT if i in (12, 13, 14) else 1.0 for i in range(16)]
        for key, geo in self.geometries.items():
            if geo["skin"] is None:
                continue
            skin = skins[geo["skin"]]
            joints = skin.get("joints") or []
            ibms = (
                self.doc.accessor(skin["inverseBindMatrices"])
                if skin.get("inverseBindMatrices") is not None
                else [tuple(_identity())] * len(joints)
            )
            skin_id = self._id()
            deformer = self._object(
                FbxNode(
                    "Deformer",
                    FbxWriter.i64(skin_id),
                    f"{geo['label']}\x00\x01Deformer",
                    "Skin",
                ),
                "Deformer",
            )
            deformer.add("Version", 101)
            deformer.add("Link_DeformAcuracy", 50.0)
            self._link(skin_id, geo["id"])
            for slot, joint in enumerate(joints):
                if joint not in self.model_ids:
                    continue
                ibm = [v * u for v, u in zip(ibms[slot], unit)]
                link = _mat_inverse(ibm)
                pose_nodes[self.model_ids[joint]] = link
                weights = geo["influences"].get(slot)
                if not weights:
                    continue
                cluster_id = self._id()
                cluster = self._object(
                    FbxNode(
                        "Deformer",
                        FbxWriter.i64(cluster_id),
                        f"{self.names[joint]}\x00\x01SubDeformer",
                        "Cluster",
                    ),
                    "Deformer",
                )
                cluster.add("Version", 100)
                cluster.add("UserData", "", "")
                cps = sorted(weights)
                cluster.add("Indexes", FbxWriter.array("i", cps))
                cluster.add("Weights", FbxWriter.array("d", [weights[c] for c in cps]))
                # Transform: the mesh in the joint's bind space (the mesh sits
                # at identity, so the inverse bind matrix itself). TransformLink:
                # the joint's bind-time world.
                cluster.add("Transform", FbxWriter.array("d", ibm))
                cluster.add("TransformLink", FbxWriter.array("d", link))
                self._link(cluster_id, skin_id)
                self._link(self.model_ids[joint], cluster_id)
            for i, node_key in self.node_geometry.items():
                if node_key == key:
                    pose_nodes[self.model_ids[i]] = _identity()
        if not pose_nodes:
            return
        pose_id = self._id()
        pose = self._object(
            FbxNode("Pose", FbxWriter.i64(pose_id), "BindPose\x00\x01Pose", "BindPose"),
            "Pose",
        )
        pose.add("Type", "BindPose")
        pose.add("Version", 100)
        pose.add("NbPoseNodes", len(pose_nodes))
        for model_id, matrix in pose_nodes.items():
            entry = pose.add("PoseNode")
            entry.add("Node", FbxWriter.i64(model_id))
            entry.add("Matrix", FbxWriter.array("d", matrix))

    # ------------------------------------------------------------ animation
    @staticmethod
    def _infer_fps(times: Sequence[float]) -> Optional[float]:
        """The frame rate the key spacing was baked at, when it is a standard one."""
        deltas = sorted(b - a for a, b in zip(times, times[1:]) if b - a > 1e-6)
        if not deltas:
            return None
        rate = 1.0 / deltas[len(deltas) // 2]
        best = min(_STANDARD_RATES, key=lambda r: abs(r - rate))
        return float(best) if abs(best - rate) <= best * 0.005 else None

    @staticmethod
    def _sample(times, values, interp: str, path: str, t: float) -> List[float]:
        """Evaluate one sampler at *t* (per the glTF spec, clamped at the ends)."""
        n = len(times)
        cubic = interp == "CUBICSPLINE"

        def value(k):
            return list(values[3 * k + 1] if cubic else values[k])

        if t <= times[0]:
            return value(0)
        if t >= times[-1]:
            return value(n - 1)
        k = bisect.bisect_right(times, t) - 1
        t0, t1 = times[k], times[k + 1]
        span = t1 - t0
        u = (t - t0) / span if span > 0 else 0.0
        if interp == "STEP":
            return value(k)
        if cubic:
            v0, b0 = values[3 * k + 1], values[3 * k + 2]
            a1, v1 = values[3 * (k + 1)], values[3 * (k + 1) + 1]
            u2, u3 = u * u, u * u * u
            h = (2 * u3 - 3 * u2 + 1, u3 - 2 * u2 + u, -2 * u3 + 3 * u2, u3 - u2)
            out = [
                h[0] * p0 + h[1] * span * m0 + h[2] * p1 + h[3] * span * m1
                for p0, m0, p1, m1 in zip(v0, b0, v1, a1)
            ]
            if path == "rotation":
                out = list(Quaternion.normalize(out))
            return out
        if path == "rotation":
            return list(Quaternion.slerp(value(k), value(k + 1), u))
        return [x + (y - x) * u for x, y in zip(value(k), value(k + 1))]

    def _keys(self, path, times, values, interp, fps):
        """``(seconds, xyz values, constant)`` for one channel, FBX-ready."""
        step = 1.0 / fps
        gaps = [b - a for a, b in zip(times, times[1:])]
        resample = interp == "CUBICSPLINE" or (
            path == "rotation"
            and interp == "LINEAR"
            and gaps
            and max(gaps) > step * 1.01
        )
        if resample:
            first, last = times[0], times[-1]
            count = int(math.floor((last - first) / step + 1e-6))
            key_times = [first + i * step for i in range(count + 1)]
            if last - key_times[-1] > 1e-6:
                key_times.append(last)
            samples = [self._sample(times, values, interp, path, t) for t in key_times]
        else:
            key_times = list(times)
            samples = [list(values[k]) for k in range(len(times))]
        if path == "translation":
            out = [tuple(v * _UNIT for v in s) for s in samples]
        elif path == "rotation":
            out, prev = [], None
            for q in samples:
                e = Quaternion.matrix_euler(
                    "xyz", Quaternion.to_matrix(Quaternion.normalize(q))
                )
                e = Quaternion.euler_near(
                    "xyz", e, prev if prev is not None else (0.0, 0.0, 0.0)
                )
                out.append(e)
                prev = e
        else:
            out = [tuple(s) for s in samples]
        return key_times, out, interp == "STEP"

    def _clip_tracks(self, anim: dict):
        """*anim*'s channels as FBX holds them: ``({(model id, path): (times,
        values, interpolation)}, {geometry key: the same of its weights}, {node:
        the same of when ``KHR_node_visibility`` shows it}, every key time)``,
        *path* ``translation`` / ``rotation`` / ``scale``. Keyed by the model each channel drives: a skinned mesh node's
        pivot, and none for a skinned node without one (its transform moves
        nothing)."""
        samplers = anim.get("samplers") or []

        def read(channel: dict):
            sampler = samplers[channel["sampler"]]
            times = [t[0] for t in self.doc.accessor(sampler["input"])]
            return times, self.doc.accessor(sampler["output"]), sampler.get("interpolation", "LINEAR")

        times_seen: set = set()
        shown: Dict[int, Tuple[List[float], list, str]] = {}
        transforms: List[Tuple[int, str, Tuple[List[float], list, str]]] = []
        tracks: Dict[Tuple[int, str], Tuple[List[float], list, str]] = {}
        weights: Dict[_GeometryKey, Tuple[List[float], list, str]] = {}
        for channel in anim.get("channels") or []:
            target = channel.get("target") or {}
            node, path = target.get("node"), target.get("path")
            if path == "pointer":
                pointer = str(self._extension(target, "KHR_animation_pointer").get("pointer") or "?")
                switch = GlbEdit.shown_node(target)
                if switch in self.model_ids:
                    track = read(channel)
                    if track[0]:
                        shown[switch] = track
                        times_seen.update(track[0])
                elif switch is None and (not self._played_by_record() or pointer.startswith("/extensions/KHR_lights_punctual/")):
                    # A material's or a light's property: no curve is written for
                    # it, and no record plays a light's.
                    self._skip("animated properties (KHR_animation_pointer)", pointer)
                continue
            if node not in self.model_ids or path not in ("translation", "rotation", "scale", "weights"):
                continue
            track = read(channel)
            if not track[0]:
                continue
            times_seen.update(track[0])
            if path != "weights":
                transforms.append((node, path, track))
            elif self.geometries.get(self.node_geometry.get(node), {}).get("shapes"):
                weights[self.node_geometry[node]] = track
        for node, path, track in transforms:
            if path == "scale" and GlbEdit.is_presence_gate(self.gltf["nodes"][node], track, shown.get(node)):
                continue
            model_id = self._transform_model(node)
            if model_id is not None:
                tracks[(model_id, path)] = track
        return tracks, weights, shown, sorted(times_seen)

    def _played_by_record(self) -> bool:
        """Whether the FBX carries the record a material's animated values were
        written from (``render_effects``), which its readers play."""
        from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords

        record = self.held.get(SceneRecords.VISIBILITY.key)
        return isinstance(record, dict) and bool(record.get("curves"))

    def _curves(self, layer_id: int, owner: int, prop: str, short: str, labels, times, rows, constant: bool) -> int:
        """Key *owner*'s *prop* in the layer: a curve per component of *labels*,
        *rows* the values at each of *times* (seconds). Returns the key count."""
        ticks = [round(t * FBX_TICKS_PER_SECOND) for t in times]
        curve_node_id = self._id()
        curve_node = self._object(
            FbxNode("AnimationCurveNode", FbxWriter.i64(curve_node_id), f"{short}\x00\x01AnimCurveNode", ""),
            "AnimationCurveNode",
        )
        props = curve_node.add("Properties70")
        for axis, label in enumerate(labels):
            props.p(label, "Number", "", "A", float(rows[0][axis]))
        self._link(curve_node_id, layer_id)
        self._link(curve_node_id, owner, prop)
        for axis, label in enumerate(labels):
            curve_id = self._id()
            curve = self._object(
                FbxNode("AnimationCurve", FbxWriter.i64(curve_id), "\x00\x01AnimCurve", ""), "AnimationCurve"
            )
            curve.add("Default", float(rows[0][axis]))
            curve.add("KeyVer", 4009)
            curve.add("KeyTime", FbxWriter.array("l", ticks))
            curve.add("KeyValueFloat", FbxWriter.array("f", [row[axis] for row in rows]))
            curve.add("KeyAttrFlags", FbxWriter.array("i", [_KEY_CONSTANT if constant else _KEY_LINEAR]))
            curve.add("KeyAttrDataFloat", FbxWriter.array("f", _KEY_DATA))
            curve.add("KeyAttrRefCount", FbxWriter.array("i", [len(ticks)]))
            self._link(curve_id, curve_node_id, label)
        return len(ticks)

    def _stack(self, take: str, start: float, stop: float) -> int:
        """The take's ``AnimationStack`` and its one layer, whose id it returns."""
        stack_id, layer_id = self._id(), self._id()
        stack = self._object(
            FbxNode("AnimationStack", FbxWriter.i64(stack_id), f"{take}\x00\x01AnimStack", ""), "AnimationStack"
        )
        props = stack.add("Properties70")
        for key, seconds in (
            ("LocalStart", start),
            ("ReferenceStart", start),
            ("LocalStop", stop),
            ("ReferenceStop", stop),
        ):
            props.p(key, "KTime", "Time", "", FbxWriter.i64(round(seconds * FBX_TICKS_PER_SECOND)))
        self._object(
            FbxNode("AnimationLayer", FbxWriter.i64(layer_id), "BaseLayer\x00\x01AnimLayer", ""), "AnimationLayer"
        )
        self._link(layer_id, stack_id)
        return layer_id

    def _clock(self, clips) -> float:
        """The file's frame rate: the one asked for, the ``animation`` record's,
        else the one the first clip's key spacing names."""
        from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords

        if self.fps:
            return self.fps
        record = self.held.get(SceneRecords.SHOTS.key)
        stated = record.get("fps") if isinstance(record, dict) else None
        if isinstance(stated, (int, float)) and stated > 0:
            return float(stated)
        for _anim, (_tracks, _weights, _shown, times) in clips:
            found = self._infer_fps(times)
            if found:
                return found
        logger.info("gltf_to_fbx: key spacing names no frame rate; using %g fps.", _DEFAULT_FPS)
        return _DEFAULT_FPS

    def _animation(self) -> None:
        """Each animation as a take."""
        clips = [(anim, self._clip_tracks(anim)) for anim in self.gltf.get("animations") or []]
        clips = [(anim, clip) for anim, clip in clips if clip[3]]
        if not clips:
            return
        fps = self._clock(clips)
        axes = ("d|X", "d|Y", "d|Z")
        properties = {
            "translation": ("Lcl Translation", "T"),
            "rotation": ("Lcl Rotation", "R"),
            "scale": ("Lcl Scaling", "S"),
        }
        taken: set = set()
        keys = 0
        for anim, (tracks, weights, shown, times) in clips:
            take = _unique(self._label(anim.get("name"), "Take_001", set()), taken)
            # A record counts from its clip's start, where a take of it begins.
            start, stop = (0.0 if self.carry_records else times[0]), times[-1]
            layer_id = self._stack(take, start, stop)
            for (model_id, path), track in sorted(tracks.items(), key=lambda item: list(properties).index(item[0][1])):
                key_times, rows, constant = self._keys(path, *track, fps)
                keys += self._curves(layer_id, model_id, *properties[path], axes, key_times, rows, constant)
            for geometry, (key_times, values, interp) in weights.items():
                channels = self.geometries[geometry]["shapes"]
                rows = self._weights(len(channels), values)
                key_times, rows, constant = self._keys("weights", key_times, rows, interp, fps)
                for k, channel_id in enumerate(channels):
                    column = [(100.0 * row[k],) for row in rows]
                    keys += self._curves(
                        layer_id, channel_id, "DeformPercent", "DeformPercent", ("d|DeformPercent",),
                        key_times, column, constant,
                    )
            for node, (key_times, flags, _held) in shown.items():
                for model_id in {self.model_ids[node], self._transform_model(node) or self.model_ids[node]}:
                    keys += self._curves(
                        layer_id, model_id, "Visibility", "Visibility", ("d|Visibility",),
                        key_times, [(1.0 if v[0] else 0.0,) for v in flags], True,
                    )
            self.takes.append((take, start, stop))
        self.fps = fps
        # A host takes one onto its timeline: the first, the file's current one.
        take, start, stop = self.takes[0]
        frames = (int(round(start * fps)), int(round(stop * fps)))
        self.scene_section = {
            "fps": fps,
            "frame_start": frames[0],
            "frame_end": frames[1],
            "anim_start": frames[0],
            "anim_end": frames[1],
            "frame_current": frames[0],
        }
        self.report.update(animation=take, takes=[name for name, _s, _e in self.takes], fps=fps, keys=keys)

    @staticmethod
    def _weights(count: int, values: Sequence[Tuple[float, ...]]) -> List[Tuple[float, ...]]:
        """A ``weights`` sampler's scalars as a row per element, *count* each."""
        flat = [v[0] for v in values]
        return [tuple(flat[i : i + count]) for i in range(0, len(flat) - count + 1, count)]

    # ------------------------------------------------------------ document
    def records(self, creator: str) -> List[FbxNode]:
        """The whole FBX document, header to takes."""
        fps = self.fps or _DEFAULT_FPS
        current, start, stop = self.takes[0] if self.takes else ("", 0.0, 1.0)
        settings = FbxNode("GlobalSettings")
        settings.add("Version", 1000)
        p = settings.add("Properties70")
        for key, value in (
            ("UpAxis", 1),
            ("UpAxisSign", 1),
            ("FrontAxis", 2),
            ("FrontAxisSign", 1),
            ("CoordAxis", 0),
            ("CoordAxisSign", 1),
            ("OriginalUpAxis", 1),
            ("OriginalUpAxisSign", 1),
        ):
            p.p(key, "int", "Integer", "", value)
        p.p("UnitScaleFactor", "double", "Number", "", 1.0)
        p.p("OriginalUnitScaleFactor", "double", "Number", "", 1.0)
        p.p("AmbientColor", "ColorRGB", "Color", "", 0.0, 0.0, 0.0)
        p.p("DefaultCamera", "KString", "", "", "Producer Perspective")
        mode = next(
            (m for rate, m in _TIME_MODES.items() if abs(rate - fps) < 1e-3),
            _TIME_MODE_CUSTOM,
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
            "Document", FbxWriter.i64(self._id()), "Scene", "Scene"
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

    def finish(self, dst: str) -> None:
        """The written FBX at *dst* as a delivery: a clip for each take, its
        records' files and its materials' maps embedded, and the passes every
        FBX deliverable takes."""
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        FbxMedia.hold_takes(dst, logger=logger)
        with TempArtifacts.scoped("gltf_to_fbx") as scratch:
            MeshConvert.finish_fbx_deliverable(
                dst,
                search_dirs=[self.texture_dir],  # a map no material slot of an FBX wires
                files=self.write_record_files(scratch.dir_path()),
                logger=logger,
            )

    def manifest(self):
        """The :class:`~pythontk.HandoffManifest` the consumer replays."""
        from pythontk.core_utils.handoff.manifest import HandoffManifest

        groups: Dict[_GeometryKey, List[str]] = {}
        for i, key in self.node_geometry.items():
            groups.setdefault(key, []).append(self.names[i])
        instances = sorted(sorted(g) for g in groups.values() if len(g) > 1)
        sections: Dict[str, Any] = {
            HandoffManifest.VERSION_KEY: HandoffManifest.VERSION,
            HandoffManifest.FORMAT_KEY: HandoffManifest.FORMAT_NAMES,
            HandoffManifest.MATERIALS: self.manifest_materials,
            HandoffManifest.SCENE_MATERIALS: [
                self.material_names[i] for i in self.material_ids
            ],
            HandoffManifest.EMPTIES: self.empties,
        }
        if self.scene_section:
            # Only an animated file has a clock; a static one leaves the host's.
            sections[HandoffManifest.SCENE] = self.scene_section
        if instances:
            sections[HandoffManifest.INSTANCES] = instances
        return HandoffManifest.build(**sections)

    @classmethod
    def gltf_to_fbx(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        texture_dir: Optional[str] = None,
        include_animation: bool = True,
        fps: Optional[float] = None,
        manifest: Optional[bool] = None,
        overwrite: bool = False,
        report: Optional[Dict[str, Any]] = None,
        records: bool = False,
    ) -> str:
        src = os.path.abspath(os.path.expanduser(os.path.expandvars(str(src))))
        if not os.path.isfile(src):
            raise FileNotFoundError(f"glTF not found: {src}")
        if os.path.splitext(src)[1].lower() not in GLTF_EXTENSIONS:
            raise ValueError(
                f"Not a glTF container: {src} (expected {GLTF_EXTENSIONS})"
            )
        dst = os.path.abspath(str(dst)) if dst else os.path.splitext(src)[0] + ".fbx"
        if not dst.lower().endswith(".fbx"):
            dst += ".fbx"
        if os.path.exists(dst) and not overwrite:
            raise FileExistsError(f"Destination exists (pass overwrite=True): {dst}")
        texture_dir = os.path.abspath(
            texture_dir or os.path.splitext(dst)[0] + "_textures"
        )

        build = cls(
            _GltfDocument(src),
            texture_dir=texture_dir,
            include_animation=include_animation,
            fps=fps,
            carry_records=records,
        )
        build.build()
        from pythontk import __version__

        FbxWriter.write(dst, build.records(f"pythontk {__version__} gltf_to_fbx"))
        if build.held:
            build.finish(dst)
        if manifest or (manifest is None and not records):
            build.manifest().write(dst)
        logger.info(
            "gltf_to_fbx: %s -> %s (%d node(s), %d mesh(es), %d material(s), "
            "%d texture(s)%s).",
            os.path.basename(src),
            os.path.basename(dst),
            build.report.get("nodes", 0),
            build.report.get("meshes", 0),
            build.report.get("materials", 0),
            build.report.get("textures", 0),
            f", {build.report['keys']} key(s) at {build.report['fps']:g} fps"
            if build.report.get("keys")
            else "",
        )
        if report is not None:
            report.update(build.report)
        return dst

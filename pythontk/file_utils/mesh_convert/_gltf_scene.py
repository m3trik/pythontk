# !/usr/bin/python
# coding=utf-8
"""What a glTF says of its scene, in the terms a DCC's file states one (:class:`GltfScene`).

Each writer of such a file reads it here: :mod:`._gltf2fbx` and :mod:`._gltf2ma`. It is read once and whole: the nodes in
order, with the names the file gives them; each mesh's points welded back
together (glTF splits a vertex wherever an attribute differs; the source mesh did
not), its faces, normals, UV sets, colors, skin and morph targets; its materials,
their images written as files a host reads; its lights and cameras, on the nodes that
hold them; and its clips, each channel as keys.

Lengths are centimeters, angles degrees (Euler, XYZ), UVs counted from the bottom
left; the axes are glTF's own (right-handed, Y up).

Not carried, and reported by name (:attr:`GltfScene.skipped`): a light's range,
an animated property of a material or a light, and point / line primitives. A file that
requires a geometry-compression extension (Draco, meshopt) is refused: decoding those
needs a native decoder.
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
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple
from urllib.parse import unquote

from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.core_utils.engines.textures.uv_placement import UvPlacement
from pythontk.file_utils.lod_chain import LodChain
from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.mesh_convert._lights import _Lights
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit
from pythontk.file_utils.mesh_convert.glb.lods import GlbLods
from pythontk.math_utils.quaternion import Quaternion

logger = logging.getLogger(__name__)

#: The containers read.
GLTF_EXTENSIONS = (".glb", ".gltf")

#: Required extensions whose payload this converter cannot decode: the geometry
#: itself is compressed, so there is nothing to convert without a native decoder.
GLTF_UNDECODABLE_EXTENSIONS = frozenset(
    {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}
)

#: Extensions read here, or said where they are not (a texture's transform:
#: ``MaterialFamilies.gltf_props``).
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

#: glTF's meters, in centimeters.
_UNIT = 100.0

#: The film a camera's lens is stated on, millimeters high: glTF names an angle
#: and no film, a host both.
_FILM_HEIGHT = 24.0

#: What a morph target that moves nothing moves a point by.
_ZERO = (0.0, 0.0, 0.0)

#: The mesh, the skin it is bound to, and the node that weighs its targets itself.
_GeometryKey = Tuple[int, Optional[int], Optional[int]]


#: The frame rates an animation's key spacing is snapped to (see ``_infer_fps``).
_STANDARD_RATES = (12, 15, 23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 72, 96, 120)
#: Used when the keys reveal no rate: what a DCC's new scene runs at.
_DEFAULT_FPS = 24.0

# Map-type filename suffixes by the role sets an image feeds: a texture is known by
# its name wherever a folder of them is read (``MapRegistry``).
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


class _Gltf:
    """What the glTF readers and writers share: a map's name, a UV set's, a node's,
    the frame rate a file means, and the matrix math of glTF's flat 16 floats
    (column-major, column vectors: element (row r, col c) at ``m[c * 4 + r]``,
    translation at 12..14 -- the layout an FBX stores and ``MaMatrix`` reads too).
    """

    @staticmethod
    def map_suffix(roles) -> Optional[str]:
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

    @staticmethod
    def uv_set(index: int) -> str:
        """What a mesh's UV set is called, which the file only numbers (``TEXCOORD_n``)."""
        return f"map{index + 1}"

    @staticmethod
    def safe_name(name: str, fallback: str) -> str:
        """*name* as a node name every importer holds verbatim: each character
        outside ``[A-Za-z0-9_]`` folded to ``_``, a leading digit prefixed with
        ``_``."""
        from pythontk.str_utils._str_utils import StrUtils

        safe = StrUtils.to_legal_name(str(name or "")) or fallback
        return ("_" + safe) if safe[:1].isdigit() else safe

    @staticmethod
    def unique(name: str, taken: set) -> str:
        """*name*, or ``name_001``... -- the first spelling *taken* lacks (added)."""
        unique, n = name, 1
        while unique in taken:
            unique, n = f"{name}_{n:03d}", n + 1
        taken.add(unique)
        return unique

    @staticmethod
    def mul(a: Sequence[float], b: Sequence[float]) -> List[float]:
        """``a @ b`` as glTF composes (column vectors: *b* applies first): ``MaMatrix``'s
        product of the same flat floats, taken the other way round."""
        return MaMatrix.mul(b, a)

    @staticmethod
    def inverse(m: Sequence[float]) -> List[float]:
        """The inverse (identity for a singular matrix): ``MaMatrix``'s, the layout being one."""
        return MaMatrix.inverse(m)

    @staticmethod
    def exact_rate(fps: float) -> float:
        """The rate *fps* stands for: 29.97 is said of 30000/1001, as each of film's and TV's is."""
        film = round(fps * 1.001) * 1000 / 1001
        return film if abs(film - fps) < 1e-3 else float(fps)

    @staticmethod
    def trs_matrix(t, q, s) -> List[float]:
        rot = Quaternion.to_matrix(Quaternion.normalize(q))
        m = list(MaMatrix.IDENTITY)
        for c in range(3):
            for r in range(3):
                m[c * 4 + r] = rot[r][c] * s[c]
        m[12], m[13], m[14] = t
        return m

    @staticmethod
    def decompose(m: Sequence[float]):
        """``(translation, rotation rows, scale)`` of affine matrix *m*:
        ``Quaternion.decompose``'s of one transform, without numpy, which this
        module runs without."""
        cols = [m[c * 4 : c * 4 + 3] for c in range(3)]
        scale = [math.sqrt(sum(v * v for v in col)) for col in cols]
        if not all(scale):  # flat along an axis, which turns with the others; flat along two, as it stands
            lost = [c for c in range(3) if not scale[c]]
            for c in lost:
                a, b = cols[(c + 1) % 3], cols[(c + 2) % 3]
                across = [a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3] for k in range(3)]
                size = math.sqrt(sum(v * v for v in across)) if len(lost) == 1 else 0.0
                cols[c] = [v / size for v in across] if size else [float(k == c) for k in range(3)]
            rot = [[cols[c][r] / (scale[c] or 1.0) for c in range(3)] for r in range(3)]
            return list(m[12:15]), rot, scale
        det = (
            cols[0][0] * (cols[1][1] * cols[2][2] - cols[2][1] * cols[1][2])
            - cols[1][0] * (cols[0][1] * cols[2][2] - cols[2][1] * cols[0][2])
            + cols[2][0] * (cols[0][1] * cols[1][2] - cols[1][1] * cols[0][2])
        )
        if det < 0:
            scale[0] = -scale[0]
        rot = [[cols[c][r] / scale[c] for c in range(3)] for r in range(3)]
        return list(m[12:15]), rot, scale


class GltfDocument(object):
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

    @staticmethod
    def paths(src: str, dst: Optional[str], ext: str, texture_dir: Optional[str], overwrite: bool) -> Tuple[str, str, str]:
        """``(the glTF at *src*, the *ext* file written of it, where its images go)``: beside
        *src* where no *dst* is named, the images beside that.

        Raises:
            FileNotFoundError: *src* does not exist.
            FileExistsError: *dst* exists and *overwrite* is False.
            ValueError: *src* is not a glTF container.
        """
        src = os.path.abspath(os.path.expanduser(os.path.expandvars(str(src))))
        if not os.path.isfile(src):
            raise FileNotFoundError(f"glTF not found: {src}")
        if os.path.splitext(src)[1].lower() not in GLTF_EXTENSIONS:
            raise ValueError(f"Not a glTF container: {src} (expected {GLTF_EXTENSIONS})")
        dst = os.path.abspath(str(dst)) if dst else os.path.splitext(src)[0] + ext
        if not dst.lower().endswith(ext):
            dst += ext
        if os.path.exists(dst) and not overwrite:
            raise FileExistsError(f"Destination exists (pass overwrite=True): {dst}")
        return src, dst, os.path.abspath(texture_dir or os.path.splitext(dst)[0] + "_textures")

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


@dataclass
class GltfMesh:
    """One mesh as a host holds it: triangles over welded points."""

    label: str
    points: Any  #: x, y, z of each, centimeters.
    corners: Any  #: The point at each corner, three a face.
    normals: Any  #: x, y, z at each corner.
    #: Each UV set and each color set: ``(its values, the one at each corner)``.
    uvs: List[Tuple[Any, Any]]
    colors: List[Tuple[Any, Any]]
    slots: List[Optional[int]]  #: The materials it wears; empty where it names none.
    faces: Any  #: The slot of each face.
    skin: Optional[int]
    influences: Dict[int, Dict[int, float]]  #: ``{joint's place in the skin: {point: weight}}``.
    #: Each morph target: ``(name, its weight at rest, {point: (what moves it, meters, what turns its normal)})``.
    targets: List[Tuple[str, float, Dict[int, Tuple[Any, Any]]]]


@dataclass(eq=False)
class GltfPlace:
    """One object of the scene: a node of the file, or what stands beside one for it."""

    name: str
    kind: str  #: Mesh, LimbNode, Null, LodGroup, Camera or Light.
    parent: Optional["GltfPlace"]
    place: Tuple[Sequence[float], Sequence[float], Sequence[float]]  #: Centimeters, XYZ degrees, scale.
    mesh: Optional[_GeometryKey] = None
    heights: Optional[List[float]] = None  #: A LOD group's switch heights.
    user: Optional[Dict[str, Any]] = None  #: ``{name: value}`` a person gave it.
    visible: bool = True
    camera: Optional[dict] = None  #: The glTF's own.
    light: Optional[Dict[str, Any]] = None  #: ``_Lights.gltf_punctual``'s.
    #: Whether a camera or a light looks down the node's -Z, as glTF's do; else it is one
    #: a delivery's GLB held on a turned child, folded back: a camera then looks down
    #: the node's +X, a light down its -Y.
    turned: bool = True


class GltfTexture(NamedTuple):
    slot: str  #: ``base``, ``mr``, ``normal``, ``occlusion`` or ``emissive``.
    path: str


@dataclass
class GltfMaterial:
    index: Optional[int]  #: ``None``: a primitive that names none.
    name: str
    base: List[float]
    emissive: List[float]
    opacity: float
    textures: List[GltfTexture] = field(default_factory=list)
    entry: Optional[Dict[str, Any]] = None  #: ``MaterialReading.entry``; none of one the file does not state.


#: ``(key times in seconds, what each holds, how it runs between them)``.
_Track = Tuple[List[float], list, str]


class GltfClip(NamedTuple):
    name: str
    start: float
    stop: float
    places: List[Tuple[GltfPlace, str, _Track]]  #: By ``translation``, ``rotation``, ``scale``.
    weights: Dict[_GeometryKey, _Track]
    shown: Dict[int, _Track]  #: ``{node: when it shows}``.


class Lens(NamedTuple):
    """A glTF camera's angle as a lens on a film of its aspect."""

    ortho: bool
    aspect: float
    film: Tuple[float, float]  #: Inches.
    focal: float  #: Millimeters.
    angle: float  #: Across, degrees.
    near: float  #: Centimeters, as :attr:`far` and :attr:`width`.
    far: float
    width: float  #: Of an orthographic view.


class GltfScene:
    """A glTF's scene, read by :meth:`read`.

    Example:
        >>> scene = GltfScene(GltfDocument("robot.glb"), texture_dir="robot_textures")
        >>> scene.read()
        >>> [place.name for place in scene.places]
    """

    def __init__(
        self,
        doc: GltfDocument,
        *,
        texture_dir: str,
        include_animation: bool = True,
        fps: Optional[float] = None,
        delivery: bool = False,
        turns: bool = False,
        up_axis: str = "y",
        rates: Sequence[float] = (),
    ):
        """
        Parameters:
            doc: The file.
            texture_dir: Where its images are written, each named for the map type
                it feeds.
            include_animation: Read its clips.
            fps: The rate keys are resampled at where they must be, and the scene's
                clock; ``None`` reads it off the file.
            delivery: Read it as the delivery it is, by the names its records call
                things, with those records (:attr:`held`).
            turns: The writer's host turns what a node holds with the node's own camera or
                light, so one is folded back onto its node only where that holds nothing else.
            up_axis: The host's up axis: what stands at the root is turned to it.
            rates: The frame rates the writer's host has; a clock of another is given as
                24, its keys where they were.
        """
        self.doc, self.gltf = doc, doc.gltf
        self.texture_dir, self.include_animation = texture_dir, include_animation
        self.fps, self.delivery, self.turns, self.rates = fps, delivery, turns, rates
        #: What turns glTF's Y up to the host's (a quaternion), where it is another.
        self.turn = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)) if up_axis == "z" else None
        self.image_files: Dict[int, Optional[str]] = {}
        #: What is not carried: ``{what: the names}``.
        self.skipped: Dict[str, List[str]] = {}
        self.report: Dict[str, Any] = {}
        #: An animated file's clock (``EnvUtils.scene_settings``).
        self.clock: Optional[Dict[str, Any]] = None
        #: The records of a *delivery*, and its note.
        self.held: Dict[str, Any] = {}
        self.places: List[GltfPlace] = []
        self.clips: List[GltfClip] = []

    # ------------------------------------------------------------ bookkeeping
    def _skip(self, what: str, name: str) -> None:
        names = self.skipped.setdefault(what, [])
        if name not in names:
            names.append(name)

    def _called(self, node: int) -> str:
        """What the file calls *node*, to say it by."""
        nodes = self.gltf.get("nodes") or []
        return str((nodes[node].get("name") if 0 <= node < len(nodes) else None) or f"node {node}")

    def _label(self, name: Optional[str], fallback: str, taken: set) -> str:
        """*name* as its object is named: the glTF's own, which its records
        name it by, in a delivery; else one every host holds verbatim and no
        other object has."""
        if self.delivery:
            return str(name or fallback)
        return _Gltf.unique(_Gltf.safe_name(name, fallback), taken)

    # ------------------------------------------------------------ the run
    def read(self) -> "GltfScene":
        """Read the whole scene, write its images, and return it."""
        self._check_extensions()
        # MSFT_lod's levels sit out of the node tree; a host holds them as nodes.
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

        # A host's blend shapes are its mesh's: a node that weighs the targets
        # itself, at rest or in a clip, wears a mesh of its own.
        weighing = {i for i in self.order if nodes[i].get("weights")}
        if self.include_animation:
            weighing |= {
                (channel.get("target") or {}).get("node")
                for anim in self.gltf.get("animations") or []
                for channel in anim.get("channels") or []
                if (channel.get("target") or {}).get("path") == "weights"
            }
        self.geometries: Dict[_GeometryKey, GltfMesh] = {}
        self.node_geometry: Dict[int, _GeometryKey] = {}
        for i in self.order:
            node = nodes[i]
            if node.get("mesh") is None:
                continue
            key = (node["mesh"], node.get("skin"), i if i in weighing else None)
            if key not in self.geometries:
                self.geometries[key] = self._mesh(
                    key[0], key[1], label=self.names[i], weights=node.get("weights")
                )
            if self.geometries[key] is not None:
                self.node_geometry[i] = key
        # Meshes that converted to nothing leave no geometry behind.
        self.geometries = {k: g for k, g in self.geometries.items() if g is not None}

        self._materials()
        self._place_all()
        for skin in {geometry.skin for geometry in self.geometries.values() if geometry.skin is not None}:
            for joint in self.gltf["skins"][skin].get("joints") or []:
                if joint not in self.place_of:
                    self._skip("skin joints outside the scene", self._called(joint))
        if self.delivery:
            self._records()
        if self.include_animation:
            self._clips()
        elif self.gltf.get("animations"):
            self._skip("animations (include_animation=False)", "all")
        for what, names in self.skipped.items():
            logger.warning("%s: %s not carried: %s", os.path.basename(self.doc.path), what, ", ".join(names[:12]))
        self.report.update(
            skins=sum(1 for g in self.geometries.values() if g.skin is not None),
            nodes=len(self.order),
            meshes=len(self.geometries),
            materials=len(self.materials),
            skipped={k: list(v) for k, v in self.skipped.items()},
            lod_groups=sum(1 for i in self.lod_groups if i in self.place_of),
        )
        return self

    def _lights_held(self, nodes: List[dict]) -> Dict[int, Tuple[dict, bool]]:
        """``{node: (what it states of its light, turned)}`` for each node of
        the scene a light is: its own light (``turned``: along its -Z); or, for a
        node holding no mesh, camera, joint or LOD group, the light a child
        placed it (``_Lights.placed``), unturned: it shines along its node's
        -Y, as the scene a delivery's GLB was converted from held it. That child
        is then no object of the scene (one a clip or a skin names stays one)."""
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
        camera is the node's own again, unturned, looking down the node's +X
        with its children and keys as the scene a delivery's GLB was converted
        from held them. That child is then no object of the scene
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
        scene's order: it is no object of its own."""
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
            if i in self.joints or i in self.lod_groups or self.turns and len(node.get("children") or ()) > 1:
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
        What it states no host's light has a place for (a range) is reported."""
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
                "(compressed geometry); it needs an importer that decodes them."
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
        """Nodes of the default scene (else the first: a host's file holds one,
        so a file's others are not converted), parents first, and each one's
        parent.
        The file's own records carrier (``SceneRecords.glb_carrier``) is no
        object of the scene: a delivery's is made of :attr:`held`, never a
        second. In a delivery neither is a converter's root
        (``SceneRecords.GLB_CONVERTER_ROOT``) that places nothing: it stands for
        the scene's own, and no record names a node under it."""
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
        if self.delivery:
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
        for index, scene in enumerate(scenes):
            if any(i not in seen and i != carrier for i in scene.get("nodes") or []) and not self.delivery:
                self._skip("other scenes", str(scene.get("name") or index))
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

    def _mesh(
        self,
        mesh_index: int,
        skin_index: Optional[int],
        label: str,
        weights: Optional[Sequence[float]] = None,
    ) -> Optional[GltfMesh]:
        """Mesh *mesh_index* bound to *skin_index*, its targets at *weights*
        (the mesh's own when ``None``); ``None`` where it draws no face."""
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

        def numbered(name: str) -> int:
            """How many of *name*'s sets the primitives hold, counted from 0."""
            count = 0
            while any(f"{name}_{count}" in a for a in attrs):
                count += 1
            return count

        uv_sets, color_sets = numbered("TEXCOORD"), numbered("COLOR")
        skinned = skin_index is not None and any("JOINTS_0" in a for a in attrs)

        welded: Dict[Any, int] = {}
        vertices = array("d")
        corners = array("i")
        normals = array("d")
        poly_slots = array("i")
        uvs = [(array("d"), {}, array("i")) for _ in range(uv_sets)]
        colors = [(array("d"), {}, array("i")) for _ in range(color_sets)]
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
            prim_colors = [
                doc.accessor(a[f"COLOR_{k}"]) if f"COLOR_{k}" in a else None
                for k in range(color_sets)
            ]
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
                corners.extend(c)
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
                        # glTF's V runs down the image, a host's up.
                        indexed(
                            table,
                            (source[i][0], 1.0 - source[i][1])
                            if source
                            else (0.0, 0.0),
                        )
                for table, source in zip(colors, prim_colors):
                    for i in tri:
                        rgba = tuple(source[i]) if source else (1.0, 1.0, 1.0)
                        indexed(table, rgba + (1.0,) * (4 - len(rgba)))
        if degenerate:
            logger.debug("%s: %d degenerate triangle(s) dropped", mesh_name, degenerate)
        if not corners:
            return None
        return GltfMesh(
            label=mesh_name,
            points=vertices,
            corners=corners,
            normals=normals,
            uvs=[(values, index) for values, _, index in uvs],
            colors=[(values, index) for values, _, index in colors],
            slots=slots if any(slot is not None for slot in slots) else [],
            faces=poly_slots,
            skin=skin_index if skinned else None,
            influences=influences,
            targets=self._targets(mesh, mesh_name, targets, weights),
        )

    @staticmethod
    def _targets(mesh: dict, label: str, targets, weights) -> List[Tuple[str, float, Dict[int, Tuple[Any, Any]]]]:
        """*targets*, each at its weight and named as the mesh names it
        (``extras.targetNames``, where every exporter writes them)."""
        extras = mesh.get("extras")
        names = extras.get("targetNames") if isinstance(extras, dict) else None
        names = names if isinstance(names, list) else []
        weights = list(weights or mesh.get("weights") or ())
        return [
            (
                str(names[k]) if k < len(names) and names[k] else f"{label}_target{k}",
                float(weights[k] if k < len(weights) else 0.0),
                moved,
            )
            for k, moved in enumerate(targets)
        ]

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

    @staticmethod
    def _placed(texture_ref: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """How the image of a texture reference lies on the UVs, as a map states it."""
        transform = (texture_ref.get("extensions") or {}).get("KHR_texture_transform") or {}
        index = transform.get("texCoord", texture_ref.get("texCoord")) or 0
        return UvPlacement.from_gltf(transform)._replace(uv_set=_Gltf.uv_set(index) if index else "").stated()

    def _materials(self) -> None:
        materials = self.gltf.get("materials") or []
        used = []
        for mesh in self.geometries.values():
            for slot in mesh.slots:
                if slot not in used:
                    used.append(slot)
        taken: set = set()
        self.material_names: Dict[Optional[int], str] = {}
        for index in used:
            label = materials[index].get("name") if index is not None else "default"
            # One record entry per material: two of one name are told apart.
            named = self._label(label, f"material{index}", set())
            self.material_names[index] = _Gltf.unique(named, taken)

        # Which images each material uses, and in which roles.
        refs: Dict[Optional[int], List[Tuple[str, int, set, Optional[Dict[str, Any]]]]] = {}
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
                refs.setdefault(index, []).append((slot, image, role_set, self._placed(ref)))
                roles.setdefault((self.material_names[index], image), set()).update(
                    role_set
                )
        # First claim names the file: one image is one file, whatever shares it.
        classified: Dict[int, str] = {}
        for (name, image), role_set in roles.items():
            suffix = _Gltf.map_suffix(role_set)
            if suffix and image not in classified:
                classified[image] = f"{name}_{suffix}"
        if self.delivery:
            # The record states each map's role: a file keeps its image's own name.
            images = self.gltf.get("images") or []
            for image in list(classified):
                entry = images[image] if 0 <= image < len(images) else {}
                if entry.get("name") or not str(entry.get("uri") or "data:").startswith("data:"):
                    del classified[image]
        files = self._write_images(
            sorted({image for entries in refs.values() for _, image, _, _ in entries}),
            classified,
        )

        self.image_files = files
        self.materials: List[GltfMaterial] = []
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
            blends = mat.get("alphaMode") == "BLEND"
            made = GltfMaterial(index, name, base, emissive, float(base[3]) if blends else 1.0)
            self.materials.append(made)
            if index is None:
                continue  # no material of the file's to state
            listed: List[str] = []
            maps: List[Dict[str, Any]] = []
            unread: List[str] = []
            for slot, image, _, placed in refs.get(index) or ():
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
                    if placed:
                        stated["uv"] = dict(placed)
                    maps.append(stated)
                made.textures.append(GltfTexture(slot, path))
            # The material's reading and what binds it; its objects are
            # added as they are placed (:meth:`_place_all`).
            props = MaterialFamilies.gltf_props(mat, notes=unread)
            reading = {"name": name, "family": "pbr", "props": props, "maps": maps}
            if unread:
                reading["unread"] = unread
            made.entry = MaterialReading.entry(reading, files=listed, shader_type="gltf_pbr")
        self.report["textures"] = sum(1 for p in files.values() if p)
        self.report["textures_missing"] = sum(1 for p in files.values() if not p)

    def _write_images(
        self, images: List[int], classified: Dict[int, str]
    ) -> Dict[int, Optional[str]]:
        """Write each image to the texture dir as a file the host reads.

        PNG and JPEG are copied as they are. KTX2 is decoded through
        KTX-Software's ``ktx``, every map at once (:meth:`Ktx2Encoder.decode_all`),
        and WebP through Pillow, else FFmpeg: a DCC reads neither container. Returns ``{image: path or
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
                stem = classified.get(image) or _Gltf.safe_name(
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

        Pillow where it imports, else FFmpeg (``VidUtils.resolve_ffmpeg``): a DCC's
        Python may ship no Pillow. The two decode identically (measured: a production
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

    # ------------------------------------------------------------ models
    def _rest(self, i: int) -> Tuple[List[float], Tuple[float, ...], List[float]]:
        """Node *i*'s local ``(translation (cm), XYZ Euler degrees, scale)``."""
        node = (self.gltf.get("nodes") or [])[i]
        if "matrix" in node:
            t, rot, s = _Gltf.decompose(node["matrix"])
        else:
            t = list(node.get("translation") or (0.0, 0.0, 0.0))
            rot = Quaternion.to_matrix(
                Quaternion.normalize(node.get("rotation") or Quaternion.IDENTITY)
            )
            s = list(node.get("scale") or (1.0, 1.0, 1.0))
        if self.turn and i not in self.parent:
            t, rot = self._turned(t), self._matrix(self.turn, rot)
        # The spelling nearest zero: (360, 90, 360) is (0, 90, 0).
        euler = Quaternion.euler_near(
            "xyz", Quaternion.matrix_euler("xyz", rot), (0.0, 0.0, 0.0)
        )
        return [v * _UNIT for v in t], euler, s

    def _turned(self, t: Sequence[float]) -> List[float]:
        rows = Quaternion.to_matrix(self.turn)
        return [sum(row[k] * t[k] for k in range(3)) for row in rows]

    @staticmethod
    def _matrix(turn: Sequence[float], rot: Sequence[Sequence[float]]) -> List[List[float]]:
        """*rot* (rotation rows), then *turn* (a quaternion)."""
        rows = Quaternion.to_matrix(turn)
        return [[sum(rows[r][k] * rot[k][c] for k in range(3)) for c in range(3)] for r in range(3)]

    def stands(self) -> List[float]:
        """Where a mesh its joints place stands: turned to the host's up axis (:func:`mat_mul`'s layout)."""
        return _Gltf.trs_matrix((0.0, 0.0, 0.0), self.turn or Quaternion.IDENTITY, (1.0, 1.0, 1.0))

    @staticmethod
    def lens(camera: dict) -> Lens:
        """The glTF *camera* as a lens on a film of its aspect: every host's reader
        derives the angle from the two."""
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
        return Lens(
            ortho,
            aspect,
            film,
            focal,
            across,
            near * _UNIT,
            # glTF's endless view: a file states a number.
            float(lens.get("zfar") or max(near, 0.1) * 1e5) * _UNIT,
            2.0 * abs(wide) * _UNIT if ortho else 0.0,
        )

    def moves(self, i: Optional[int]) -> Optional[GltfPlace]:
        """What carries node *i*'s own transform: a skinned mesh node's pivot
        (``None`` when it has none), else the node's own place."""
        if i in self.skinned:
            return self.pivots.get(i)
        return self.place_of.get(i)

    def _place_all(self) -> None:
        """Place each object, parents first.

        glTF places a skinned mesh's vertices by its joints alone, ignoring the mesh
        node's own transform, so that mesh stands at the root at identity. Its
        children still inherit the transform: a skinned node with children gets a
        ``<name>_pivot`` in its place, carrying the node's transform, and its
        animation, with the children under it."""
        nodes = self.gltf.get("nodes") or []
        self.place_of: Dict[int, GltfPlace] = {}
        self.pivots: Dict[int, GltfPlace] = {}
        self.skinned = {i for i, key in self.node_geometry.items() if self.geometries[key].skin is not None}
        still = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        has_children = set(self.parent.values())
        taken = set(self.names.values())
        worn = {made.name: made.entry for made in self.materials if made.entry is not None}
        cameras = self.gltf.get("cameras") or []
        # A host takes a module's carrier as a plain node: its records are not
        # those of the scene it lands in.
        carriers = set() if self.delivery else {
            i for i in self.order if SceneStoreBase.is_carrier(nodes[i].get("name"))
        }

        def place(*said, **more) -> GltfPlace:
            self.places.append(GltfPlace(*said, **more))
            return self.places[-1]

        for i in self.order:
            name = self.names[i]
            heights = None
            node = nodes[i]
            held = self.viewed.get(i)  # its camera, a turned child's, folded back
            camera = node.get("camera") if held is None else held
            camera = cameras[camera] if isinstance(camera, int) and 0 <= camera < len(cameras) else None
            # What else the node states is the node's: under a camera's own turn
            # its children would be turned too. A folded one takes none.
            alone = camera is not None and (
                held is not None or node.get("mesh") is None and i not in has_children | self.joints
            )
            light, turned = None, held is None
            if i in self.lit:
                light, turned = self._light_of(self.lit[i][0], name), self.lit[i][1]
            stated = {
                "visible": self._extension(node, "KHR_node_visibility").get("visible") is not False,
                "user": None if i in carriers else self._user(node),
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
            above = self.moves(self.parent.get(i)) if i in self.parent else None
            own = {"camera": camera if kind == "Camera" else None, "light": light if kind == "Light" else None, "turned": turned}
            if i in self.skinned:
                upright = (still[0], (90.0, 0.0, 0.0), still[2]) if self.turn else still
                made = place(name, kind, None, upright, self.node_geometry[i], **stated)
            else:
                made = place(name, kind, above, self._rest(i), self.node_geometry.get(i), heights, **own, **stated)
            self.place_of[i] = made
            if kind == "Mesh":
                for slot in self.geometries[made.mesh].slots:
                    entry = worn.get(self.material_names[slot])
                    if entry is not None and name not in entry.setdefault("objects", []):
                        entry["objects"].append(name)
            if i in self.skinned and i in has_children:
                self.pivots[i] = place(_Gltf.unique(f"{name}_pivot", taken), "Null", above, self._rest(i))
            if camera is not None and not alone:
                place(_Gltf.unique(f"{name}_camera", taken), "Camera", self.moves(i) or made, still, camera=camera)
            if light is not None and kind != "Light":
                child = _Gltf.unique(f"{name}{_Lights.CHILD_SUFFIX}", taken)
                place(child, "Light", self.moves(i) or made, still, light=light, turned=turned)

    @staticmethod
    def _extension(node: dict, name: str) -> dict:
        """What *node* states through the extension *name*; ``{}`` for nothing."""
        stated = (node.get("extensions") or {}).get(name)
        return stated if isinstance(stated, dict) else {}

    #: What a node's ``extras`` hold that is no one's property: a converter's notes, what its levels switch at.
    NOTES = frozenset({"fromFBX", "MSFT_screencoverage"})

    def _user(self, node: dict) -> Dict[str, Any]:
        """*node*'s ``extras`` a host's own attribute holds: a text, a number, a switch, three
        numbers. A host's integer holds 32 bits: a longer one is a double where that holds it
        exactly, else its digits."""
        extras, held = node.get("extras"), {}

        def number(value: Any) -> bool:
            return type(value) is int or isinstance(value, float) and math.isfinite(value)

        for key, value in extras.items() if isinstance(extras, dict) else ():
            if type(value) is int and not -(2**31) <= value < 2**31:
                value = float(value) if abs(value) <= 2**53 else str(value)
            if isinstance(value, (str, bool)) or number(value):
                held[str(key)] = value
            elif isinstance(value, list) and len(value) == 3 and all(map(number, value)):
                held[str(key)] = [float(v) for v in value]
            elif key not in self.NOTES:
                self._skip("custom properties", str(key))
        return held

    # ------------------------------------------------------------ skins
    def binds(self, skin: int) -> List[Tuple[int, Optional[GltfPlace], List[float]]]:
        """``(its place in the skin, the joint, where the mesh stands in it as bound)`` for
        each joint of *skin* the scene has: the inverse bind matrix, in centimeters."""
        back = _Gltf.inverse(self.stands())
        stated = (self.gltf.get("skins") or [])[skin]
        joints = stated.get("joints") or []
        unit = [_UNIT if i in (12, 13, 14) else 1.0 for i in range(16)]
        ibms = (
            self.doc.accessor(stated["inverseBindMatrices"])
            if stated.get("inverseBindMatrices") is not None
            else [tuple(list(MaMatrix.IDENTITY))] * len(joints)
        )
        return [
            (slot, self.place_of[joint], self._bound([v * u for v, u in zip(ibms[slot], unit)], back))
            for slot, joint in enumerate(joints)
            if joint in self.place_of
        ]

    def _bound(self, inverse: List[float], back: List[float]) -> List[float]:
        return _Gltf.mul(inverse, back) if self.turn else inverse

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
        before, after = value(k), value(k + 1)
        if before == after:
            return before
        if path == "rotation":
            return list(Quaternion.slerp(before, after, u))
        return [x + (y - x) * u for x, y in zip(before, after)]

    def keys(self, path: str, track: _Track, place: Optional[GltfPlace] = None) -> Tuple[List[float], List[Tuple[float, ...]], bool]:
        """``(seconds, the values at each, whether they step)`` of one channel, as a host
        keys it: centimeters, XYZ degrees, a target's weight; turned to the host's up axis
        where it moves a *place* at the root."""
        turn = self.turn if place is not None and place.parent is None else None
        times, values, interp = track
        step = 1.0 / _Gltf.exact_rate(self.fps)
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
            out = [tuple(v * _UNIT for v in (self._turned(s) if turn else s)) for s in samples]
        elif path == "rotation":
            out, prev, last = [], None, None
            for q in samples:
                if q == last:  # held: the turn it already reads as
                    out.append(prev)
                    continue
                last = q
                rot = Quaternion.to_matrix(Quaternion.normalize(q))
                e = Quaternion.matrix_euler("xyz", self._matrix(turn, rot) if turn else rot)
                e = Quaternion.euler_near(
                    "xyz", e, prev if prev is not None else (0.0, 0.0, 0.0)
                )
                out.append(e)
                prev = e
        else:
            out = [tuple(s) for s in samples]
        return key_times, out, interp == "STEP"

    def _clip_tracks(self, anim: dict):
        """*anim*'s channels as a host holds them: ``([(place, path, track)],
        {geometry key: the track of its weights}, {node: the track of when
        ``KHR_node_visibility`` shows it}, every key time)``, *path*
        ``translation`` / ``rotation`` / ``scale``, in that order. By the place each
        channel drives: a skinned mesh node's pivot, and none for a skinned node without
        one (its transform moves nothing)."""
        samplers = anim.get("samplers") or []

        def read(channel: dict):
            sampler = samplers[channel["sampler"]]
            times = [t[0] for t in self.doc.accessor(sampler["input"])]
            return times, self.doc.accessor(sampler["output"]), sampler.get("interpolation", "LINEAR")

        times_seen: set = set()
        shown: Dict[int, _Track] = {}
        transforms: List[Tuple[int, str, _Track]] = []
        tracks: Dict[Tuple[GltfPlace, str], _Track] = {}
        weights: Dict[_GeometryKey, _Track] = {}
        for channel in anim.get("channels") or []:
            target = channel.get("target") or {}
            node, path = target.get("node"), target.get("path")
            if path == "pointer":
                pointer = str(self._extension(target, "KHR_animation_pointer").get("pointer") or "?")
                switch = GlbEdit.shown_node(target)
                if switch in self.place_of:
                    track = read(channel)
                    if track[0]:
                        shown[switch] = track
                        times_seen.update(track[0])
                elif switch is None and (not self._played_by_record() or pointer.startswith("/extensions/KHR_lights_punctual/")):
                    # A material's or a light's property: no curve is written for
                    # it, and no record plays a light's.
                    self._skip("animated properties (KHR_animation_pointer)", pointer)
                continue
            if path not in ("translation", "rotation", "scale", "weights"):
                continue
            if node not in self.place_of:
                if isinstance(node, int) and not SceneStoreBase.is_carrier(self._called(node)):
                    self._skip("keys of nodes outside the scene", self._called(node))
                continue
            track = read(channel)
            if not track[0]:
                continue
            times_seen.update(track[0])
            if path != "weights":
                transforms.append((node, path, track))
            elif node in self.node_geometry and self.geometries[self.node_geometry[node]].targets:
                weights[self.node_geometry[node]] = track
        for node, path, track in transforms:
            if path == "scale" and GlbEdit.is_presence_gate(self.gltf["nodes"][node], track, shown.get(node)):
                continue
            place = self.moves(node)
            if place is not None:
                tracks[(place, path)] = track
        order = ("translation", "rotation", "scale")
        rows = [(place, path, track) for (place, path), track in tracks.items()]
        return sorted(rows, key=lambda row: order.index(row[1])), weights, shown, sorted(times_seen)

    def _played_by_record(self) -> bool:
        """Whether the delivery holds the record a material's animated values were
        written from (``render_effects``), which its readers play."""
        from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords

        record = self.held.get(SceneRecords.VISIBILITY.key)
        return isinstance(record, dict) and bool(record.get("curves"))

    def _rate(self, times: Sequence[Sequence[float]]) -> float:
        """The file's frame rate: the one asked for, the ``animation`` record's,
        else the one the first clip's key spacing names (*times*: each clip's)."""
        from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords

        if self.fps:
            return self.fps
        record = self.held.get(SceneRecords.SHOTS.key)
        stated = record.get("fps") if isinstance(record, dict) else None
        if isinstance(stated, (int, float)) and stated > 0:
            return float(stated)
        for clip in times:
            found = self._infer_fps(clip)
            if found:
                return found
        logger.info("glTF: key spacing names no frame rate; using %g fps.", _DEFAULT_FPS)
        return _DEFAULT_FPS

    def _clips(self) -> None:
        """Each animation that keys something here, and the scene's clock: the first's."""
        found = [(anim, self._clip_tracks(anim)) for anim in self.gltf.get("animations") or []]
        for index, (anim, clip) in enumerate(found):
            asked = anim.get("channels") or []
            if not clip[3] and not any((channel.get("target") or {}).get("path") == "pointer" for channel in asked):
                self._skip("animations that key nothing here", str(anim.get("name") or index))
        found = [(anim, clip) for anim, clip in found if clip[3]]
        if not found:
            return
        self.fps = self._rate([clip[3] for _anim, clip in found])
        if self.rates and not any(abs(rate - self.fps) < 1e-3 for rate in self.rates):
            self.fps = _DEFAULT_FPS
        taken: set = set()
        for anim, (places, weights, shown, times) in found:
            name = _Gltf.unique(self._label(anim.get("name"), "Take_001", set()), taken)
            # A record counts from its clip's start, where a take of it begins.
            start, stop = (0.0 if self.delivery else times[0]), times[-1]
            self.clips.append(GltfClip(name, start, stop, places, weights, shown))
        first = self.clips[0]
        frames = (int(round(first.start * self.fps)), int(round(first.stop * self.fps)))
        self.clock = {
            "fps": self.fps,
            "frame_start": frames[0],
            "frame_end": frames[1],
            "anim_start": frames[0],
            "anim_end": frames[1],
            "frame_current": frames[0],
        }
        self.report.update(animation=first.name, takes=[clip.name for clip in self.clips], fps=self.fps)

    def weights(self, key: _GeometryKey, track: _Track) -> Tuple[List[float], List[Tuple[float, ...]], bool]:
        """:meth:`keys` of a ``weights`` channel: a row at each key, one weight a target."""
        times, values, interp = track
        count, flat = len(self.geometries[key].targets), [v[0] for v in values]
        rows = [tuple(flat[i : i + count]) for i in range(0, len(flat) - count + 1, count)]
        return self.keys("weights", (times, rows, interp))

    # ------------------------------------------------------------ records
    def _records(self) -> None:
        """Take the records a delivery holds, its note, and the ``materials``
        record its materials state (``MaterialFamilies.from_gltf``): each named as
        its material here, each map by the file it was written to."""
        from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord
        from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords

        held = SceneRecords.glb_held(self.gltf)
        names = {made.index: made.name for made in self.materials if made.index is not None}
        if names:
            files = {i: os.path.basename(path) for i, path in self.image_files.items() if path}
            held[SceneRecords.MATERIALS.key] = MaterialFamilies.from_gltf(self.gltf, names=names, images=files)
        note = HandoffRecord.glb_note(self.gltf)
        if note:
            held[HandoffRecord.KEY] = note
        self.held = held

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
                logger.warning("%s is not carried: %s", name, error)
                continue
            written.append(os.path.join(folder, media.file_name(name)))
            with open(written[-1], "wb") as out:
                out.write(data)
        return written

    # ------------------------------------------------------------ a hand-off's
    def sections(self) -> Dict[str, Any]:
        """What a receiver of the scene is told beside a file of it, by the names of a
        :class:`~pythontk.HandoffManifest`: its materials, what its empties are, and an
        animated file's clock."""
        from pythontk.core_utils.handoff.manifest import HandoffManifest

        sections: Dict[str, Any] = {
            HandoffManifest.VERSION_KEY: HandoffManifest.VERSION,
            HandoffManifest.MATERIALS: [made.entry for made in self.materials if made.entry is not None],
            HandoffManifest.SCENE_MATERIALS: [made.name for made in self.materials],
            HandoffManifest.EMPTIES: [
                {"name": place.name, "display_type": "PLAIN_AXES"} for place in self.places if place.kind == "Null"
            ],
        }
        if self.clock:
            # Only an animated file has a clock; a static one leaves the host's.
            sections[HandoffManifest.SCENE] = self.clock
        return sections

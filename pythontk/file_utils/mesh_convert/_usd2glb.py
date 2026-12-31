# !/usr/bin/python
# coding=utf-8
"""USD -> GLB with no DCC in the loop: :meth:`MeshConvert.usd_to_glb`, the door
from a USD master or a delivered package to a web viewer, and to an engine's
FBX import through :meth:`MeshConvert.gltf_to_fbx` (``records=True``).

What the stage composes is written as glTF states it: meters and +Y up (the
stage's ``metersPerUnit`` and up axis conformed on the root nodes, so every
point stays as authored), each mesh's polygons as triangles wound as USD winds
them (a ``leftHanded`` mesh reversed), each ``materialBind`` subset a primitive
wearing its bound material (double-sided where the mesh is), UVs flipped to
glTF's top-left origin, an instance's mesh written once and reused, and each
``LOD`` variant set a ``MSFT_lod`` group (every level expanded by
``UsdLayers.expand_lod_variants``, stated by ``GlbLods``; a reader without the
extension draws LOD0; a level drawing no fewer triangles than the one before it
is left out, as ``GlbLods.merge`` leaves it), a mesh's ``holeIndices`` faces
left out. The materials are the ones its meshes wear, as ``UsdMaterials``
reads them, their maps embedded (a package's read out of it; roughness and
metallic wired other than as glTF reads them packed into one image).

What moves is a clip per shot (``_usd_motion``): transforms, skeletons (joints
as nodes, each mesh's skin over them) and blend shapes (morph targets). A
camera is a camera. A ``userProperties:`` value is its node's ``extras``, and
the scene's ``data_export`` the node of that name at the file's root; what its
records say is then stated by the passes every delivery's GLB takes
(``_Delivery.state``), so a USD's GLB carries the records, the sounds, the
lightmaps and the effects its FBX's does. A ``visibility`` the stage samples
where it carries no ``render_effects`` record becomes that record.

A light is glTF's ``KHR_lights_punctual`` light by the one rule
(``LightStatement.punctual``), its statement read back by the convention
``UsdLightPass`` writes it by (``UsdLightPass.statement_of``). It is held as every delivery's GLB holds
one (``_Lights.place``): its node shines along its own -Y, as an FBX's does,
and the light sits on a ``<node>_light`` child turned to glTF's -Z, so a mesh
below it stays a node of its own. A light glTF has no form for (one with a
surface, a dome, one of negative intensity) is named, once per file, by its
path.

Not carried, and said once per file: point instancers, other shapes (implicit
ones, curves, points), subdivision (a subdivision surface is its control
cage), and a value that changes over time any other way (points, a lens, a
light's), read at its default, else at its first sample. The scratch a
conversion writes (the expanded LOD layers, the packed maps) is removed once
the GLB is written.

Weighed (2026-12-02): ``usd2gltf`` (MIT; skips instance proxies, reads no
units or up axis, has no LODs, and maps a texture transform and a map's scale
wrongly), and a headless DCC importing the stage for its Scene Exporter (a
host to run, and the materials translated twice); NVIDIA's asset converter
needs Kit.
"""

import hashlib
import json
import logging
import os
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pythontk.core_utils.engines.scene_export.record_ids import RecordIds
from pythontk.core_utils.engines.scene_export.scene_records import RecordSpec, SceneRecords
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.file_utils.mesh_convert._usd_motion import Skin, _UsdMotion, _UsdSkeletons
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit
from pythontk.math_utils.quaternion import Quaternion

logger = logging.getLogger(__name__)

#: glTF's buffer view targets.
_VERTICES, _INDICES = 34962, 34963

#: Z up onto Y up: y' = z, z' = -y (a rotation, never a mirror).
_Z_TO_Y = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)

#: Above this cosine between two of its axes a still node keeps its whole
#: matrix: it is no translation, rotation and scale.
_SHEAR = 1e-9


class _UsdToGlb:
    """One stage written as a GLB: its prims read here, what moves gathered by
    ``_UsdMotion``; an instance is one conversion (:meth:`write`)."""

    @staticmethod
    def _per_corner(values: np.ndarray, interpolation: str, indices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """*values* as one row per face-vertex corner: by the point a corner
        names (vertex, varying), the corner itself (faceVarying), its face
        (uniform), or the one value (constant)."""
        if interpolation in ("vertex", "varying"):
            return values[indices]
        if interpolation == "faceVarying":
            return values[: len(indices)]
        if interpolation == "uniform":
            return values[faces]
        return np.repeat(values[:1], len(indices), axis=0)

    @staticmethod
    def _triangles(
        points: np.ndarray, counts: np.ndarray, indices: np.ndarray, left_handed: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``(corners (T, 3), face of each)``: each polygon as triangles of
        face-vertex corner indices -- its fan, or the triangles a concave one
        is (``Polyline.concave_faces``) -- wound as glTF reads front faces
        (counter-clockwise); a polygon of fewer than three is dropped."""
        from pythontk.geo_utils.polyline import Polyline

        starts = np.cumsum(counts) - counts
        fans = np.maximum(counts - 2, 0)
        face = np.repeat(np.arange(len(counts)), fans)
        if not len(face):
            return np.zeros((0, 3), np.int64), face
        k = np.arange(len(face)) - np.repeat(np.cumsum(fans) - fans, fans) + 1
        a = starts[face]
        corners = np.stack([a, a + k, a + k + 1], axis=1)
        first = np.cumsum(fans) - fans
        for concave, triangles in Polyline.concave_faces(points, counts, indices).items():
            corners[first[concave] : first[concave] + len(triangles)] = starts[concave] + np.array(triangles)
        return corners[:, ::-1] if left_handed else corners, face

    @staticmethod
    def _at(attr, read: Optional[Dict[str, Dict[str, None]]] = None):
        """The time *attr* is read at: its default, else -- holding time
        samples and no default, which read as nothing at the default time --
        its first sample. One with samples is noted in *read* under how it was
        read (``"default"``, ``"first sample"``), by path."""
        from pxr import Usd

        time = Usd.TimeCode.Default()
        if attr.GetNumTimeSamples():
            first = attr.GetResolveInfo(time).GetSource() != Usd.ResolveInfoSourceDefault
            if read is not None:
                read.setdefault("first sample" if first else "default", {})[str(attr.GetPath())] = None
            if first:
                time = Usd.TimeCode.EarliestTime()
        return time

    @classmethod
    def _local(cls, prim) -> np.ndarray:
        """*prim*'s local transform (USD's row-vector matrix), each transform
        op read at its own time (:meth:`_at`)."""
        from pxr import Gf, UsdGeom

        matrix = Gf.Matrix4d(1.0)
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            matrix = op.GetOpTransform(cls._at(op.GetAttr())) * matrix
        return np.array(matrix, float)

    @classmethod
    def _primvar(cls, mesh, name: str, read: Optional[Dict[str, Dict[str, None]]] = None):
        """``(values, interpolation)`` of the mesh's primvar *name*, indices
        flattened, or None."""
        from pxr import UsdGeom

        primvar = UsdGeom.PrimvarsAPI(mesh).GetPrimvar(name)
        if not primvar or not primvar.HasValue():
            return None
        values = primvar.ComputeFlattened(cls._at(primvar.GetAttr(), read))
        return (np.array(values, float), primvar.GetInterpolation()) if values is not None else None

    @staticmethod
    def _flickers(prim) -> bool:
        """Whether *prim*'s own ``visibility`` changes over time."""
        from pxr import UsdGeom

        return prim.IsA(UsdGeom.Imageable) and UsdGeom.Imageable(prim).GetVisibilityAttr().GetNumTimeSamples() > 1

    @classmethod
    def _drawn(cls, prim) -> bool:
        """Whether *prim* itself is drawn: of no guide or proxy purpose, and
        visible, or visible at some time (the prims above are the walk's)."""
        from pxr import UsdGeom

        if not prim.IsA(UsdGeom.Imageable):
            return True
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            return False
        attr = imageable.GetVisibilityAttr()
        return cls._flickers(prim) or attr.Get(cls._at(attr)) != UsdGeom.Tokens.invisible

    @classmethod
    def _falling_levels(cls, children: List[Any], predicate) -> List[Any]:
        """*children* of a LOD group -- every one a level ``<base>_LOD<n>`` of
        one base -- less each level that draws no fewer triangles than the
        level kept before it (a mesher's floor: it would draw over that
        level; ``GlbLods.merge``'s rule); any other children as they are."""
        from pxr import Usd, UsdGeom

        from pythontk.file_utils.lod_chain import LodChain

        parsed = [LodChain.parse(child.GetName()) for child in children]
        if len(children) < 2 or None in parsed or len({base for base, _ in parsed}) != 1:
            return children

        def triangles(prim) -> int:
            total = 0
            for found in Usd.PrimRange(prim, predicate):
                if found.IsA(UsdGeom.Mesh):
                    attr = UsdGeom.Mesh(found).GetFaceVertexCountsAttr()
                    counts = attr.Get(cls._at(attr)) or []
                    total += sum(max(int(c) - 2, 0) for c in counts)
            return total

        kept: List[Any] = []
        last = None
        for (_, level), child in sorted(zip(parsed, children), key=lambda pair: pair[0][1]):
            count = triangles(child)
            if last is not None and count >= last:
                logger.info(f"usd_to_glb: {child.GetPath()} draws no fewer triangles than the level before it; left out.")
                continue
            kept.append(child)
            last = count
        return kept

    @classmethod
    def _asset_bytes(cls, path: str) -> Optional[bytes]:
        """The bytes of the asset at resolved *path*, or None: a file, else as
        USD's resolver opens it (a map inside a package,
        ``pkg.usdz[textures/map.png]``, is no file on disk), or read out of
        the package where the library binds no ``OpenAsset`` (USD 23.11)."""
        try:
            if os.path.isfile(path):
                with open(path, "rb") as fh:
                    return fh.read()
            from pxr import Ar

            opened = getattr(Ar.GetResolver(), "OpenAsset", None)
            if opened is None:
                return cls._packaged_bytes(path)
            asset = opened(Ar.ResolvedPath(path))
            return bytes(asset.GetBuffer()) if asset else None
        except Exception:  # noqa: BLE001 -- unreadable is said by the caller, by name
            return None

    @staticmethod
    def _packaged_bytes(path: str) -> Optional[bytes]:
        """What a package holds at *path* (``pkg.usdz[inner]``, a package in a
        package as USD nests them), read as the zip archive a ``.usdz`` is;
        None for a path into no package."""
        import io
        import zipfile

        from pxr import Ar

        if not Ar.IsPackageRelativePath(path):
            return None
        source, inner = Ar.SplitPackageRelativePathOuter(path)
        while True:
            with zipfile.ZipFile(source) as package:
                if not Ar.IsPackageRelativePath(inner):
                    return package.read(inner)
                nested, inner = Ar.SplitPackageRelativePathOuter(inner)
                source = io.BytesIO(package.read(nested))

    @classmethod
    def _asset_file(cls, path: str, work: str) -> Optional[str]:
        """A file holding the asset at resolved *path*, for a reader that
        opens files, or None: the path's own, else a copy under *work* of what
        :meth:`_asset_bytes` reads (a package's map), under the map's own name."""
        if os.path.isfile(path):
            return path
        raw = cls._asset_bytes(path)
        if raw is None:
            return None
        inner = path[:-1].rsplit("[", 1)[-1] if path.endswith("]") else path
        # One folder per asset: two packages' maps of one name are two files.
        folder = os.path.join(work, "assets", hashlib.sha1(path.encode("utf-8")).hexdigest()[:12])
        copy = os.path.join(folder, os.path.basename(inner))
        if not os.path.isfile(copy):
            os.makedirs(folder, exist_ok=True)
            with open(copy, "wb") as fh:
                fh.write(raw)
        return copy

    #: What a mesh prim is named where it is its transform's shape and no
    #: object of its own, where it is the transform's one child; lower case.
    _SHAPE_NAMES = ("mesh", "geom", "geometry", "shape")

    @classmethod
    def _folded(cls, prim, children) -> Any:
        """The mesh among the transform's *children* that is its shape --
        unmoved, always shown and childless -- written as the transform's own
        (glTF's node holds its mesh; USD's asset structure puts it a level
        below), or None. A shape is named for its transform, or, where it is the
        transform's one child, by a word for one (:attr:`_SHAPE_NAMES`): a mesh
        with a name of its own is an object of the scene, which a record or a
        person finds by it."""
        from pxr import UsdGeom

        if not prim.IsA(UsdGeom.Xformable) or prim.IsA(UsdGeom.Mesh):
            return None
        holder = prim.GetName()
        stem = holder.rstrip("0123456789")
        named = (f"{holder}Shape", f"{stem}Shape{holder[len(stem):]}", holder)  # "pCube1": "pCubeShape1"
        child = next((c for name in named for c in children if c.GetName() == name), None)
        if child is None and len(children) == 1 and children[0].GetName().lower() in cls._SHAPE_NAMES:
            child = children[0]
        if child is None:
            return None
        # Its material subsets and blend shapes are the mesh's own; anything
        # that can be drawn or hold something under it is content.
        if not child.IsA(UsdGeom.Mesh) or any(
            c.IsA(UsdGeom.Imageable) or not c.GetTypeName() for c in child.GetAllChildren()
        ):
            return None
        if not cls._drawn(child):
            return None  # met on the walk, and left out there
        if cls._flickers(child) or _UsdMotion.moves(child) or UsdGeom.Xformable(child).GetResetXformStack():
            return None
        return child if np.allclose(cls._local(child), np.eye(4), atol=1e-12) else None

    @classmethod
    def _uv_sets_of(cls, meshes: Sequence[Any]) -> List[str]:
        """The texture-coordinate primvars the mesh prims hold, the first set
        first (``UsdLayers.uv_set_order``): ``TEXCOORD_n`` is the n-th, and the
        materials' readers are read in the same order (``UsdMaterials.read``'s
        *uv_sets*)."""
        from pxr import Sdf, UsdGeom

        from pythontk.file_utils.usd.layers import UsdLayers

        found = set()
        for mesh in meshes:
            for primvar in UsdGeom.PrimvarsAPI(mesh).GetPrimvars():
                if primvar.GetTypeName() in (Sdf.ValueTypeNames.TexCoord2fArray, Sdf.ValueTypeNames.Float2Array):
                    found.add(primvar.GetPrimvarName())
        return UsdLayers.uv_set_order(found)

    @classmethod
    def _parts(
        cls,
        prim,
        uv_sets: Sequence[str],
        read: Optional[Dict[str, Dict[str, None]]] = None,
        by_point: bool = False,
    ) -> List[Tuple[Any, Dict[str, np.ndarray], np.ndarray, np.ndarray]]:
        """``[(bound material prim or None, attributes, triangle indices, the
        point of each vertex)]``, one per ``materialBind`` subset (and one for
        the faces none takes): each corner's attributes deduplicated into
        vertices -- *by_point*, only the corners of one point, so a skin or a
        blend shape stated per point finds its vertices; a face its
        ``holeIndices`` lists is no geometry. Each value is read at
        :meth:`_at`'s time, noted in *read*."""
        from pxr import UsdGeom, UsdShade

        def get(attr):
            return attr.Get(cls._at(attr, read))

        mesh = UsdGeom.Mesh(prim)
        points = np.array(get(mesh.GetPointsAttr()) or [], float).reshape(-1, 3)
        counts = np.array(get(mesh.GetFaceVertexCountsAttr()) or [], np.int64)
        indices = np.array(get(mesh.GetFaceVertexIndicesAttr()) or [], np.int64)
        if not len(points) or not len(counts):
            return []
        left = get(mesh.GetOrientationAttr()) == UsdGeom.Tokens.leftHanded
        corners, face_of = cls._triangles(points, counts, indices, left)
        holes = np.array(get(mesh.GetHoleIndicesAttr()) or [], np.int64)
        if len(holes):
            drawn = ~np.isin(face_of, holes)
            corners, face_of = corners[drawn], face_of[drawn]
        corner_face = np.repeat(np.arange(len(counts)), counts)

        columns: Dict[str, np.ndarray] = {"POSITION": points[indices]}
        normals = cls._primvar(mesh, "normals", read)
        if normals is None and mesh.GetNormalsAttr().HasValue():
            normals = (np.array(get(mesh.GetNormalsAttr()), float), mesh.GetNormalsInterpolation())
        if normals is not None:
            rows = cls._per_corner(normals[0].reshape(-1, 3), normals[1], indices, corner_face)
            length = np.linalg.norm(rows, axis=1, keepdims=True)
            columns["NORMAL"] = np.where(length > 1e-12, rows / np.where(length > 1e-12, length, 1.0), [0.0, 0.0, 1.0])
        uvs = [cls._primvar(mesh, name, read) for name in uv_sets]
        while uvs and uvs[-1] is None:
            uvs.pop()
        for n, uv in enumerate(uvs):
            if uv is None:  # glTF numbers a primitive's sets without a gap
                columns[f"TEXCOORD_{n}"] = np.zeros((len(indices), 2))
                continue
            rows = cls._per_corner(uv[0].reshape(-1, 2), uv[1], indices, corner_face)
            columns[f"TEXCOORD_{n}"] = np.column_stack([rows[:, 0], 1.0 - rows[:, 1]])  # USD's V is glTF's 1 - V

        groups = []
        subsets = UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, "materialBind")
        for subset in subsets:
            groups.append((subset.GetPrim(), np.array(get(subset.GetIndicesAttr()) or [], np.int64)))
        rest = np.array(UsdGeom.Subset.GetUnassignedIndices(subsets, len(counts)) if subsets else range(len(counts)), np.int64)
        if len(rest):
            groups.append((prim, rest))

        parts = []
        names = list(columns)
        table = np.column_stack([columns[k].reshape(len(indices), -1) for k in names] + [indices] * by_point)
        widths = [columns[k].reshape(len(indices), -1).shape[1] for k in names]
        for owner, faces in groups:
            chosen = corners[np.isin(face_of, faces)].reshape(-1)
            if not len(chosen):
                continue
            rows, at, inverse = np.unique(table[chosen], axis=0, return_index=True, return_inverse=True)
            attributes, start = {}, 0
            for key, width in zip(names, widths):
                attributes[key] = rows[:, start : start + width]
                start += width
            material, _ = UsdShade.MaterialBindingAPI(owner).ComputeBoundMaterial()
            parts.append((material.GetPrim() if material else None, attributes, inverse.reshape(-1), indices[chosen[at]]))
        return parts

    @classmethod
    def _packer(cls, folder: str):
        """``UsdMaterials.read_material``'s *pack*: the maps packed into one
        image in *folder* (``MaterialFamilies.pack_metallic_roughness``), a
        package's maps copied out for it (:meth:`_asset_file`), or None --
        said -- when one cannot be read."""
        from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies

        def pack(*maps: Optional[str], name: Optional[str] = None, reads=None) -> Optional[str]:
            # Named by maps AND reads: two looks reading one map two ways are two packs.
            name = name or MaterialFamilies.packed_name(*maps, unique=True, reads=reads)
            # One that cannot be read keeps its own path: the pack names it.
            files = [m and (cls._asset_file(m, folder) or m) for m in maps]
            try:
                return MaterialFamilies.pack_metallic_roughness(*files, output_dir=folder, name=name, reads=reads)
            except OSError as error:
                logger.warning(f"usd_to_glb: {error}")
                return None

        return pack

    @classmethod
    def _alpha_packer(cls, folder: str):
        """``UsdMaterials.read_material``'s *pack_alpha*: the color map (white
        for a plain color) with the opacity map's channel as its alpha (solid
        with no map), written as a PNG in *folder*; None when one cannot be
        read, which is said, and for a color solid already."""

        def pack(color: Optional[str], opacity: Optional[str], channel: str, scale: float, bias: float) -> Optional[str]:
            from PIL import Image

            from pythontk.img_utils._img_utils import ImgUtils

            stem = os.path.splitext(os.path.basename((color or opacity).rstrip("]").rsplit("[", 1)[-1]))[0]
            key = hashlib.sha1(repr((color, opacity, channel, scale, bias)).encode("utf-8")).hexdigest()[:8]
            path = os.path.join(folder, f"{stem}_{key}_alpha.png")
            if os.path.isfile(path):
                return path
            source = opacity or color
            try:
                with ImgUtils.allow_large_images(), Image.open(cls._asset_file(source, folder) or source) as held:
                    solid = "A" not in held.getbands() and "transparency" not in held.info
                    if opacity is None and solid:
                        return None
                    if opacity is None or (channel == "a" and solid):
                        alpha = Image.new("L", held.size, 255)
                    elif len(held.getbands()) < 3 and channel != "a":
                        alpha = ImgUtils.ensure_image(held).convert("L")  # a gray map's one channel
                    else:
                        alpha = held.convert("RGBA").getchannel(channel.upper())
                if (scale, bias) != (1.0, 0.0):
                    alpha = alpha.point(lambda v: v * scale + bias * 255.0)
                white = Image.new("RGB", alpha.size, (255, 255, 255)) if color is None else None
                ImgUtils.pack_channel_into_alpha(white or cls._asset_file(color, folder) or color, alpha, path)
            except OSError as error:
                logger.warning(f"usd_to_glb: {error}")
                return None
            return path

        return pack

    @classmethod
    def usd_to_glb(
        cls,
        mc: type,
        usd_path: str,
        dst: Optional[str] = None,
        lods: bool = True,
        report: Optional[Dict[str, Any]] = None,
        **carried: Any,
    ) -> str:
        """:meth:`MeshConvert.usd_to_glb`'s work, *mc* the facade; *carried* is
        what ``_Delivery.state`` takes. Its scratch -- the stage's LOD sets
        expanded (``UsdLayers.expand_lod_variants``), an object it states in two
        prims made one (``UsdObjects.joined``), the maps packed for glTF -- is a
        scoped store, removed once the GLB is written and the stage
        released (kept, and said, when the conversion raises)."""
        from pythontk.file_utils.temp_artifacts import TempArtifacts
        from pythontk.file_utils.usd.layers import UsdLayers
        from pythontk.file_utils.usd.objects import UsdObjects

        UsdLayers.resolve()
        source = str(usd_path)
        if not os.path.isfile(source):
            raise FileNotFoundError(f"no USD stage at {usd_path}")
        dst = dst or os.path.splitext(source)[0] + ".glb"
        started = perf_counter()
        with TempArtifacts.scoped("usd_to_glb") as scratch:
            work = scratch.dir_path()
            # The copies are written beside the root's, all inside the store.
            read = (UsdLayers.expand_lod_variants(source, os.path.join(work, "stage.usda")) if lods else None) or source
            read = UsdObjects.joined(read, os.path.join(work, "joined.usdc")) or read
            spans, lights = cls._convert(mc, source, read, dst, lods, work)
        converted = perf_counter()
        # What the stage's records say, through the passes an FBX's GLB takes:
        # each clip starts with its take, and the materials are the
        # converter's own where no record states them.
        try:
            with mc.open_glb(dst) as edit, mc._sidecar.said_once():
                mc._delivery.state(edit, source, take_spans=spans, own_materials=[], lods=lods, report=report, **carried)
        except Exception as exc:  # noqa: BLE001 -- the conversion succeeded
            logger.warning("GLB post-process skipped: %s", exc)
        if report is not None:  # named once: in the report a caller says it from, else here
            report["lights_left_out"] = [*(report.get("lights_left_out") or ()), *(name for name, _said in lights)]
            report["timings"] = {
                "usd2glb": round(converted - started, 3),
                "passes": round(perf_counter() - converted, 3),
            }
        elif lights:
            logger.info(mc.LIGHTS_LEFT_OUT.format(names=", ".join(said for _name, said in lights)))
        return dst

    @classmethod
    def still(cls, mc: type, usd_path: str, dst: str) -> str:
        """Write the stage at *usd_path* at rest as the GLB *dst*, for a pass
        that reads its geometry: its nodes, its meshes and the name of each
        material they wear; no clip, map or record, and nothing said."""
        from pxr import Usd

        from pythontk.file_utils.usd.objects import UsdObjects

        read = UsdObjects.joined(str(usd_path), os.path.splitext(dst)[0] + ".usdc") or str(usd_path)
        cls(mc, Usd.Stage.Open(read), {}, str(usd_path), lods=False, work="", still=True).write(dst)
        return dst

    @classmethod
    def _convert(
        cls, mc: type, usd_path: str, read: str, dst: str, lods: bool, work: str
    ) -> Tuple[Dict[str, float], List[Tuple[str, str]]]:
        """Write the GLB at *dst* of the stage at *read* (*usd_path*'s, its LOD
        sets expanded where *lods* and its objects whole), its packed maps written into *work*;
        :meth:`write`'s answer. The stage lives in this call alone, so it is
        released when it returns."""
        from pxr import Usd

        from pythontk.file_utils.usd.delivery import UsdDelivery

        stage = Usd.Stage.Open(read)  # a layer pxr cannot read raises its Tf.ErrorException
        records = UsdDelivery.records(
            usd_path, [spec.key for spec in (SceneRecords.SHOTS, SceneRecords.VISIBILITY, SceneRecords.AUDIO)]
        )
        return cls(mc, stage, records, usd_path, lods, work).write(dst)

    # ---------------------------------------------------------- one conversion
    def __init__(
        self, mc: type, stage: Any, records: Mapping[str, Any], usd_path: str, lods: bool, work: str, still: bool = False
    ) -> None:
        from pxr import Usd, UsdGeom

        self._mc = mc
        self._stage = stage
        self._usd_path = usd_path
        self._lods = lods
        self._work = work
        self._still = still  # at rest, its materials by name (still())
        self._pack = self._packer(work)
        self._pack_alpha = self._alpha_packer(work)
        self._predicate = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
        shots, _refusal = SceneRecords.accepted(SceneRecords.SHOTS, records.get(SceneRecords.SHOTS.key))
        self._motion = _UsdMotion(stage, {} if still else _UsdMotion.takes_of(stage, shots, mc.DEFAULT_CLIP_NAME))
        self._shots = {str(s.get("clip")) for s in (shots or {}).get("shots") or () if isinstance(s, Mapping)}
        self._states_effects = SceneRecords.VISIBILITY.key in records
        self._states_cues = SceneRecords.AUDIO.key in records
        self._skeletons = _UsdSkeletons(stage, self._predicate)

        self._gltf: Dict[str, Any] = {
            "asset": {"version": "2.0", "generator": "pythontk usd_to_glb"},
            "scene": 0,
            "scenes": [{"nodes": []}],
            "nodes": [],
            "meshes": [],
            "accessors": [],
        }
        self._payloads: List[bytes] = []
        self._shared: Dict[Tuple[str, bytes], int] = {}  # accessors several channels read (key times)
        self._paths: Dict[int, str] = {}  # node -> the prim or joint it is
        self._meshes: Dict[Any, Optional[int]] = {}
        self._document: Dict[str, Any] = {}  # the materials the meshes wear, read as they bind them
        self._looks: Dict[str, Tuple[Optional[int], bool]] = {}  # material prim -> (index, its own doubleSided)
        self._sides: Dict[Tuple[str, bool], int] = {}  # (material prim, doubleSided written) -> index
        self._unworn: Dict[str, int] = {}  # material prim -> its material as read, until a mesh wears it
        self._joints: Dict[str, List[int]] = {}  # Skeleton prim -> the node of each joint
        self._skinned: List[Tuple[int, str, Skin]] = []  # (node, Skeleton prim, its skin)
        self._effects: List[Dict[str, Any]] = []  # visibility samples as render_effects curves, by node
        self._lit: List[Tuple[int, Any]] = []  # (node, the light prim it is)
        # A light's node shines along its own -Y, as an FBX's does (USD's along
        # -Z): the turn its light child undoes (_Lights.TURN), so it is that
        # turn's inverse, whole numbers as it is exact.
        self._light_turn = np.eye(4)
        self._light_turn[:3, :3] = np.round(np.array(Quaternion.to_matrix(mc._lights.TURN)).T, 12)

        # What the GLB leaves out or restates, said once when it is written.
        self._sampled: Dict[str, Dict[str, None]] = {}  # how each value with time samples was read (_at)
        self._cages: Dict[str, None] = {}  # the subdivision schemes written as their control cage
        self._skipped: Dict[str, None] = {}  # the kinds of prim with no glTF form here

        standing = [p for p in stage.Traverse(self._predicate) if self._stands(p)]
        self._uv_sets = self._uv_sets_of([p for p in standing if p.IsA(UsdGeom.Mesh)])
        self._holding = {str(path) for p in standing for path in p.GetPath().GetPrefixes()}
        self._meters = float(UsdGeom.GetStageMetersPerUnit(stage))
        self._conform = np.diag([self._meters] * 3 + [1.0])
        if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z:
            self._conform = _Z_TO_Y @ self._conform

    @staticmethod
    def _stands(prim: Any) -> bool:
        """Whether *prim* is something a scope is kept for: geometry, a
        camera, a light, a skeleton, a carrier of records."""
        from pxr import UsdGeom, UsdLux, UsdSkel

        return (
            prim.IsA(UsdGeom.Mesh)
            or prim.IsA(UsdGeom.Camera)
            or prim.HasAPI(UsdLux.LightAPI)
            or prim.IsA(UsdSkel.Skeleton)
            or SceneStoreBase.is_carrier(prim.GetName())
        )

    @staticmethod
    def _where(prim: Any) -> str:
        """A prim's own path: an instance proxy's is its prototype's, so every
        placement of a part names the one prim."""
        return str(prim.GetPrimInPrototype().GetPath() if prim.IsInstanceProxy() else prim.GetPath())

    _COMPONENTS = {np.dtype(np.float32): 5126, np.dtype(np.uint32): 5125, np.dtype(np.uint16): 5123}

    def _accessor(
        self,
        data: np.ndarray,
        kind: str,
        target: Optional[int] = None,
        bounds: bool = False,
        shared: bool = False,
    ) -> int:
        """The accessor of *data*, *target* its view's where a draw reads it;
        *shared* reuses one already holding the same bytes."""
        raw = np.ascontiguousarray(data).tobytes()
        if shared and (kind, raw) in self._shared:
            return self._shared[(kind, raw)]
        self._payloads.append(raw)
        views = self._gltf.setdefault("bufferViews", [])
        views.append({"target": target} if target else {})  # placed on write
        entry: Dict[str, Any] = {
            "bufferView": len(views) - 1,
            "componentType": self._COMPONENTS[data.dtype],
            "count": int(len(data)),
            "type": kind,
        }
        if bounds:
            rows = data.reshape(len(data), -1)
            entry["min"], entry["max"] = rows.min(axis=0).tolist(), rows.max(axis=0).tolist()
        self._gltf["accessors"].append(entry)
        index = len(self._gltf["accessors"]) - 1
        if shared:
            self._shared[(kind, raw)] = index
        return index

    # --------------------------------------------------- materials and meshes
    def _material_of(self, prim: Any, double_sided: bool) -> Optional[int]:
        """The glTF material of the material *prim* as a mesh wears it.

        By prim, not name: each asset of a composed stage may name its own
        material alike; an instance's material is read once. USD states
        doubleSided on the mesh, glTF on the material, so a look worn both
        ways is written once per side: the first mesh to wear it takes the
        material as read, sided as it needs, and only the other side is a
        copy. No look glTF can state: glTF's default material, double-sided
        where the mesh is."""
        from pythontk.file_utils.usd.materials import UsdMaterials

        document, sides = self._document, self._sides
        if prim is None:
            if not double_sided:
                return None
            key = ("", True)
            if key not in sides:
                document.setdefault("materials", []).append({"name": "default", "doubleSided": True})
                sides[key] = len(document["materials"]) - 1
            return sides[key]
        path = self._where(prim)
        if path not in self._looks:
            if self._still:
                document.setdefault("materials", []).append({"name": prim.GetName()})
                index = len(document["materials"]) - 1
            else:
                index = UsdMaterials.read_material(prim, document, self._uv_sets, resolve=True, pack=self._pack, pack_alpha=self._pack_alpha)
            self._looks[path] = (index, bool(index is not None and document["materials"][index].get("doubleSided")))
            if index is not None:
                self._unworn[path] = index
        index, own = self._looks[path]
        if index is None:
            return self._material_of(None, double_sided)
        key = (path, own or double_sided)
        if key not in sides:
            first = self._unworn.pop(path, None)
            if first is not None:
                if key[1]:
                    document["materials"][first]["doubleSided"] = True
                sides[key] = first
            else:
                worn = {k: v for k, v in document["materials"][index].items() if k != "doubleSided"}
                if key[1]:
                    worn["doubleSided"] = True
                document["materials"].append(worn)
                sides[key] = len(document["materials"]) - 1
        return sides[key]

    def _mesh_of(self, prim: Any) -> Optional[int]:
        """The glTF mesh of the mesh *prim*, its skin's influences and its
        blend shapes on it, or None where it draws nothing.

        Keyed before the mesh is read: a part placed a thousand times is read
        once. What each placement binds is part of the key, since a binding
        above an instance reaches the prims below it."""
        from pxr import UsdGeom, UsdShade

        owners = [prim] + [
            subset.GetPrim()
            for subset in UsdGeom.Subset.GetGeomSubsets(UsdGeom.Mesh(prim), UsdGeom.Tokens.face, "materialBind")
        ]
        bound = []
        for owner in owners:
            material = UsdShade.MaterialBindingAPI(owner).ComputeBoundMaterial()[0]
            bound.append(self._where(material.GetPrim()) if material else "")
        key = (self._where(prim), tuple(bound))
        if key in self._meshes:
            return self._meshes[key]
        skin, shapes = self._skeletons.skin(prim), self._skeletons.shapes(prim)
        parts = self._parts(prim, self._uv_sets, self._sampled, skin is not None or shapes is not None)
        scheme = UsdGeom.Mesh(prim).GetSubdivisionSchemeAttr().Get()  # uniform; catmullClark unauthored
        if parts and scheme != UsdGeom.Tokens.none:
            self._cages[str(scheme)] = None
        double_sided = bool(UsdGeom.Mesh(prim).GetDoubleSidedAttr().Get())
        primitives = []
        for material, attributes, triangles, points in parts:
            entry: Dict[str, Any] = {"attributes": {}, "mode": 4}
            for name, rows in attributes.items():
                kind = {2: "VEC2", 3: "VEC3"}[rows.shape[1]]
                entry["attributes"][name] = self._accessor(rows.astype(np.float32), kind, _VERTICES, name == "POSITION")
            if skin is not None:
                entry["attributes"]["JOINTS_0"] = self._accessor(skin.indices[points].astype(np.uint16), "VEC4", _VERTICES)
                entry["attributes"]["WEIGHTS_0"] = self._accessor(skin.weights[points].astype(np.float32), "VEC4", _VERTICES)
            for number in range(len(shapes.names) if shapes is not None else 0):
                moved = {"POSITION": self._accessor(shapes.offsets[number][points].astype(np.float32), "VEC3", _VERTICES, True)}
                if shapes.normals is not None and "NORMAL" in attributes:
                    moved["NORMAL"] = self._accessor(shapes.normals[number][points].astype(np.float32), "VEC3", _VERTICES)
                entry.setdefault("targets", []).append(moved)
            small = len(attributes["POSITION"]) < 65535
            entry["indices"] = self._accessor(triangles.astype(np.uint16 if small else np.uint32), "SCALAR", _INDICES)
            worn = self._material_of(material, double_sided)
            if worn is not None:
                entry["material"] = worn
            primitives.append(entry)
        index = None
        if primitives:
            mesh: Dict[str, Any] = {"name": prim.GetName(), "primitives": primitives}
            if shapes is not None:
                mesh["weights"] = [0.0] * len(shapes.names)
                mesh["extras"] = {"targetNames": list(shapes.names)}  # the name every glTF tool reads them by
            self._gltf["meshes"].append(mesh)
            index = len(self._gltf["meshes"]) - 1
        self._meshes[key] = index
        return index

    def _place_mesh(self, node: Dict[str, Any], index: int, prim: Any) -> None:
        """Give *node*, at *index*, the mesh *prim*, its skin and its shapes'
        weights."""
        mesh = self._mesh_of(prim)
        if mesh is None:
            return
        node["mesh"] = mesh
        skin = self._skeletons.skin(prim)
        if skin is not None:
            self._skinned.append((index, str(self._skeletons.skeleton_of(prim).GetPath()), skin))
        shapes = self._skeletons.shapes(prim)
        if shapes is not None:
            rest = self._skeletons.weigh(self._motion, index, prim, shapes)
            if rest.any():
                node["weights"] = rest.tolist()

    # ---------------------------------------------------------------- nodes
    def _append(self, node: Dict[str, Any], parent: Optional[int], path: str) -> int:
        self._gltf["nodes"].append(node)
        index = len(self._gltf["nodes"]) - 1
        self._paths[index] = path
        if parent is None:
            self._gltf["scenes"][0]["nodes"].append(index)
        else:
            self._gltf["nodes"][parent].setdefault("children", []).append(index)
        return index

    @staticmethod
    def _pose(node: Dict[str, Any], local: np.ndarray, moves: bool = False) -> None:
        """State *local* on *node* as translation, rotation and scale, what is
        none left out; whole as a matrix where it shears, unless the node
        *moves* (glTF animates no matrix)."""
        (translation,), (rotation,), (scale,), shear = Quaternion.decompose(local)
        if shear > _SHEAR and not moves:
            node["matrix"] = [float(v) for v in local.T.reshape(-1)]  # column-major
            return
        if np.abs(translation).max() > 1e-12:
            node["translation"] = translation.tolist()
        if np.abs(rotation - np.array(Quaternion.IDENTITY)).max() > 1e-12:
            node["rotation"] = rotation.tolist()
        if np.abs(scale - 1.0).max() > 1e-12:
            node["scale"] = scale.tolist()

    def _visit(self, prim: Any, parent: Optional[int], under: Optional[np.ndarray] = None) -> None:
        """Write *prim* and what it holds as glTF nodes under *parent*, whose
        own axes *under* undoes where they are not the prim's above."""
        from pxr import UsdGeom, UsdLux, UsdSkel

        if not prim.IsA(UsdGeom.Xformable) and str(prim.GetPath()) not in self._holding:
            return  # no transform and nothing kept below: a material, a scope of them
        if prim.GetTypeName() == "SpatialAudio":
            if not self._states_cues:
                self._skipped["SpatialAudio"] = None
            return  # the audio record states each cue
        skeleton = prim.IsA(UsdSkel.Skeleton)
        if not skeleton and not self._drawn(prim):  # a skeleton is never drawn, and bends what is
            return
        above = prim.GetParent()
        if (above.IsPseudoRoot() or above == self._stage.GetDefaultPrim()) and SceneStoreBase.is_scene_carrier(prim.GetName()):
            # The scene's records, on the one node of the file's root.
            self._append({"name": prim.GetName(), "extras": self._extras(prim)}, None, str(prim.GetPath()))
            return
        if prim.IsA(UsdGeom.PointInstancer) or (prim.IsA(UsdGeom.Gprim) and not prim.IsA(UsdGeom.Mesh)):
            self._skipped[str(prim.GetTypeName())] = None  # curves, points, a sphere

        if prim.IsA(UsdGeom.Xformable) and UsdGeom.Xformable(prim).GetResetXformStack():
            parent = None  # it inherits no transform, and every glTF node does: at the scene's root
        moves = _UsdMotion.moves(prim)
        local = self._local(prim).T if prim.IsA(UsdGeom.Xformable) else np.eye(4)
        children = list(prim.GetFilteredChildren(self._predicate))
        if skeleton and not moves and np.allclose(local, np.eye(4), atol=1e-12):
            # Its joints stand where it does: a level glTF has no use for.
            self._visit_joints(prim, parent, under)
            for child in children:
                self._visit(child, parent, under)
            return
        conform = self._conform if parent is None else under
        rest = local if conform is None else conform @ local
        # A light's node; never geometry that lights (a mesh light), whose points are in its own axes.
        turn = self._light_turn if prim.HasAPI(UsdLux.LightAPI) and not prim.IsA(UsdGeom.Gprim) else None
        if turn is not None:
            rest = rest @ turn
        node: Dict[str, Any] = {"name": prim.GetDisplayName() or prim.GetName()}
        self._pose(node, rest, moves)
        if self._lods:
            children = self._falling_levels(children, self._predicate)
        # A light's node is turned for its light alone: a shape below it stays its own node.
        shape = prim if prim.IsA(UsdGeom.Mesh) else None if turn is not None else self._folded(prim, children)
        index = self._append(node, parent, str(prim.GetPath()))
        if turn is not None and not self._still:
            self._lit.append((index, prim))
        self._motion.add_transform(index, prim, rest, conform, turn)
        self._switch(index, prim)
        extras = self._extras(prim)
        if shape is not None:
            self._place_mesh(node, index, shape)
            if shape is not prim:
                extras = {**self._extras(shape), **extras}
                children = [c for c in children if c != shape]
        if prim.IsA(UsdGeom.Camera):
            node["camera"] = self._camera(prim)
        if self._still:  # for the pass that reads the geometry (``_highlight_receivers``)
            extras = {**extras, self._mc._media.PRIM: str(prim.GetPath())}
        if extras:
            node["extras"] = extras
        if skeleton:
            self._visit_joints(prim, index)
        for child in children:
            self._visit(child, index, None if turn is None else turn.T)

    def _visit_joints(self, prim: Any, parent: Optional[int], under: Optional[np.ndarray] = None) -> None:
        """Write the joints of the Skeleton *prim* as nodes under *parent*
        (*under*: :meth:`_visit`), each holding the id the skeleton's table has of
        it (``RecordIds.JOINTS``)."""
        from pythontk.file_utils.usd.layers import UsdLayers

        query = self._skeletons.query(prim)
        if query is None:
            return
        conform = self._conform if parent is None else under
        rests = self._skeletons.rests(query)
        topology = query.GetTopology()
        moves = self._motion.moves_joints(query)
        table = prim.GetAttribute(f"{UsdLayers.RECORD_NAMESPACE}:{RecordIds.JOINTS}")
        ids = RecordIds.joints(table.Get()) if table else {}
        nodes: List[int] = []
        for number, joint in enumerate(query.GetJointOrder()):
            above = topology.GetParent(number)
            if above < 0 and conform is not None:
                rests[number] = conform @ rests[number]
            node: Dict[str, Any] = {"name": str(joint).rsplit("/", 1)[-1]}
            if str(joint) in ids:
                node["extras"] = {RecordIds.KEY: ids[str(joint)]}
            self._pose(node, rests[number], moves)
            nodes.append(self._append(node, parent if above < 0 else nodes[above], f"{prim.GetPath()} {joint}"))
        self._joints[str(prim.GetPath())] = nodes
        self._motion.add_joints(nodes, query, rests, conform)

    @staticmethod
    def _extras(prim: Any) -> Dict[str, Any]:
        """The values *prim* carries as ``userProperties:``, as glTF states an
        application's: plain JSON under their own names. A name in a
        namespace of its own is a tool's note to itself, and is left; a
        carrier's records are JSON text (the ``animation`` record without
        the ranges only a USD's one timeline has). The stamp of the records'
        ids is that file's own, and stays there; an object's id finds it here."""
        from pythontk.file_utils.usd.layers import UsdLayers

        def plain(value: Any) -> Any:
            if isinstance(value, (bool, int, str)):
                return value
            if isinstance(value, float):
                return value if np.isfinite(value) else None
            if hasattr(value, "resolvedPath"):  # an asset
                return value.path
            try:
                return [plain(v) for v in value]
            except TypeError:
                return str(value)

        out: Dict[str, Any] = {}
        for attr in prim.GetAuthoredPropertiesInNamespace(UsdLayers.RECORD_NAMESPACE):
            name = attr.GetName().split(":", 1)[-1]
            value = attr.Get() if hasattr(attr, "Get") else None
            if value is None or ":" in name or name == RecordIds.JOINTS:
                continue
            if name == RecordIds.KEY and SceneStoreBase.is_carrier(prim.GetName()):
                continue
            value = plain(value)
            if name == SceneRecords.SHOTS.key and SceneStoreBase.is_carrier(prim.GetName()):
                value = _UsdMotion.unplaced(value)
            if value is not None:
                out[name] = value
        return out

    def _switch(self, node: int, prim: Any) -> None:
        """Gather *prim*'s sampled ``visibility`` as the curves of the *node*,
        where the stage states no ``render_effects`` record of its own."""
        from pxr import UsdGeom

        if self._states_effects or not self._flickers(prim):
            return
        attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
        for clip, keys in self._motion.switched(attr, lambda word: word != UsdGeom.Tokens.invisible).items():
            # With no shot stated the file's one take is unnamed, as a record says it.
            take = clip if clip in self._shots else ""
            self._effects.append({"clip": take, "target": node, "channel": "visibility", "keys": keys})

    def _camera(self, prim: Any) -> int:
        """The glTF camera of the camera *prim*: both look down their own -Z
        with +Y up. Apertures are tenths of a stage unit; a lens that changes
        over time is read once (:meth:`_at`)."""
        from pxr import UsdGeom

        camera = UsdGeom.Camera(prim)

        def get(attr: Any) -> Any:
            return attr.Get(self._at(attr, self._sampled))

        wide, high = float(get(camera.GetHorizontalApertureAttr())), float(get(camera.GetVerticalApertureAttr()))
        near, far = (float(v) * self._meters for v in get(camera.GetClippingRangeAttr()))
        entry: Dict[str, Any] = {"name": prim.GetName()}
        if get(camera.GetProjectionAttr()) == UsdGeom.Tokens.orthographic:
            near, half = max(near, 0.0), 0.05 * self._meters  # half the view: an aperture is in tenths
            entry["type"] = "orthographic"
            entry["orthographic"] = {
                "xmag": wide * half,
                "ymag": high * half,
                "znear": near,
                "zfar": far if far > near else near + 1000.0,
            }
        else:
            near = near if near > 0.0 else 0.01
            lens = {"yfov": 2.0 * float(np.arctan2(high, 2.0 * float(get(camera.GetFocalLengthAttr())))), "znear": near}
            if high > 0.0 and wide > 0.0:
                lens["aspectRatio"] = wide / high
            if far > near:
                lens["zfar"] = far
            entry["type"], entry["perspective"] = "perspective", lens
        self._gltf.setdefault("cameras", []).append(entry)
        return len(self._gltf["cameras"]) - 1

    # ------------------------------------------------------------- the file
    def _write_skins(self) -> None:
        """Bind each skinned mesh to its skeleton's nodes, one skin per set of
        joints and bind poses."""
        made: Dict[Any, int] = {}
        for index, skeleton, skin in self._skinned:
            nodes = self._joints.get(skeleton)
            if nodes is None:
                logger.warning(
                    f"usd_to_glb: {self._usd_path}: the skeleton {skeleton} stands under something hidden; "
                    f"{self._paths[index]} is written as it was bound."
                )
                continue
            inverse = np.swapaxes(skin.inverse_binds, 1, 2).astype(np.float32).reshape(-1, 16)  # column-major
            key = (skeleton, tuple(skin.joints), inverse.tobytes())
            if key not in made:
                skins = self._gltf.setdefault("skins", [])
                skins.append({
                    "name": skeleton.rsplit("/", 1)[-1],
                    "joints": [nodes[j] for j in skin.joints],
                    "inverseBindMatrices": self._accessor(inverse, "MAT4"),
                })
                made[key] = len(skins) - 1
            self._gltf["nodes"][index]["skin"] = made[key]

    def _write_clips(self) -> None:
        """Each take as a clip of its name, where anything moves in it. A
        skinned mesh stands where its joints do: its node's own motion moves
        what is under it alone."""
        kinds = {"translation": "VEC3", "rotation": "VEC4", "scale": "VEC3", "weights": "SCALAR"}
        for clip, channels in self._motion.clips().items():
            animation: Dict[str, Any] = {"name": clip, "samplers": [], "channels": []}
            for channel in channels:
                node = self._gltf["nodes"][channel.node]
                if "skin" in node and "children" not in node and channel.path != "weights":
                    continue
                values = channel.values.astype(np.float32)
                animation["samplers"].append({
                    "input": self._accessor(channel.seconds.astype(np.float32), "SCALAR", bounds=True, shared=True),
                    "output": self._accessor(
                        values.reshape(-1) if channel.path == "weights" else values, kinds[channel.path]
                    ),
                    "interpolation": "LINEAR",
                })
                target = {"node": channel.node, "path": channel.path}
                animation["channels"].append({"sampler": len(animation["samplers"]) - 1, "target": target})
            if animation["channels"]:
                self._gltf.setdefault("animations", []).append(animation)

    def _write_images(self) -> None:
        """Take in the materials the meshes wear, their maps embedded."""
        from pythontk.file_utils.mesh_convert._images import _Images
        from pythontk.img_utils._img_utils import ImgUtils

        gltf = self._gltf
        for key in ("materials", "textures", "samplers", "images", "extensionsUsed"):
            if self._document.get(key):
                gltf[key] = self._document[key]
        mime = _Images.IMAGE_MIME_TYPES
        blank = self._blank_images()
        for index, image in enumerate(gltf.get("images", [])):
            path = image.pop("uri")
            inner = path[:-1].rsplit("[", 1)[-1] if path.endswith("]") else path  # a package's own file
            extension = os.path.splitext(inner)[1].lower()
            raw = None
            if extension in mime:
                raw = self._asset_bytes(path)
                image["mimeType"] = mime[extension]
            else:
                file = self._asset_file(path, self._work)
                raw = _Images._reencode_as_png(file) if file else None
                image["mimeType"] = "image/png"
            if raw is None:
                logger.warning(f"usd_to_glb: the map {path} was not found or could not be read; written blank.")
                raw = ImgUtils.encode_png(blank.get(index, b"\xff\xff\xff"), 1, 1, channels=3)
                image["mimeType"] = "image/png"
            image["name"] = os.path.basename(inner)
            self._payloads.append(raw)
            gltf.setdefault("bufferViews", []).append({})
            image["bufferView"] = len(gltf["bufferViews"]) - 1

    def _blank_images(self) -> Dict[int, bytes]:
        """The color a missing map is written in, by image, where white would
        show: a normal map's flat, an emissive map's black. White elsewhere
        leaves the material its factors."""
        colors = {"normalTexture": b"\x80\x80\xff", "emissiveTexture": b"\x00\x00\x00"}
        textures = self._gltf.get("textures", [])
        return {
            textures[material[slot]["index"]].get("source"): color
            for material in self._gltf.get("materials", [])
            for slot, color in colors.items()
            if slot in material
        }

    def _punctual(self, prim: Any) -> Optional[Dict[str, Any]]:
        """The light *prim* states, as glTF's (``LightStatement.punctual``):
        its statement read back by the convention a USD's lights are written
        by (``UsdLightPass.statement_of``), each value with time samples read
        once (:meth:`_at`). None for a light no statement holds (a dome) or
        glTF has no form for (one with a surface)."""
        from pythontk.core_utils.engines.lighting.light_statement import LightStatement
        from pythontk.file_utils.usd.lights import UsdLightPass

        statement = UsdLightPass.statement_of(
            prim,
            self._meters,
            read=lambda attr: attr.Get(self._at(attr, self._sampled)),
        )
        return None if statement is None else LightStatement.punctual(statement)

    def _state_lights(self) -> set:
        """State each light node's light (:meth:`_punctual`) on its
        ``<node>_light`` child, as every delivery's GLB holds one
        (``_Lights.place``); return the paths of the prims stated."""
        lights, gltf = self._mc._lights, self._gltf
        taken = {node.get("name") for node in gltf["nodes"]}
        stated = set()
        for index, prim in self._lit:
            light = self._punctual(prim)
            if light is None:
                continue
            held = (
                gltf.setdefault("extensions", {})
                .setdefault(lights.GLTF_LIGHTS, {})
                .setdefault("lights", [])
            )
            held.append(light)
            lights.place(gltf, index, {"light": len(held) - 1}, taken)
            stated.add(str(prim.GetPath()))
        used = gltf.setdefault("extensionsUsed", [])
        if stated and lights.GLTF_LIGHTS not in used:
            used.append(lights.GLTF_LIGHTS)
        if not used:
            del gltf["extensionsUsed"]
        return stated

    def _say(self) -> None:
        """Name, once each, what the GLB leaves out or restates."""
        path = self._usd_path

        def few(names: Any) -> str:
            names = list(names)
            return ", ".join(names[:3]) + (
                f" and {len(names) - 3} more" if len(names) > 3 else ""
            )

        said = []
        if self._skipped:
            said.append(
                f"holds {', '.join(sorted(self._skipped))}: not carried (a node stands where each shape was)"
            )
        if self._cages:
            said.append(
                f"holds {', '.join(sorted(self._cages))} subdivision surfaces: each written as its control cage, not subdivided"
            )
        if self._sampled:
            first = list(self._sampled.get("first sample") or ())
            default = list(self._sampled.get("default") or ())
            said.append(
                f"changes {len(first) + len(default)} value(s) over time in a way this GLB does not, each written at its "
                f"default, or at its first sample where it has none: {few(first + default)}"
            )
        if self._motion.sheared:
            said.append(
                "moves node(s) with a shear, which glTF has no channel for, written without it: "
                + few(self._paths[node] for node in self._motion.sheared)
            )
        if self._skeletons.dual:
            said.append(
                f"skins by dual quaternions ({few(self._skeletons.dual)}): a glTF skin is linear, so a twisted joint pinches"
            )
        if self._skeletons.trimmed:
            said.append(
                f"has points more than four joints hold ({few(self._skeletons.trimmed)}): each keeps its strongest four, "
                "what a glTF reader reads"
            )
        if self._skeletons.inbetweens:
            said.append(
                f"has in-between shapes ({few(self._skeletons.inbetweens)}), not carried: a glTF target is one shape"
            )
        for line in said:
            logger.warning(f"usd_to_glb: {path} {line}.")

    def write(self, dst: str) -> Tuple[Dict[str, float], List[Tuple[str, str]]]:
        """Write the GLB at *dst*; ``({clip: seconds}, [(a light's name, its
        path and kind)])``: the takes, and the lights it leaves out."""
        from pxr import UsdLux

        gltf = self._gltf
        for top in self._stage.GetPseudoRoot().GetFilteredChildren(self._predicate):
            self._visit(top, None)
        self._write_skins()
        self._write_clips()
        self._write_images()
        if self._effects:
            carrier = gltf["nodes"][SceneRecords.glb_carrier(gltf, create=True)]
            places = self._mc._media.record_ids(gltf).places
            for curve in self._effects:
                node = curve["target"]
                curve.update(zip(("target", "target" + RecordSpec.PATH), (gltf["nodes"][node]["name"], [places[node][0]])))
            record = {"version": SceneRecords.VISIBILITY.version, "tracks": [], "curves": self._effects}
            carrier.setdefault("extras", {})[SceneRecords.VISIBILITY.key] = json.dumps(record)
        stated = set()
        if not self._still:
            stated = self._state_lights()  # after the images, whose pass sets the extensions used
            self._say()
        for key in ("meshes", "accessors"):
            if not gltf[key]:
                del gltf[key]

        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        edit = GlbEdit.new(dst, gltf)
        targets = [dict(v) for v in gltf.pop("bufferViews", [])]  # none at all when nothing is drawn
        GlbEdit.append_bin_views(edit, self._payloads)
        for placed, wanted in zip(gltf.get("bufferViews", []), targets):
            placed.update(wanted)
        GlbEdit.write(edit)
        spans = {clip: round((hi - lo) / self._motion.rate, 9) for clip, (lo, hi) in self._motion.takes.items()}
        # Every prim read: a light that has no node (an invisible one) is left out too.
        lights = [
            (str(prim.GetPath()), f"{prim.GetPath()} ({prim.GetTypeName()})")
            for prim in self._stage.Traverse(self._predicate)
            if prim.HasAPI(UsdLux.LightAPI) and str(prim.GetPath()) not in stated
        ]
        return spans, lights

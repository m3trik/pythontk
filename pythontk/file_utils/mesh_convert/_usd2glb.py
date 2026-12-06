# !/usr/bin/python
# coding=utf-8
"""USD -> GLB with no DCC in the loop: :meth:`MeshConvert.usd_to_glb`, the door
from a USD master to a web viewer, and to an engine's FBX import through
:meth:`MeshConvert.gltf_to_fbx` (``records=True``).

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
metallic wired other than as glTF reads them packed into one image). Static,
and meshes only: time samples (a value is read at its default, else at its
first sample), subdivision (a subdivision surface is its control cage),
skeletons, point instancers, other shapes (implicit ones, curves, points),
cameras, lights and records (``userProperties:`` values) are not carried, and
said once per file, each light and record by its path. The scratch a conversion writes
(the expanded LOD layers, the packed maps) is removed once the GLB is written.

Weighed (2026-12-02): ``usd2gltf`` (MIT; skips instance proxies, reads no
units or up axis, has no LODs, and maps a texture transform and a map's scale
wrongly), and a headless DCC importing the stage for its Scene Exporter (a
host to run, and the materials translated twice); NVIDIA's asset converter
needs Kit.
"""

import hashlib
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

#: glTF's buffer view targets.
_VERTICES, _INDICES = 34962, 34963

#: Z up onto Y up: y' = z, z' = -y (a rotation, never a mirror).
_Z_TO_Y = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)


class _UsdToGlb:
    """One stage's meshes as glTF arrays, and the GLB written from them."""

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
    def _triangles(counts: np.ndarray, left_handed: bool) -> Tuple[np.ndarray, np.ndarray]:
        """``(corners (T, 3), face of each)``: each polygon fanned into
        triangles of face-vertex corner indices, wound as glTF reads front
        faces (counter-clockwise); a polygon of fewer than three is dropped."""
        starts = np.cumsum(counts) - counts
        fans = np.maximum(counts - 2, 0)
        face = np.repeat(np.arange(len(counts)), fans)
        if not len(face):
            return np.zeros((0, 3), np.int64), face
        k = np.arange(len(face)) - np.repeat(np.cumsum(fans) - fans, fans) + 1
        a = starts[face]
        b, c = a + k, a + k + 1
        corners = np.stack([a, c, b] if left_handed else [a, b, c], axis=1)
        return corners, face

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
    def _local(cls, prim, read: Optional[Dict[str, Dict[str, None]]] = None) -> np.ndarray:
        """*prim*'s local transform (USD's row-vector matrix), each transform
        op read at its own time (:meth:`_at`)."""
        from pxr import Gf, UsdGeom

        matrix = Gf.Matrix4d(1.0)
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            matrix = op.GetOpTransform(cls._at(op.GetAttr(), read)) * matrix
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
    def _drawn(prim) -> bool:
        """Whether *prim* is drawn: visible, and of no guide or proxy purpose."""
        from pxr import UsdGeom

        if not prim.IsA(UsdGeom.Imageable):
            return True
        imageable = UsdGeom.Imageable(prim)
        return imageable.ComputeVisibility() != UsdGeom.Tokens.invisible and imageable.ComputePurpose() not in (
            UsdGeom.Tokens.guide,
            UsdGeom.Tokens.proxy,
        )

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

    @classmethod
    def _folded(cls, prim, children, read: Optional[Dict[str, Dict[str, None]]] = None) -> Any:
        """The mesh a transform holding nothing else carries -- its one child,
        unmoved and childless -- written as the transform's own (glTF's node
        holds its mesh; USD's asset structure puts it a level below), or None."""
        from pxr import UsdGeom

        if len(children) != 1 or not prim.IsA(UsdGeom.Xformable) or prim.IsA(UsdGeom.Mesh):
            return None
        child = children[0]
        # Its material subsets are the mesh's own; anything else under it is content.
        if not child.IsA(UsdGeom.Mesh) or any(not c.IsA(UsdGeom.Subset) for c in child.GetAllChildren()):
            return None
        if not cls._drawn(child):
            return None  # met on the walk, and left out there
        return child if np.allclose(cls._local(child, read), np.eye(4), atol=1e-12) else None

    @classmethod
    def _uv_sets(cls, stage, meshes) -> List[str]:
        """The texture-coordinate primvars the meshes hold, ``st`` first:
        ``TEXCOORD_n`` is the n-th, and the materials' readers are read in the
        same order (``UsdMaterials.read``'s *uv_sets*)."""
        from pxr import Sdf, UsdGeom

        found = set()
        for mesh in meshes:
            for primvar in UsdGeom.PrimvarsAPI(mesh).GetPrimvars():
                if primvar.GetTypeName() in (Sdf.ValueTypeNames.TexCoord2fArray, Sdf.ValueTypeNames.Float2Array):
                    found.add(primvar.GetPrimvarName())
        return sorted(found, key=lambda n: (n != "st", n))

    @classmethod
    def _parts(
        cls, prim, uv_sets: Sequence[str], read: Optional[Dict[str, Dict[str, None]]] = None
    ) -> List[Tuple[Any, Dict[str, np.ndarray], np.ndarray]]:
        """``[(bound material prim or None, attributes, triangle indices)]``,
        one per ``materialBind`` subset (and one for the faces none takes):
        each corner's attributes deduplicated into vertices; a face its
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
        corners, face_of = cls._triangles(counts, left)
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
        for n, name in enumerate(uv_sets):
            uv = cls._primvar(mesh, name, read)
            if uv is not None:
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
        table = np.column_stack([columns[k].reshape(len(indices), -1) for k in names])
        widths = [columns[k].reshape(len(indices), -1).shape[1] for k in names]
        for owner, faces in groups:
            chosen = corners[np.isin(face_of, faces)]
            if not len(chosen):
                continue
            rows, inverse = np.unique(table[chosen.reshape(-1)], axis=0, return_inverse=True)
            attributes, start = {}, 0
            for key, width in zip(names, widths):
                attributes[key] = rows[:, start : start + width]
                start += width
            material, _ = UsdShade.MaterialBindingAPI(owner).ComputeBoundMaterial()
            parts.append((material.GetPrim() if material else None, attributes, inverse.reshape(-1)))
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
    def usd_to_glb(cls, usd_path: str, dst: Optional[str] = None, lods: bool = True) -> str:
        """:meth:`MeshConvert.usd_to_glb`'s work. Its scratch -- the stage's
        LOD sets expanded (``UsdLayers.expand_lod_variants``), the maps packed
        for glTF -- is a scoped store, removed once the GLB is written and the
        stage released (kept, and said, when the conversion raises)."""
        from pythontk.file_utils.temp_artifacts import TempArtifacts
        from pythontk.file_utils.usd.layers import UsdLayers

        UsdLayers.resolve()
        source = str(usd_path)
        if not os.path.isfile(source):
            raise FileNotFoundError(f"no USD stage at {usd_path}")
        dst = dst or os.path.splitext(source)[0] + ".glb"
        with TempArtifacts.scoped("usd_to_glb") as scratch:
            work = scratch.dir_path()
            # The copies are written beside the root's, all inside the store.
            read = (UsdLayers.expand_lod_variants(source, os.path.join(work, "stage.usda")) if lods else None) or source
            return cls._convert(usd_path, read, dst, lods, work)

    @classmethod
    def _convert(cls, usd_path: str, read: str, dst: str, lods: bool, work: str) -> str:
        """The GLB at *dst* of the stage at *read* (*usd_path*'s, its LOD sets
        expanded where *lods*), its packed maps written into *work*. The stage
        lives in this call alone, so it is released when it returns."""
        from pythontk.file_utils.mesh_convert._images import _Images
        from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit
        from pythontk.file_utils.mesh_convert.glb.lods import GlbLods
        from pythontk.file_utils.usd.materials import UsdMaterials
        from pxr import Usd, UsdGeom, UsdLux, UsdShade, UsdSkel

        stage = Usd.Stage.Open(read)  # a layer pxr cannot read raises its Tf.ErrorException
        pack = cls._packer(work)
        sampled: Dict[str, Dict[str, None]] = {}  # how each value with time samples was read (_at)
        cages = set()  # the subdivision schemes written as their control cage
        predicate = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
        meshes = [p for p in stage.Traverse(predicate) if p.IsA(UsdGeom.Mesh)]
        uv_sets = cls._uv_sets(stage, [UsdGeom.Mesh(p) for p in meshes])
        drawn = {str(path) for p in meshes for path in p.GetPath().GetPrefixes()}
        def where(prim) -> str:
            """A prim's own path: an instance proxy's is its prototype's, so
            every placement of a part names the one prim."""
            return str(prim.GetPrimInPrototype().GetPath() if prim.IsInstanceProxy() else prim.GetPath())

        document: Dict[str, Any] = {}  # the materials the meshes wear, read as they bind them
        looks: Dict[str, Tuple[Optional[int], bool]] = {}  # material prim -> (index, its own doubleSided)
        sides: Dict[Tuple[str, bool], int] = {}  # (material prim, doubleSided written) -> index
        unworn: Dict[str, int] = {}  # material prim -> its material as read, until a mesh wears it

        def material_of(prim, double_sided: bool) -> Optional[int]:
            # By prim, not name: each asset of a composed stage may name its
            # own material alike; an instance's material is read once. USD
            # states doubleSided on the mesh, glTF on the material, so a look
            # worn both ways is written once per side: the first mesh to wear
            # it takes the material as read, sided as it needs, and only the
            # other side is a copy. No look glTF can state: glTF's default
            # material, double-sided where the mesh is.
            if prim is None:
                if not double_sided:
                    return None
                key = ("", True)
                if key not in sides:
                    document.setdefault("materials", []).append({"name": "default", "doubleSided": True})
                    sides[key] = len(document["materials"]) - 1
                return sides[key]
            path = where(prim)
            if path not in looks:
                index = UsdMaterials.read_material(prim, document, uv_sets, resolve=True, pack=pack)
                looks[path] = (index, bool(index is not None and document["materials"][index].get("doubleSided")))
                if index is not None:
                    unworn[path] = index
            index, own = looks[path]
            if index is None:
                return material_of(None, double_sided)
            key = (path, own or double_sided)
            if key not in sides:
                first = unworn.pop(path, None)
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

        gltf: Dict[str, Any] = {
            "asset": {"version": "2.0", "generator": "pythontk usd_to_glb"},
            "scene": 0,
            "scenes": [{"nodes": []}],
            "nodes": [],
            "meshes": [],
            "accessors": [],
        }
        payloads: List[bytes] = []

        def view(data: np.ndarray, target: int) -> int:
            payloads.append(np.ascontiguousarray(data).tobytes())
            gltf.setdefault("bufferViews", []).append({"target": target})  # placed on write
            return len(gltf["bufferViews"]) - 1

        def accessor(data: np.ndarray, kind: str, target: int, bounds: bool = False) -> int:
            entry = {
                "bufferView": view(data, target),
                "componentType": {np.dtype(np.float32): 5126, np.dtype(np.uint32): 5125, np.dtype(np.uint16): 5123}[data.dtype],
                "count": int(len(data)),
                "type": kind,
            }
            if bounds:
                entry["min"], entry["max"] = data.min(axis=0).tolist(), data.max(axis=0).tolist()
            gltf["accessors"].append(entry)
            return len(gltf["accessors"]) - 1

        mesh_cache: Dict[Any, Optional[int]] = {}

        def mesh_of(prim) -> Optional[int]:
            # Keyed before the mesh is read: a part placed a thousand times is
            # read once. What each placement binds is part of the key, since a
            # binding above an instance reaches the prims below it.
            owners = [prim] + [
                subset.GetPrim()
                for subset in UsdGeom.Subset.GetGeomSubsets(UsdGeom.Mesh(prim), UsdGeom.Tokens.face, "materialBind")
            ]
            bound = []
            for owner in owners:
                material = UsdShade.MaterialBindingAPI(owner).ComputeBoundMaterial()[0]
                bound.append(where(material.GetPrim()) if material else "")
            key = (where(prim), tuple(bound))
            if key in mesh_cache:
                return mesh_cache[key]
            parts = cls._parts(prim, uv_sets, sampled)
            scheme = UsdGeom.Mesh(prim).GetSubdivisionSchemeAttr().Get()  # uniform; catmullClark unauthored
            if parts and scheme != UsdGeom.Tokens.none:
                cages.add(str(scheme))
            double_sided = bool(UsdGeom.Mesh(prim).GetDoubleSidedAttr().Get())
            primitives = []
            for material, attributes, triangles in parts:
                entry: Dict[str, Any] = {"attributes": {}, "mode": 4}
                for name, rows in attributes.items():
                    kind = {2: "VEC2", 3: "VEC3"}[rows.shape[1]]
                    entry["attributes"][name] = accessor(rows.astype(np.float32), kind, _VERTICES, name == "POSITION")
                small = len(attributes["POSITION"]) < 65535
                entry["indices"] = accessor(triangles.astype(np.uint16 if small else np.uint32), "SCALAR", _INDICES)
                worn = material_of(material, double_sided)
                if worn is not None:
                    entry["material"] = worn
                primitives.append(entry)
            index = None
            if primitives:
                gltf["meshes"].append({"name": prim.GetName(), "primitives": primitives})
                index = len(gltf["meshes"]) - 1
            mesh_cache[key] = index
            return index

        conform = np.diag([UsdGeom.GetStageMetersPerUnit(stage)] * 3 + [1.0])
        if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z:
            conform = _Z_TO_Y @ conform
        skipped = set()

        def visit(prim, parent: Optional[int]) -> None:
            if prim.IsA(UsdShade.Material) or prim.IsA(UsdShade.Shader) or prim.IsA(UsdShade.NodeGraph) or prim.IsA(UsdGeom.Subset):
                return
            if (prim.IsA(UsdGeom.Scope) or not prim.GetTypeName()) and str(prim.GetPath()) not in drawn:
                return  # a scope of materials, or of nothing drawn: no node
            if not cls._drawn(prim):
                return
            if (
                prim.IsA(UsdGeom.PointInstancer)
                or prim.IsA(UsdSkel.Root)
                or prim.IsA(UsdSkel.Skeleton)
                or prim.IsA(UsdGeom.Camera)
                or (prim.IsA(UsdGeom.Gprim) and not prim.IsA(UsdGeom.Mesh))  # a shape, curves, points
            ):  # a light is named by its path below
                skipped.add(prim.GetTypeName())
            node: Dict[str, Any] = {"name": prim.GetDisplayName() or prim.GetName()}
            local = np.eye(4)
            if prim.IsA(UsdGeom.Xformable):
                local = cls._local(prim, sampled).T
            if parent is None:
                local = conform @ local
            if not np.allclose(local, np.eye(4), atol=1e-12):
                node["matrix"] = [float(v) for v in local.T.reshape(-1)]  # column-major
            children = list(prim.GetFilteredChildren(predicate))
            if lods:
                children = cls._falling_levels(children, predicate)
            shape = prim if prim.IsA(UsdGeom.Mesh) else cls._folded(prim, children, sampled)
            if shape is not None:
                mesh = mesh_of(shape)
                if mesh is not None:
                    node["mesh"] = mesh
                if shape is not prim:
                    children = []
            gltf["nodes"].append(node)
            index = len(gltf["nodes"]) - 1
            if parent is None:
                gltf["scenes"][0]["nodes"].append(index)
            else:
                gltf["nodes"][parent].setdefault("children", []).append(index)
            for child in children:
                visit(child, index)

        for top in stage.GetPseudoRoot().GetFilteredChildren(predicate):
            visit(top, None)
        if skipped:
            logger.warning(f"usd_to_glb: {usd_path} holds {', '.join(sorted(skipped))}: not carried (a node stands where each was).")
        # Lights and records (a ``userProperties:`` value: a host's custom
        # attribute, a data_export carrier's record) are named by path, every
        # prim read -- one under a scope that draws nothing has no node.
        lights, records = [], []
        for prim in stage.Traverse(predicate):
            if prim.HasAPI(UsdLux.LightAPI):
                lights.append(f"{prim.GetPath()} ({prim.GetTypeName()})")
            records.extend(str(a.GetPath()) for a in prim.GetAuthoredAttributes() if a.GetName().startswith("userProperties:"))
        if lights:
            logger.warning(f"usd_to_glb: {usd_path} holds lights, not carried: {', '.join(lights)}.")
        if records:
            logger.warning(f"usd_to_glb: {usd_path} holds records (userProperties), not carried: {', '.join(records)}.")
        if cages:
            logger.warning(f"usd_to_glb: {usd_path} holds {', '.join(sorted(cages))} subdivision surfaces: each written as its control cage, not subdivided.")
        if sampled:
            first = list(sampled.get("first sample", ()))
            logger.warning(
                f"usd_to_glb: {usd_path} has time samples; the GLB is static, each value read at its default"
                + (f", or at its first sample where it has none: {', '.join(first[:3])}{', ...' if len(first) > 3 else ''}" if first else "")
                + "."
            )

        for key in ("materials", "textures", "samplers", "images", "extensionsUsed"):
            if document.get(key):
                gltf[key] = document[key]
        mime = _Images.IMAGE_MIME_TYPES
        for image in gltf.get("images", []):
            path = image.pop("uri")
            inner = path[:-1].rsplit("[", 1)[-1] if path.endswith("]") else path  # a package's own file
            extension = os.path.splitext(inner)[1].lower()
            raw = None
            if extension in mime:
                raw = cls._asset_bytes(path)
                image["mimeType"] = mime[extension]
            else:
                file = cls._asset_file(path, work)
                raw = _Images._reencode_as_png(file) if file else None
                image["mimeType"] = "image/png"
            if raw is None:
                logger.warning(f"usd_to_glb: the map {path} was not found or could not be read; written blank.")
                raw = bytes.fromhex(
                    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
                    "0000000d4944415478da63fccfc0f01f0005050202b8bcf3ed0000000049454e44ae426082"
                )
                image["mimeType"] = "image/png"
            image["name"] = os.path.basename(inner)
            payloads.append(raw)
            gltf.setdefault("bufferViews", []).append({})
            image["bufferView"] = len(gltf["bufferViews"]) - 1
        for key in ("meshes", "accessors"):
            if not gltf[key]:
                del gltf[key]

        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        edit = GlbEdit.new(dst, gltf)
        targets = [dict(v) for v in gltf.pop("bufferViews", [])]  # none at all when nothing is drawn
        GlbEdit.append_bin_views(edit, payloads)
        for placed, wanted in zip(gltf.get("bufferViews", []), targets):
            placed.update(wanted)
        if lods:
            GlbLods.apply(gltf)
        GlbEdit.write(edit)
        return dst

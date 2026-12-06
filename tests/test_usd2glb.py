# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.file_utils.mesh_convert._usd2glb`` --
``MeshConvert.usd_to_glb``: a USD stage written as a GLB, its materials read
back by ``UsdMaterials``. Needs ``pxr`` (skipped
without it; ``test_usd_layers`` fails under CI instead); the Khronos validator
skips locally and fails in CI when absent (``conftest.gltf_validator``)."""

import json
import os
import shutil
import struct
import unittest

import numpy as np

import pythontk as ptk
from conftest import gltf_validator
from pythontk.file_utils.usd.layers import UsdLayers

_HAVE = UsdLayers.available()
_HERE = os.path.dirname(os.path.abspath(__file__))

#: A valid 1 x 1 PNG.
PNG_BYTES = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fccfc0f01f0005050202b8bcf3ed0000000049454e44ae426082"
)

#: Z up onto glTF's Y up (y' = z, z' = -y), centimeters to meters.
_TO_GLTF = np.diag([0.01, 0.01, 0.01, 1.0]) @ np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float
)


def _png(rgba):
    """A valid 1 x 1 PNG of *rgba* (four bytes)."""
    import zlib

    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\x00" + bytes(rgba))) + chunk(b"IEND", b"")


def _out_dir(name):
    path = os.path.join(_HERE, "temp_tests", f"usd_glb_{name}")
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


def _read_glb(path):
    """``(gltf, bin)`` of the GLB at *path*."""
    with open(path, "rb") as fh:
        data = fh.read()
    json_len = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20 : 20 + json_len])
    rest = data[20 + json_len :]
    blob = rest[8 : 8 + struct.unpack("<I", rest[:4])[0]] if len(rest) >= 8 else b""
    return gltf, blob


def _accessor(gltf, blob, index):
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    dtype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[acc["componentType"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return np.frombuffer(blob, dtype, acc["count"] * width, start).reshape(acc["count"], width)


def _node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T  # column-major
    m = np.eye(4)
    if "scale" in node:
        m = np.diag(list(node["scale"]) + [1.0]) @ m
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        r = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        rot = np.eye(4)
        rot[:3, :3] = r
        m = rot @ m
    if "translation" in node:
        t = np.eye(4)
        t[:3, 3] = node["translation"]
        m = t @ m
    return m


def _worlds(gltf):
    """``{node name: world matrix}`` (a name met twice keeps a list)."""
    out = {}

    def walk(index, parent):
        node = gltf["nodes"][index]
        world = parent @ _node_matrix(node)
        out.setdefault(node.get("name"), []).append((index, world))
        for child in node.get("children", []):
            walk(child, world)

    for root in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    return out


def _usd_world(prim):
    from pxr import Usd, UsdGeom

    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array(m, float).T


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestStage(unittest.TestCase):
    """A hand-built stage: Z up in centimeters, a quad and a triangle split
    by a material subset, face-varying UVs, an instanced prototype placed
    twice, a LOD set, and a textured material written by ``UsdMaterials``."""

    @classmethod
    def setUpClass(cls):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

        cls.out = _out_dir("stage")
        os.makedirs(os.path.join(cls.out, "textures"))
        with open(os.path.join(cls.out, "textures", "albedo.png"), "wb") as fh:
            fh.write(PNG_BYTES)
        cls.path = os.path.join(cls.out, "scene.usda")
        stage = Usd.Stage.CreateNew(cls.path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 0.01)
        root = UsdGeom.Xform.Define(stage, "/root")
        stage.SetDefaultPrim(root.GetPrim())
        root.AddTranslateOp().Set(Gf.Vec3d(100, 0, 0))

        box = UsdGeom.Mesh.Define(stage, "/root/box")
        box.AddTranslateOp().Set(Gf.Vec3d(0, 0, 50))
        box.CreatePointsAttr([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0), (20, 0, 0)])
        box.CreateFaceVertexCountsAttr([4, 3])
        box.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 1, 4, 2])
        box.CreateNormalsAttr([(0, 0, 1)] * 5)
        box.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        st = UsdGeom.PrimvarsAPI(box).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray([(0, 0), (1, 0), (1, 1), (0, 1), (0.25, 0.75), (1, 0), (1, 1)]))
        for name, faces in (("painted", [0]), ("plain", [1])):
            UsdGeom.Subset.CreateGeomSubset(box, name, UsdGeom.Tokens.face, Vt.IntArray(faces), "materialBind")
        UsdGeom.Subset.SetFamilyType(box, "materialBind", UsdGeom.Tokens.partition)

        proto = stage.CreateClassPrim("/prototypes")
        UsdGeom.Xform.Define(stage, "/prototypes/bolt")
        bolt = UsdGeom.Mesh.Define(stage, "/prototypes/bolt/mesh")
        bolt.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        bolt.CreateFaceVertexCountsAttr([3])
        bolt.CreateFaceVertexIndicesAttr([0, 1, 2])
        for name, x in (("bolt_a", 0), ("bolt_b", 30)):
            placed = UsdGeom.Xform.Define(stage, f"/root/{name}")
            placed.AddTranslateOp().Set(Gf.Vec3d(x, 0, 0))
            placed.GetPrim().GetReferences().AddInternalReference(proto.GetPath().AppendChild("bolt"))
            placed.GetPrim().SetInstanceable(True)

        UsdGeom.Xform.Define(stage, "/root/cap")
        for level, counts in (("cap_LOD0", [3, 3]), ("cap_LOD1", [3])):  # the triangles fall
            cap = UsdGeom.Mesh.Define(stage, f"/root/cap/{level}")
            cap.CreatePointsAttr([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)])
            cap.CreateFaceVertexCountsAttr(counts)
            cap.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3][: sum(counts)])
        stage.GetRootLayer().Save()
        UsdLayers.author_lod_variants(
            cls.path, [{"group": "cap", "levels": ["cap_LOD0", "cap_LOD1"], "variants": ["LOD0", "LOD1"]}]
        )

        document = {
            "asset": {"version": "2.0"},
            "images": [{"uri": "./textures/albedo.png"}],
            "textures": [{"source": 0}],
            "materials": [
                {"name": "painted", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.4}},
                {"name": "plain", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.2, 0.3, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.2}},
            ],
        }
        ptk.UsdMaterials.write(cls.path, document)
        stage = Usd.Stage.Open(cls.path)
        for name in ("painted", "plain"):
            subset = stage.GetPrimAtPath(f"/root/box/{name}")
            UsdShade.MaterialBindingAPI.Apply(subset).Bind(UsdShade.Material(stage.GetPrimAtPath(f"/root/mtl/{name}")))
        stage.GetRootLayer().Save()

        cls.glb = ptk.MeshConvert.usd_to_glb(cls.path, os.path.join(cls.out, "scene.glb"))
        cls.gltf, cls.bin = _read_glb(cls.glb)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def _mesh_of(self, name):
        (index, _), *_ = _worlds(self.gltf)[name]
        return self.gltf["meshes"][self.gltf["nodes"][index]["mesh"]]

    def test_the_khronos_validator_passes_it(self):
        report = ptk.GltfValidator.validate(self.glb, executable=gltf_validator())
        self.assertEqual(report["issues"]["numErrors"], 0, ptk.GltfValidator.messages(report))
        self.assertEqual(report["issues"]["numWarnings"], 0, ptk.GltfValidator.messages(report))

    def test_every_prim_stands_where_the_stage_puts_it_in_meters_y_up(self):
        from pxr import Usd

        stage = Usd.Stage.Open(self.path)
        worlds = _worlds(self.gltf)
        for name, path in (("root", "/root"), ("box", "/root/box"), ("bolt_a", "/root/bolt_a"), ("bolt_b", "/root/bolt_b")):
            (_, world), = worlds[name]
            np.testing.assert_allclose(world, _TO_GLTF @ _usd_world(stage.GetPrimAtPath(path)), atol=1e-9, err_msg=name)

    def test_a_polygon_is_triangles_wound_toward_its_normals(self):
        mesh = self._mesh_of("box")
        triangles = 0
        for primitive in mesh["primitives"]:
            points = _accessor(self.gltf, self.bin, primitive["attributes"]["POSITION"])
            normals = _accessor(self.gltf, self.bin, primitive["attributes"]["NORMAL"])
            faces = _accessor(self.gltf, self.bin, primitive["indices"]).reshape(-1, 3)
            winding = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
            self.assertTrue((np.einsum("ij,ij->i", winding, normals[faces[:, 0]]) > 0).all())
            triangles += len(faces)
        self.assertEqual(triangles, 3)  # the quad's two and the triangle

    def test_each_subset_is_a_primitive_wearing_its_material(self):
        mesh = self._mesh_of("box")
        names = sorted(self.gltf["materials"][p["material"]]["name"] for p in mesh["primitives"])
        self.assertEqual(names, ["painted", "plain"])

    def test_uvs_are_flipped_to_gltfs_top_left_origin(self):
        mesh = self._mesh_of("box")
        plain = next(p for p in mesh["primitives"] if self.gltf["materials"][p["material"]]["name"] == "plain")
        uvs = {tuple(np.round(uv, 6)) for uv in _accessor(self.gltf, self.bin, plain["attributes"]["TEXCOORD_0"])}
        self.assertEqual(uvs, {(0.25, 0.25), (1.0, 1.0), (1.0, 0.0)})

    def test_instances_share_one_mesh(self):
        worlds = _worlds(self.gltf)
        meshes = {self.gltf["nodes"][worlds[name][0][0]]["mesh"] for name in ("bolt_a", "bolt_b")}
        self.assertEqual(len(meshes), 1)  # the prototype's mesh, folded into each placement's node

    def test_an_instanced_part_wearing_its_own_look_is_one_mesh(self):
        """A prototype that carries its own material (an asset's Looks inside
        it) placed twice is one mesh, not one per placement (2026-12-04
        review: the cache keyed it by each placement's proxy path of the
        material, so each placement read and wrote it again)."""
        from pxr import Usd, UsdGeom, UsdShade

        path = os.path.join(self.out, "own_look.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.Xform.Define(stage, "/root")
        stage.CreateClassPrim("/proto")
        material = UsdShade.Material.Define(stage, "/proto/Looks/Steel")
        surface = UsdShade.Shader.Define(stage, "/proto/Looks/Steel/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        body = UsdGeom.Mesh.Define(stage, "/proto/body")
        body.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        body.CreateFaceVertexCountsAttr([3])
        body.CreateFaceVertexIndicesAttr([0, 1, 2])
        UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(material)
        for name in ("a", "b"):
            placed = UsdGeom.Xform.Define(stage, f"/root/{name}").GetPrim()
            placed.GetReferences().AddInternalReference("/proto")
            placed.SetInstanceable(True)
        stage.GetRootLayer().Save()
        gltf, _ = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "own_look.glb")))
        self.assertEqual(len(gltf["meshes"]), 1)
        self.assertEqual(len(gltf["materials"]), 1)

    def test_an_instanced_mesh_is_read_once(self):
        """A part placed many times costs one read of its mesh, not one per placement."""
        from unittest import mock

        from pythontk.file_utils.mesh_convert._usd2glb import _UsdToGlb

        read = []
        original = _UsdToGlb._parts.__func__

        def counted(cls, prim, uv_sets, *rest):
            read.append(prim.GetName())
            return original(cls, prim, uv_sets, *rest)

        with mock.patch.object(_UsdToGlb, "_parts", classmethod(counted)):
            ptk.MeshConvert.usd_to_glb(self.path, os.path.join(self.out, "counted.glb"))
        self.assertEqual(read.count("mesh"), 1, read)  # the bolt prototype's mesh, placed twice

    def test_a_lod_set_is_an_msft_lod_group(self):
        (index, _), = _worlds(self.gltf)["cap_LOD0"]
        lod = self.gltf["nodes"][index]["extensions"]["MSFT_lod"]["ids"]
        self.assertEqual([self.gltf["nodes"][i]["name"] for i in lod], ["cap_LOD1"])
        self.assertIn("MSFT_lod", self.gltf.get("extensionsUsed", []))

    def test_placements_of_one_name_each_keep_their_lod_group(self):
        """A CAD placement's displayName is its record's name, which an
        assembly's placements of one part often share: each keeps its own
        MSFT_lod group (2026-12-04 review: both shipped every level drawn)."""
        from pxr import Gf, Usd, UsdGeom

        path = os.path.join(self.out, "same_names.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/asm")
        for k in range(2):
            placed = UsdGeom.Xform.Define(stage, f"/asm/screw_{k}")
            placed.AddTranslateOp().Set(Gf.Vec3d(5 * k, 0, 0))
            placed.GetPrim().SetDisplayName("Screw M4")
            group = UsdGeom.Xform.Define(stage, f"/asm/screw_{k}/screw").GetPrim()
            variants = group.GetVariantSets().AddVariantSet("LOD")
            for number, counts in enumerate(([3, 3], [3])):  # the triangles fall
                variants.AddVariant(f"LOD{number}")
                variants.SetVariantSelection(f"LOD{number}")
                with variants.GetVariantEditContext():
                    level = UsdGeom.Mesh.Define(stage, f"/asm/screw_{k}/screw/screw_LOD{number}")
                    level.CreatePointsAttr([(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)])
                    level.CreateFaceVertexCountsAttr(counts)
                    level.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3][: sum(counts)])
            variants.SetVariantSelection("LOD0")
        stage.GetRootLayer().Save()
        gltf, _ = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "same_names.glb")))
        lod0 = [n for n in gltf["nodes"] if n.get("name") == "screw_LOD0"]
        self.assertEqual(len(lod0), 2)
        self.assertTrue(all("MSFT_lod" in n.get("extensions", {}) for n in lod0), lod0)

    def test_an_empty_stage_is_a_valid_glb(self):
        """A stage drawing nothing is a GLB of its nodes alone, with none of
        the empty arrays glTF forbids (2026-12-04 review: an empty
        ``bufferViews``)."""
        from pxr import Usd, UsdGeom

        path = os.path.join(self.out, "empty.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.Xform.Define(stage, "/root")
        stage.GetRootLayer().Save()
        glb = ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "empty.glb"))
        gltf, _ = _read_glb(glb)
        self.assertEqual([key for key, value in gltf.items() if value == []], [])
        report = ptk.GltfValidator.validate(glb, executable=gltf_validator())
        self.assertEqual(report["issues"]["numErrors"], 0, ptk.GltfValidator.messages(report))

    def test_a_stage_not_there_or_not_usd_raises(self):
        """No file is a FileNotFoundError (2026-12-04 review: pxr's error came
        through a check that never ran); a file pxr cannot read raises pxr's
        own error, a RuntimeError, as ``UsdLayers`` documents."""
        with self.assertRaises(FileNotFoundError):
            ptk.MeshConvert.usd_to_glb(os.path.join(self.out, "missing.usda"))
        damaged = os.path.join(self.out, "damaged.usda")
        with open(damaged, "w", encoding="utf-8") as fh:
            fh.write("#usda 1.0\n(\n    not usd\n")
        with self.assertRaises(RuntimeError):
            ptk.MeshConvert.usd_to_glb(damaged, os.path.join(self.out, "damaged.glb"))

    def test_a_shape_that_is_no_mesh_is_said(self):
        """Only meshes are carried: an implicit shape or curves stand as an
        empty node, and the conversion says so (2026-12-04 review: dropped
        silently)."""
        from pxr import Usd, UsdGeom

        path = os.path.join(self.out, "shapes.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.Xform.Define(stage, "/root")
        UsdGeom.Cube.Define(stage, "/root/box")
        UsdGeom.BasisCurves.Define(stage, "/root/wire")
        stage.GetRootLayer().Save()
        with self.assertLogs("pythontk.file_utils.mesh_convert._usd2glb", "WARNING") as said:
            ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "shapes.glb"))
        self.assertIn("BasisCurves, Cube", " ".join(said.output))

    def test_a_double_sided_mesh_wears_its_material_double_sided(self):
        """USD states doubleSided on the mesh, glTF on the material: each mesh
        wears its look as it is sided, the look written once per side worn,
        and a double-sided mesh of no look wears glTF's default double-sided
        (2026-12-04 review: ignored, so a thin part's back faces were culled)."""
        from pxr import Usd, UsdGeom, UsdShade

        path = os.path.join(self.out, "sided.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.Xform.Define(stage, "/root")
        material = UsdShade.Material.Define(stage, "/root/Looks/Sheet")
        surface = UsdShade.Shader.Define(stage, "/root/Looks/Sheet/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        for name, double, bound in (("fin", True, True), ("plate", False, True), ("rib", True, False), ("web", True, True)):
            mesh = UsdGeom.Mesh.Define(stage, f"/root/{name}")
            mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            mesh.CreateDoubleSidedAttr(double)
            if bound:
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        stage.GetRootLayer().Save()
        gltf, _ = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "sided.glb")))
        worn = {}
        for mesh in gltf["meshes"]:
            material = gltf["materials"][mesh["primitives"][0]["material"]]
            worn[mesh["name"]] = (material.get("name"), material.get("doubleSided", False))
        self.assertEqual(
            worn,
            {"fin": ("Sheet", True), "plate": ("Sheet", False), "rib": ("default", True), "web": ("Sheet", True)},
        )
        self.assertEqual(len(gltf["materials"]), 3)

    def test_a_look_worn_only_double_sided_is_written_once(self):
        """The look as read was written, then a double-sided copy beside it, so
        a look every mesh wears double-sided (a DCC's export default) left an
        unused single-sided material in the GLB; and a mesh bound to a look
        glTF cannot state (no UsdPreviewSurface) lost its double side
        (2026-12-04 release review)."""
        from pxr import Usd, UsdGeom, UsdShade

        path = os.path.join(self.out, "sided_once.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.Xform.Define(stage, "/root")
        sheet = UsdShade.Material.Define(stage, "/root/Looks/Sheet")
        surface = UsdShade.Shader.Define(stage, "/root/Looks/Sheet/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        sheet.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        bare = UsdShade.Material.Define(stage, "/root/Looks/Bare")  # no surface glTF can read
        for name, look in (("fin", sheet), ("web", sheet), ("vane", bare)):
            mesh = UsdGeom.Mesh.Define(stage, f"/root/{name}")
            mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            mesh.CreateDoubleSidedAttr(True)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
        stage.GetRootLayer().Save()
        gltf, _ = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "sided_once.glb")))
        worn = {}
        for mesh in gltf["meshes"]:
            material = gltf["materials"][mesh["primitives"][0]["material"]]
            worn[mesh["name"]] = (material.get("name"), material.get("doubleSided", False))
        self.assertEqual(worn, {"fin": ("Sheet", True), "web": ("Sheet", True), "vane": ("default", True)})
        self.assertEqual(
            sorted((m.get("name"), m.get("doubleSided", False)) for m in gltf["materials"]),
            [("Sheet", True), ("default", True)],
            "each material written is worn",
        )

    def test_each_mesh_wears_its_own_material_of_a_shared_name(self):
        """Each asset of a composed stage may name its material alike (two
        Looks/Metal): each mesh wears its own (2026-12-04 review: both wore
        the first). A look no mesh wears is left out, with its maps."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        path = os.path.join(self.out, "same_material_names.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        for asset, rgb in (("A", (1, 0, 0)), ("B", (0, 0, 1)), ("C", (0, 1, 0))):
            material = UsdShade.Material.Define(stage, f"/{asset}/Looks/Metal")
            surface = UsdShade.Shader.Define(stage, f"/{asset}/Looks/Metal/surface")
            surface.CreateIdAttr("UsdPreviewSurface")
            surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
            if asset == "C":
                continue  # a look no mesh wears
            body = UsdGeom.Mesh.Define(stage, f"/{asset}/{asset.lower()}_body")
            body.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
            body.CreateFaceVertexCountsAttr([3])
            body.CreateFaceVertexIndicesAttr([0, 1, 2])
            UsdShade.MaterialBindingAPI.Apply(body.GetPrim()).Bind(material)
        stage.GetRootLayer().Save()
        gltf, _ = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "same_material_names.glb")))
        worn = {
            mesh["name"]: gltf["materials"][mesh["primitives"][0]["material"]]["pbrMetallicRoughness"]["baseColorFactor"][:3]
            for mesh in gltf["meshes"]
        }
        self.assertEqual(worn, {"a_body": [1.0, 0.0, 0.0], "b_body": [0.0, 0.0, 1.0]})
        self.assertEqual(len(gltf["materials"]), 2)

    def test_the_materials_are_what_usd_materials_reads_their_maps_embedded(self):
        painted = next(m for m in self.gltf["materials"] if m["name"] == "painted")
        texture = self.gltf["textures"][painted["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
        image = self.gltf["images"][texture["source"]]
        self.assertNotIn("uri", image)
        self.assertEqual(image["mimeType"], "image/png")
        view = self.gltf["bufferViews"][image["bufferView"]]
        self.assertEqual(bytes(self.bin[view.get("byteOffset", 0) : view.get("byteOffset", 0) + view["byteLength"]]), PNG_BYTES)
        plain = next(m for m in self.gltf["materials"] if m["name"] == "plain")
        np.testing.assert_allclose(plain["pbrMetallicRoughness"]["baseColorFactor"], [0.1, 0.2, 0.3, 1.0], atol=1e-6)

    def test_a_hidden_mesh_under_its_own_transform_is_not_drawn(self):
        """The fold of a lone mesh into its transform reads the mesh's own
        visibility, as a mesh met on the walk is read."""
        from pxr import Usd, UsdGeom

        path = os.path.join(self.out, "hidden.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/holder")
        mesh = UsdGeom.Mesh.Define(stage, "/holder/mesh")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        UsdGeom.Imageable(mesh).MakeInvisible()
        stage.GetRootLayer().Save()
        gltf, _ = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "hidden.glb")))
        self.assertFalse(gltf.get("meshes"))

    def _card_package(self, name):
        """``(package, map bytes)``: a ``.usdz`` of one card wearing one map,
        which the package alone holds."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils

        folder = os.path.join(self.out, f"{name}_pkg")
        os.makedirs(os.path.join(folder, "textures"))
        teal = _png((0, 128, 128, 255))
        with open(os.path.join(folder, "textures", "teal.png"), "wb") as fh:
            fh.write(teal)
        path = os.path.join(folder, f"{name}.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/root")
        stage.SetDefaultPrim(root.GetPrim())
        mesh = UsdGeom.Mesh.Define(stage, "/root/card")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            [(0, 0), (1, 0), (0, 1)]
        )
        stage.GetRootLayer().Save()
        ptk.UsdMaterials.write(
            path,
            {
                "images": [{"uri": "./textures/teal.png"}],
                "textures": [{"source": 0}],
                "materials": [{"name": "teal", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            },
        )
        stage = Usd.Stage.Open(path)
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/root/card")).Bind(
            UsdShade.Material(stage.GetPrimAtPath("/root/mtl/teal"))
        )
        stage.GetRootLayer().Save()
        del stage
        package = os.path.join(self.out, f"{name}.usdz")
        self.assertTrue(UsdUtils.CreateNewUsdzPackage(path, package))
        shutil.rmtree(folder)  # the package alone holds the map now
        return package, teal

    def _one_image(self, glb):
        """The bytes of the one image *glb* holds."""
        gltf, blob = _read_glb(glb)
        (image,) = gltf["images"]
        view = gltf["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        return bytes(blob[start : start + view["byteLength"]])

    def test_a_packages_maps_are_read_out_of_the_package(self):
        """A ``.usdz`` holds its maps inside it: no file on disk to open."""
        package, teal = self._card_package("card")
        self.assertEqual(self._one_image(ptk.MeshConvert.usd_to_glb(package, os.path.join(self.out, "card.glb"))), teal)

    def test_a_packages_maps_are_read_where_the_library_opens_no_asset(self):
        """USD 23.11's Python resolver binds no ``OpenAsset``: the map is read
        straight out of the package (2026-12-05: a host on that library wrote
        every packaged map blank)."""
        from unittest import mock

        from pxr import Ar

        package, teal = self._card_package("card_old")
        bare = type("Resolver", (), {})()  # the resolver as that library binds it
        with mock.patch.object(Ar, "GetResolver", return_value=bare):
            glb = ptk.MeshConvert.usd_to_glb(package, os.path.join(self.out, "card_old.glb"))
        self.assertEqual(self._one_image(glb), teal)

    def test_a_scope_holding_nothing_drawn_is_no_node(self):
        self.assertNotIn("mtl", {n.get("name") for n in self.gltf["nodes"]})  # the materials' scope

    def test_the_source_is_left_as_it_was(self):
        from pxr import Usd

        stage = Usd.Stage.Open(self.path)
        self.assertTrue(stage.GetPrimAtPath("/root/cap").GetVariantSets().HasVariantSet("LOD"))


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestWhatTheStageStates(unittest.TestCase):
    """Values the stage states that the GLB must follow or say: time samples,
    holes, subdivision, and the scratch a conversion leaves."""

    def setUp(self):
        import tempfile

        self.out = tempfile.mkdtemp(prefix="usd_glb_states_")
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)

    def _stage(self, name):
        from pxr import Usd, UsdGeom

        path = os.path.join(self.out, f"{name}.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/root")
        return stage, path

    @staticmethod
    def _mesh(stage, path, points=((0, 0, 0), (1, 0, 0), (0, 1, 0)), counts=(3,), indices=(0, 1, 2), scheme="none"):
        from pxr import UsdGeom

        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(list(points))
        mesh.CreateFaceVertexCountsAttr(list(counts))
        mesh.CreateFaceVertexIndicesAttr(list(indices))
        mesh.CreateSubdivisionSchemeAttr(scheme)
        return mesh

    def _convert(self, path, name):
        return ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, f"{name}.glb"))

    def test_points_held_only_as_time_samples_are_read_at_the_first(self):
        """A mesh whose points are sampled and have no default read as nothing at
        the default time, so the mesh vanished (an empty node)."""
        stage, path = self._stage("sampled_points")
        mesh = self._mesh(stage, "/root/flag")
        points = mesh.GetPointsAttr()
        points.Clear()
        points.Set([(0, 0, 0), (2, 0, 0), (0, 2, 0)], 10.0)
        points.Set([(0, 0, 0), (4, 0, 0), (0, 4, 0)], 20.0)
        stage.GetRootLayer().Save()
        with self.assertLogs("pythontk.file_utils.mesh_convert._usd2glb", "WARNING") as said:
            gltf, blob = _read_glb(self._convert(path, "sampled_points"))
        (mesh_entry,) = gltf.get("meshes", [])
        position = _accessor(gltf, blob, mesh_entry["primitives"][0]["attributes"]["POSITION"])
        self.assertEqual(sorted(map(tuple, position.tolist())), [(0.0, 0.0, 0.0), (0.0, 2.0, 0.0), (2.0, 0.0, 0.0)])
        self.assertIn("first sample", " ".join(said.output))

    def test_a_transform_held_only_as_time_samples_is_read_at_the_first(self):
        """A sampled translate with no default read as identity; one with a
        default still reads its default."""
        from pxr import Gf, UsdGeom

        stage, path = self._stage("sampled_xform")
        sampled = UsdGeom.Xform.Define(stage, "/root/sampled")
        translate = sampled.AddTranslateOp()
        translate.Set(Gf.Vec3d(3, 0, 0), 1.0)
        translate.Set(Gf.Vec3d(9, 0, 0), 24.0)
        self._mesh(stage, "/root/sampled/part")
        both = UsdGeom.Xform.Define(stage, "/root/both")
        translate = both.AddTranslateOp()
        translate.Set(Gf.Vec3d(0, 5, 0))
        translate.Set(Gf.Vec3d(0, 7, 0), 1.0)
        self._mesh(stage, "/root/both/part")
        stage.GetRootLayer().Save()
        gltf, _ = _read_glb(self._convert(path, "sampled_xform"))
        worlds = _worlds(gltf)
        (_, world), = worlds["sampled"]
        np.testing.assert_allclose(world[:3, 3], [3, 0, 0], atol=1e-9)
        (_, world), = worlds["both"]
        np.testing.assert_allclose(world[:3, 3], [0, 5, 0], atol=1e-9)

    def test_faces_listed_as_holes_are_not_drawn(self):
        stage, path = self._stage("holes")
        mesh = self._mesh(stage, "/root/plate", points=((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), counts=(3, 3), indices=(0, 1, 2, 0, 2, 3))
        mesh.CreateHoleIndicesAttr([1])
        stage.GetRootLayer().Save()
        gltf, blob = _read_glb(self._convert(path, "holes"))
        (primitive,) = gltf["meshes"][0]["primitives"]
        self.assertEqual(len(_accessor(gltf, blob, primitive["indices"])), 3)  # one triangle

    def test_a_subdivision_surface_is_said_once(self):
        """Written as its control cage, and said once per conversion, as what
        the GLB does not carry is said; a polygonal mesh says nothing."""
        stage, path = self._stage("subdivided")
        self._mesh(stage, "/root/smooth_a", scheme="catmullClark")
        self._mesh(stage, "/root/smooth_b", scheme="catmullClark")
        self._mesh(stage, "/root/hard")
        stage.GetRootLayer().Save()
        with self.assertLogs("pythontk.file_utils.mesh_convert._usd2glb", "WARNING") as said:
            gltf, _ = _read_glb(self._convert(path, "subdivided"))
        self.assertEqual(len(gltf["meshes"]), 3)  # each its cage
        lines = [line for line in said.output if "catmullClark" in line]
        self.assertEqual(len(lines), 1, said.output)
        self.assertIn("control cage", lines[0])

    def test_each_light_and_record_left_out_is_named_once(self):
        """The GLB carries no light and no record (a ``userProperties:``
        value): each is named by its path, once per conversion -- a light
        under a scope that draws nothing included (2026-12-04: a light was
        said only by its kind, one under such a scope and every record not
        at all)."""
        from pxr import Sdf, UsdGeom, UsdLux

        stage, path = self._stage("lights_records")
        self._mesh(stage, "/root/box")
        UsdLux.SphereLight.Define(stage, "/root/key")
        UsdGeom.Scope.Define(stage, "/lights")
        UsdLux.DistantLight.Define(stage, "/lights/sun")
        carrier = UsdGeom.Xform.Define(stage, "/data_export").GetPrim()
        carrier.CreateAttribute("userProperties:shots", Sdf.ValueTypeNames.String).Set("{}")
        stage.GetPrimAtPath("/root/box").CreateAttribute("userProperties:part_id", Sdf.ValueTypeNames.Int).Set(7)
        stage.GetRootLayer().Save()
        with self.assertLogs("pythontk.file_utils.mesh_convert._usd2glb", "WARNING") as said:
            self._convert(path, "lights_records")
        text = "\n".join(said.output)
        for name in ("/root/key", "/lights/sun", "/data_export.userProperties:shots", "/root/box.userProperties:part_id"):
            self.assertEqual(text.count(name), 1, f"{name}: {said.output}")
        self.assertIn("SphereLight", text)
        self.assertIn("DistantLight", text)

    def test_the_expanded_copy_of_a_layered_stage_is_removed(self):
        """Each conversion of a stage with LOD sets left the whole expanded copy
        of its layers in the temp folder."""
        from unittest import mock

        stage, path = self._stage("lods")
        from pxr import UsdGeom

        UsdGeom.Xform.Define(stage, "/root/cap")
        self._mesh(stage, "/root/cap/cap_LOD0", points=((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)), counts=(3, 3), indices=(0, 1, 2, 0, 2, 3))
        self._mesh(stage, "/root/cap/cap_LOD1")
        stage.GetRootLayer().Save()
        UsdLayers.author_lod_variants(path, [{"group": "cap", "levels": ["cap_LOD0", "cap_LOD1"], "variants": ["LOD0", "LOD1"]}])
        made = []
        original = UsdLayers.expand_lod_variants.__func__

        def spied(cls, *args, **kwargs):
            made.append(original(cls, *args, **kwargs))
            return made[-1]

        with mock.patch.object(UsdLayers, "expand_lod_variants", classmethod(spied)):
            gltf, _ = _read_glb(self._convert(path, "lods"))
        self.assertIn("MSFT_lod", gltf.get("extensionsUsed", []))
        (expanded,) = made
        self.assertTrue(expanded)
        self.assertFalse(os.path.exists(expanded), "the expanded copy was left in temp")
        stem = os.path.splitext(expanded)[0]
        folder = os.path.dirname(expanded)
        if os.path.isdir(folder):
            self.assertEqual([n for n in os.listdir(folder) if n.startswith(os.path.basename(stem))], [])


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestMetallicRoughness(unittest.TestCase):
    """glTF reads roughness from G and metallic from B of ONE texture, each
    times its factor; a surface wired any other way keeps its look: its maps
    packed into one image, a constant side carried by its factor (2026-12-04
    review: one map was bound as both, its factors read off its scale)."""

    def setUp(self):
        import tempfile

        self.out = tempfile.mkdtemp(prefix="usd_glb_mr_")
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)

    def _map(self, name, rgba):
        path = os.path.join(self.out, name)
        with open(path, "wb") as fh:
            fh.write(_png(rgba))
        return path

    def _look(self, name, package=False, **wiring):
        """The GLB of one triangle wearing a UsdPreviewSurface whose inputs are
        *wiring*'s: each ``(map, output)`` read through a texture, or a constant.
        *package* converts the stage's ``.usdz``, which alone holds the maps."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils

        path = os.path.join(self.out, f"{name}.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/root")
        mesh = UsdGeom.Mesh.Define(stage, "/root/card")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            [(0, 0), (1, 0), (0, 1)]
        )
        material = UsdShade.Material.Define(stage, "/root/Looks/Look")
        surface = UsdShade.Shader.Define(stage, "/root/Looks/Look/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        reader = UsdShade.Shader.Define(stage, "/root/Looks/Look/uv")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        st = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        for input_name, wired in wiring.items():
            if isinstance(wired, tuple):
                file, output = wired
                texture = UsdShade.Shader.Define(stage, f"/root/Looks/Look/{input_name}_map")
                texture.CreateIdAttr("UsdUVTexture")
                texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
                texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
                texture.CreateOutput(output, Sdf.ValueTypeNames.Float)
                surface.CreateInput(input_name, Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(), output)
            else:
                surface.CreateInput(input_name, Sdf.ValueTypeNames.Float).Set(wired)
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        stage.GetRootLayer().Save()
        if package:
            del stage, material, surface, reader, mesh
            layer, path = path, os.path.join(self.out, f"{name}.usdz")
            self.assertTrue(UsdUtils.CreateNewUsdzPackage(layer, path))
            for loose in os.listdir(self.out):
                if loose.endswith(".png"):
                    os.remove(os.path.join(self.out, loose))  # the package alone holds the maps now
        return ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, f"{name}.glb"))

    def _rendered(self, glb):
        """``(roughness, metallic)`` a glTF viewer draws at the texel: each
        factor times its channel of the metallicRoughnessTexture (G, B)."""
        import io

        from PIL import Image

        gltf, blob = _read_glb(glb)
        (material,) = gltf["materials"]
        pbr = material["pbrMetallicRoughness"]
        g = b = 1.0
        if "metallicRoughnessTexture" in pbr:
            image = gltf["images"][gltf["textures"][pbr["metallicRoughnessTexture"]["index"]]["source"]]
            view = gltf["bufferViews"][image["bufferView"]]
            start = view.get("byteOffset", 0)
            with Image.open(io.BytesIO(blob[start : start + view["byteLength"]])) as im:
                _, g, b = (c / 255.0 for c in im.convert("RGB").getpixel((0, 0)))
        return pbr.get("roughnessFactor", 1.0) * g, pbr.get("metallicFactor", 1.0) * b

    def test_separate_roughness_and_metallic_maps_are_packed_into_one(self):
        rough = self._map("rough.png", (64, 0, 255, 255))  # read through r
        metal = self._map("metal.png", (192, 0, 0, 255))  # read through r
        glb = self._look("separate", roughness=(rough, "r"), metallic=(metal, "r"))
        roughness, metallic = self._rendered(glb)
        self.assertAlmostEqual(roughness, 64 / 255.0, delta=1.5 / 255.0)
        self.assertAlmostEqual(metallic, 192 / 255.0, delta=1.5 / 255.0)

    def test_separate_maps_inside_a_package_are_packed_too(self):
        """A delivery package holds its maps inside it: the pack reads them
        there (2026-12-05: none was a file, so both maps were left out)."""
        self._map("rough.png", (64, 0, 255, 255))
        self._map("metal.png", (192, 0, 0, 255))
        glb = self._look("packaged", package=True, roughness=("./rough.png", "r"), metallic=("./metal.png", "r"))
        roughness, metallic = self._rendered(glb)
        self.assertAlmostEqual(roughness, 64 / 255.0, delta=1.5 / 255.0)
        self.assertAlmostEqual(metallic, 192 / 255.0, delta=1.5 / 255.0)

    def test_a_roughness_map_over_a_constant_dielectric_stays_dielectric(self):
        rough = self._map("rough.png", (64, 0, 255, 255))  # read through r; its b is full
        glb = self._look("dielectric", roughness=(rough, "r"), metallic=0.0)
        roughness, metallic = self._rendered(glb)
        self.assertAlmostEqual(roughness, 64 / 255.0, delta=1.5 / 255.0)
        self.assertEqual(metallic, 0.0)

    def test_a_metallic_map_keeps_its_constant_roughness(self):
        metal = self._map("metal.png", (10, 50, 180, 255))  # read through b; its g is 50
        glb = self._look("metal_map", roughness=0.3, metallic=(metal, "b"))
        roughness, metallic = self._rendered(glb)
        self.assertAlmostEqual(roughness, 0.3, delta=1.5 / 255.0)
        self.assertAlmostEqual(metallic, 180 / 255.0, delta=1.5 / 255.0)


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestEngineDoor(unittest.TestCase):
    """The GLB's FBX for an engine: ``gltf_to_fbx(records=True)`` states the
    GLB's materials as the ``materials`` record on a root ``data_export``
    carrier, its maps embedded under the names the record gives them --
    what a reader of the carrier's records takes."""

    @classmethod
    def setUpClass(cls):
        TestStage.setUpClass()
        cls.out = TestStage.out
        cls.fbx = ptk.MeshConvert.gltf_to_fbx(TestStage.glb, os.path.join(cls.out, "scene.fbx"), records=True, manifest=False)

    @classmethod
    def tearDownClass(cls):
        TestStage.tearDownClass()

    def test_the_materials_record_rides_a_root_carrier(self):
        record = ptk.FbxMedia.records(self.fbx, ["materials"]).get("materials")
        self.assertIsNotNone(record)
        # A reader refuses a record its declared shape refuses: glTF leaves a
        # default unsaid, the record states it.
        self.assertEqual(ptk.SceneRecords.problems("materials", record), [])
        self.assertEqual(sorted(m["name"] for m in record["materials"]), ["painted", "plain"])

    def test_each_map_the_record_names_is_embedded_by_that_name(self):
        record = ptk.FbxMedia.record(self.fbx, "materials")
        embedded = {e["name"].lower() for e in ptk.FbxMedia.embedded(self.fbx)}
        named = [i["uri"] for i in record["images"]]
        self.assertEqual(named, ["albedo.png"])  # the map's own name: the record states its role
        for uri in named:
            self.assertEqual(os.path.basename(uri), uri)  # a file name, no folder
            self.assertIn(uri.lower(), embedded)

    def test_without_records_nothing_is_carried(self):
        plain = ptk.MeshConvert.gltf_to_fbx(TestStage.glb, os.path.join(self.out, "plain.fbx"), manifest=False)
        self.assertEqual(ptk.FbxMedia.records(plain, ["materials"]), {})


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestCadAsset(unittest.TestCase):
    """The real case: a CAD import's layered USD asset reaches a GLB with every
    placement, its instancing, its LOD levels and its color zones."""

    @classmethod
    def setUpClass(cls):
        if not ptk.CadImport.available():
            raise unittest.SkipTest("needs OpenCascade (pythontk[cad])")
        from test_cad_import import _build_fixture

        cls.out = _out_dir("cad")
        step = _build_fixture(os.path.join(cls.out, "product.step"))
        record = ptk.CadImport.convert(step, os.path.join(cls.out, "converted"), profiles=("realtime", "hero"))
        with open(record, encoding="utf-8") as fh:
            cls.record = json.load(fh)
        cls.interface = ptk.UsdAsset.write(record, dst=os.path.join(cls.out, "asset"))
        cls.glb = ptk.MeshConvert.usd_to_glb(cls.interface, os.path.join(cls.out, "product.glb"))
        cls.gltf, cls.bin = _read_glb(cls.glb)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def test_the_khronos_validator_passes_it(self):
        report = ptk.GltfValidator.validate(self.glb, executable=gltf_validator())
        self.assertEqual(report["issues"]["numErrors"], 0, ptk.GltfValidator.messages(report))
        self.assertEqual(report["issues"]["numWarnings"], 0, ptk.GltfValidator.messages(report))

    def test_every_placement_is_a_node_named_as_the_record_names_it(self):
        names = {n.get("name") for n in self.gltf["nodes"]}
        for node in self.record["nodes"]:
            self.assertIn(node["name"], names)

    def test_a_repeated_part_is_one_mesh_and_each_level_a_lod(self):
        screws = [n for n in self.gltf["nodes"] if n.get("name") == "Screw_M4_LOD0"]
        self.assertEqual(len(screws), 4)
        self.assertEqual(len({n["mesh"] for n in screws}), 1)
        self.assertTrue(all("MSFT_lod" in n.get("extensions", {}) for n in screws))

    def test_a_part_of_several_zones_is_one_mesh_on_its_levels_node(self):
        """A mesh's material subsets are its children in USD: the level's node
        still holds the mesh, a primitive per zone."""
        housing = [n for n in self.gltf["nodes"] if n.get("name") == "Housing_LOD0"]
        self.assertEqual(len(housing), 1)
        self.assertEqual(len(self.gltf["meshes"][housing[0]["mesh"]]["primitives"]), 2)

    def test_a_level_that_draws_no_fewer_triangles_is_left_out(self):
        """A flat-sided part tessellates alike at every chord: its second level
        would draw over its first (``merge_glb_lods``' rule, a mesher's floor)."""
        record = {p["id"]: p for p in self.record["parts"]}["Housing"]
        counts = [m["triangles"] for m in record["meshes"]]
        self.assertEqual(len(set(counts)), 1, counts)  # the fixture's premise
        names = [n.get("name") for n in self.gltf["nodes"]]
        self.assertNotIn("Housing_LOD1", names)
        drawn = {i for scene in self.gltf["scenes"] for i in scene["nodes"]}
        pending = list(drawn)
        while pending:
            for child in self.gltf["nodes"][pending.pop()].get("children", []):
                drawn.add(child)
                pending.append(child)
        lower = {i for n in self.gltf["nodes"] for i in n.get("extensions", {}).get("MSFT_lod", {}).get("ids", [])}
        self.assertEqual(drawn | lower, set(range(len(self.gltf["nodes"]))))  # no node left unreached

    def test_the_color_zones_are_its_materials(self):
        colors = {tuple(round(c, 4) for c in m["pbrMetallicRoughness"]["baseColorFactor"][:3]) for m in self.gltf["materials"]}
        self.assertTrue({(0.5, 0.5, 0.55), (0.1, 0.3, 0.9), (0.8, 0.1, 0.1)} <= colors, colors)


if __name__ == "__main__":
    unittest.main()

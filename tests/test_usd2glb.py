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
from conftest import by_name, gltf_validator
from pythontk.file_utils.usd.layers import UsdLayers

_HAVE = UsdLayers.available()
_HERE = os.path.dirname(os.path.abspath(__file__))

#: A valid 1 x 1 PNG.
PNG_BYTES = ptk.ImgUtils.encode_png(bytes((255, 0, 0, 255)), 1, 1)

#: Z up onto glTF's Y up (y' = z, z' = -y), centimeters to meters.
_TO_GLTF = np.diag([0.01, 0.01, 0.01, 1.0]) @ np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float
)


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


def _usd_world(prim, time=None):
    from pxr import Usd, UsdGeom

    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default() if time is None else time)
    return np.array(m, float).T


def _posed(gltf, blob, clip, seconds):
    """*gltf* with each node as its clip *clip* holds it *seconds* in, the way
    a glTF player reads it (LINEAR, a rotation's shorter arc; STEP)."""
    import copy

    out = copy.deepcopy(gltf)
    (animation,) = [a for a in gltf.get("animations", []) if a["name"] == clip]
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        times = _accessor(gltf, blob, sampler["input"])[:, 0].astype(float)
        values = _accessor(gltf, blob, sampler["output"]).astype(float)
        target = channel["target"]
        if target["path"] not in ("translation", "rotation", "scale", "weights"):
            continue
        if target["path"] == "weights":
            values = values.reshape(len(times), -1)
        i = int(np.clip(np.searchsorted(times, seconds + 1e-7, side="right") - 1, 0, len(times) - 1))
        value = values[i]
        if sampler.get("interpolation", "LINEAR") == "LINEAR" and i + 1 < len(times) and seconds > times[i]:
            u = (seconds - times[i]) / (times[i + 1] - times[i])
            if target["path"] == "rotation":
                value = np.array(ptk.Quaternion.slerp(values[i], values[i + 1], u))
            else:
                value = values[i] + (values[i + 1] - values[i]) * u
        out["nodes"][target["node"]][target["path"]] = value.tolist()
    return out


def _span(gltf, blob, clip):
    """``(first, last)`` key time of the clip *clip*."""
    (animation,) = [a for a in gltf["animations"] if a["name"] == clip]
    times = [_accessor(gltf, blob, s["input"])[:, 0] for s in animation["samplers"]]
    return min(float(t[0]) for t in times), max(float(t[-1]) for t in times)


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

    def test_a_face_that_turns_inward_covers_no_more_than_it_does(self):
        # A fan from a window frame's first corner filled its window (2026-12-07).
        from pxr import Usd, UsdGeom

        for orientation in ("rightHanded", "leftHanded"):
            with self.subTest(orientation):
                path = os.path.join(self.out, f"frame_{orientation}.usda")
                stage = Usd.Stage.CreateNew(path)
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                mesh = UsdGeom.Mesh.Define(stage, "/frame")
                mesh.CreatePointsAttr(
                    [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0), (1, 3, 0), (3, 3, 0), (3, 1, 0), (1, 1, 0), (9, 0, 0), (9, 4, 0)]
                )
                mesh.CreateFaceVertexCountsAttr([4, 8])
                mesh.CreateFaceVertexIndicesAttr([1, 8, 9, 2, 0, 1, 2, 3, 4, 5, 6, 7])
                mesh.CreateOrientationAttr(orientation)
                stage.GetRootLayer().Save()
                gltf, held = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.splitext(path)[0] + ".glb"))
                primitive = gltf["meshes"][0]["primitives"][0]
                points = np.array(_accessor(gltf, held, primitive["attributes"]["POSITION"]), float)
                a, b, c = points[np.array(_accessor(gltf, held, primitive["indices"])).reshape(-1, 3)].transpose(1, 0, 2)
                areas = np.cross(b - a, c - a) @ [0, 0, -0.5 if orientation == "leftHanded" else 0.5]
                self.assertGreaterEqual(areas.min(), -1e-9)
                self.assertAlmostEqual(areas.sum(), 20 + 9, places=5)

    def test_the_first_uv_set_is_known_by_the_names_it_goes_by(self):
        # USD keeps no order: sorted by name, a set "lightmap" came before the "map1" every map is read through.
        from pxr import Gf, Sdf, Usd, UsdGeom

        path = os.path.join(self.out, "sets.usda")
        stage = Usd.Stage.CreateNew(path)
        mesh = UsdGeom.Mesh.Define(stage, "/wall")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        for name, u in (("lightmap", 0.75), ("map1", 0.25)):
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(name, Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set([Gf.Vec2f(u, 0)] * 3)
        stage.GetRootLayer().Save()
        gltf, held = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "sets.glb")))
        attributes = gltf["meshes"][0]["primitives"][0]["attributes"]
        firsts = [float(_accessor(gltf, held, attributes[f"TEXCOORD_{n}"])[0][0]) for n in (0, 1)]
        self.assertEqual(firsts, [0.25, 0.75])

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

    def test_a_mesh_a_scene_names_keeps_its_node(self):
        """A lone mesh is written as its transform's own only where its name
        says nothing the transform's does not (a shape's: ``mesh``, the
        transform's name, that name and ``Shape``). A group holding one named
        object lost the object, and a record or a sheet naming it found
        nothing. Added: 2026-12-06"""
        from pxr import Usd, UsdGeom

        path = os.path.join(self.out, "named.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        for holder, child in (("a", "mesh"), ("b", "b"), ("c", "cShape"), ("d", "Geom"), ("door", "door_panel"), ("grp", "lid")):
            UsdGeom.Xform.Define(stage, f"/{holder}")
            mesh = UsdGeom.Mesh.Define(stage, f"/{holder}/{child}")
            mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        stage.GetRootLayer().Save()
        gltf, _ = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "named.glb")))
        drawn = [n["name"] for n in gltf["nodes"] if "mesh" in n]
        self.assertEqual(drawn, ["a", "b", "c", "d", "door_panel", "lid"])
        self.assertTrue({"door", "grp"} <= {n["name"] for n in gltf["nodes"]})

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

    def test_a_mesh_named_for_its_transform_is_the_transforms_own_beside_others(self):
        """A part with parts under it is one object, as an FBX holds it: its mesh
        stood a level below it, where nothing naming the part found it.
        Fixed: 2026-12-07."""
        from pxr import Usd, UsdGeom

        path = os.path.join(self.out, "parts.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        meshes = ("body/bodyShape", "body/lid", "pCube1/pCubeShape1", "pCube1/knob", "Can/Can", "Can/tab")
        for where in meshes + ("grp/mesh", "grp/other"):  # the last two: objects of their own
            UsdGeom.Xform.Define(stage, "/" + where.split("/")[0])
            mesh = UsdGeom.Mesh.Define(stage, "/" + where)
            mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        stage.GetRootLayer().Save()
        gltf, _ = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "parts.glb")))
        held = {n["name"]: ("mesh" in n, [gltf["nodes"][c]["name"] for c in n.get("children", ())]) for n in gltf["nodes"]}
        self.assertEqual(
            held,
            {
                "body": (True, ["lid"]),
                "lid": (True, []),
                "pCube1": (True, ["knob"]),
                "knob": (True, []),
                "Can": (True, ["tab"]),
                "tab": (True, []),
                "grp": (False, ["mesh", "other"]),
                "mesh": (True, []),
                "other": (True, []),
            },
        )

    def test_data_the_file_says_is_its_parents_is_one_node_with_it(self):
        """Whatever it is named, a mesh, and a camera with something on it, as an FBX of the scene holds both."""
        from pxr import Usd, UsdGeom

        path = os.path.join(self.out, "stated.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        for holder in ("Crate", "Eye"):
            UsdGeom.Xform.Define(stage, f"/{holder}")
            UsdGeom.Xform.Define(stage, f"/{holder}/{holder}_tab")
        mesh = UsdGeom.Mesh.Define(stage, "/Crate/Cube_001")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        UsdGeom.Camera.Define(stage, "/Eye/lens")
        stage.GetRootLayer().Save()
        ptk.UsdObjects.mark(path, ["/Crate/Cube_001", "/Eye/lens"])
        gltf, _ = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "stated.glb")))
        held = {n["name"]: ("mesh" in n, "camera" in n) for n in gltf["nodes"]}
        self.assertEqual(
            held, {"Crate": (True, False), "Crate_tab": (False, False), "Eye": (False, True), "Eye_tab": (False, False)}
        )

    def test_a_mesh_that_lights_keeps_its_own_axes(self):
        """A light's node is turned (below); geometry that lights, a mesh light, is its points, and they are in its axes."""
        from pxr import Usd, UsdGeom, UsdLux

        path = os.path.join(self.out, "panel.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        mesh = UsdGeom.Mesh.Define(stage, "/panel")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdLux.MeshLightAPI.Apply(mesh.GetPrim())
        stage.GetRootLayer().Save()
        gltf, _ = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "panel.glb")))
        (node,) = gltf["nodes"]
        self.assertIn("mesh", node)
        self.assertNotIn("rotation", node)

    def test_a_lights_node_shines_along_its_own_minus_y_as_an_fbxs_does(self):
        """Which is how a delivered GLB's readers take one (a shadow record names its sun by node), the light itself
        on its ``<node>_light`` child, turned to glTF's -Z, as a GLB converted from an FBX holds it.
        What hangs under the light stands where it did, moving or not."""
        from pxr import Gf, Usd, UsdGeom, UsdLux

        path = os.path.join(self.out, "sun.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 0.01)
        stage.SetTimeCodesPerSecond(24)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(24)
        turn = UsdGeom.Xform.Define(stage, "/sun").AddRotateXYZOp()
        for time, angle in ((0, 0.0), (24, 40.0)):
            turn.Set(Gf.Vec3f(-50, 35, angle), time)
        UsdLux.DistantLight.Define(stage, "/sun/sunData")
        held = UsdGeom.Xform.Define(stage, "/sun/held")
        held.AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
        spin = held.AddRotateXYZOp()
        for time, angle in ((0, 0.0), (24, 90.0)):
            spin.Set(Gf.Vec3f(10, angle, 30), time)
        UsdGeom.Xform.Define(stage, "/sun/held/tip").AddTranslateOp().Set(Gf.Vec3d(0, 5, 0))
        stage.GetRootLayer().Save()
        ptk.UsdObjects.mark(path, ["/sun/sunData"])
        gltf, blob = _read_glb(ptk.MeshConvert.usd_to_glb(path, os.path.join(self.out, "sun.glb")))
        self.assertEqual({n["name"] for n in gltf["nodes"]}, {"sun", "sun_light", "held", "tip"})
        (clip,) = (a["name"] for a in gltf["animations"])
        for time in (0, 12, 24):  # 12 is filled in between keys, a turn its own way in each format
            near = 0.02 if time == 12 else 1e-5
            worlds = _worlds(_posed(gltf, blob, clip, time / 24.0))
            for name, prim in (("sun", "/sun"), ("sun_light", "/sun"), ("held", "/sun/held"), ("tip", "/sun/held/tip")):
                (_, got), = worlds[name]
                want = _TO_GLTF @ _usd_world(stage.GetPrimAtPath(prim), time)
                np.testing.assert_allclose(got[:3, 3], want[:3, 3], atol=near * 0.1, err_msg=f"{name} at {time}")
                if name.startswith("sun"):
                    axis = (0, -1, 0) if name == "sun" else (0, 0, -1)
                    got, want = got[:3, :3] @ axis, want[:3, :3] @ (0, 0, -1)
                    np.testing.assert_allclose(got / np.linalg.norm(got), want / np.linalg.norm(want), atol=near)
                else:
                    np.testing.assert_allclose(got[:3, :3], want[:3, :3], atol=near, err_msg=f"{name} at {time}")

    def _card_package(self, name):
        """``(package, map bytes)``: a ``.usdz`` of one card wearing one map,
        which the package alone holds."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils

        folder = os.path.join(self.out, f"{name}_pkg")
        os.makedirs(os.path.join(folder, "textures"))
        teal = ptk.ImgUtils.encode_png(bytes((0, 128, 128, 255)), 1, 1)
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

    def test_each_light_left_out_is_named_once(self):
        """A light glTF has no form for (one with a surface, a dome) is named
        by its path, once per conversion -- one under a scope that draws
        nothing included (2026-12-04: a light was said only by its kind, and
        one under such a scope not at all); a light it states is not
        (2026-12-08: every light was left out). A ``userProperties:`` value
        is the node's own."""
        from pxr import Sdf, UsdGeom, UsdLux

        stage, path = self._stage("lights")
        self._mesh(stage, "/root/box")
        UsdLux.SphereLight.Define(stage, "/root/key")
        UsdLux.DomeLight.Define(stage, "/root/sky")
        UsdGeom.Scope.Define(stage, "/lights")
        UsdLux.DistantLight.Define(stage, "/lights/sun")
        UsdLux.RectLight.Define(stage, "/lights/panel")
        stage.GetPrimAtPath("/root/box").CreateAttribute("userProperties:part_id", Sdf.ValueTypeNames.Int).Set(7)
        stage.GetRootLayer().Save()
        with self.assertLogs("pythontk.file_utils.mesh_convert._usd2glb", "INFO") as said:
            gltf, _ = _read_glb(self._convert(path, "lights"))
        text = "\n".join(said.output)
        for name in ("/root/sky", "/lights/panel"):
            self.assertEqual(text.count(name), 1, f"{name}: {said.output}")
        for name in ("/root/key", "/lights/sun"):
            self.assertNotIn(name, text)
        self.assertIn("DomeLight", text)
        self.assertIn("RectLight", text)
        self.assertNotIn("part_id", text)
        self.assertEqual(
            sorted(light["name"] for light in gltf["extensions"]["KHR_lights_punctual"]["lights"]), ["key", "sun"]
        )
        (box,) = [n for n in gltf["nodes"] if n.get("name") == "box"]
        self.assertEqual(box["extras"], {"part_id": 7})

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


class _StageCase(unittest.TestCase):
    """A stage built by hand, its GLB, and the two held against each other."""

    def setUp(self):
        import tempfile

        self.out = tempfile.mkdtemp(prefix="usd_glb_motion_")
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)

    def _stage(self, name="scene", rate=24.0, span=(0, 48), unit=0.01, up="Z"):
        from pxr import Usd, UsdGeom

        path = os.path.join(self.out, f"{name}.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, up)
        UsdGeom.SetStageMetersPerUnit(stage, unit)
        stage.SetTimeCodesPerSecond(rate)
        stage.SetFramesPerSecond(rate)
        if span:
            stage.SetStartTimeCode(span[0])
            stage.SetEndTimeCode(span[1])
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/root").GetPrim())
        return stage, path

    _mesh = staticmethod(TestWhatTheStageStates._mesh)

    @staticmethod
    def _records(stage, **records):
        from pxr import Sdf, UsdGeom

        carrier = UsdGeom.Xform.Define(stage, "/root/data_export").GetPrim()
        for key, value in records.items():
            carrier.CreateAttribute(f"userProperties:{key}", Sdf.ValueTypeNames.String).Set(json.dumps(value))

    def _shots(self, **shots):
        """An ``animation`` record of ``name=(start, end)`` frames at 24 fps."""
        return {
            "version": ptk.SceneRecords.SHOTS.version,
            "fps": 24.0,
            "shots": [
                {"clip": name, "description": "", "metadata": {}, "start": a / 24.0, "end": b / 24.0}
                for name, (a, b) in shots.items()
            ],
        }

    def _glb(self, stage, path, **kwargs):
        stage.GetRootLayer().Save()
        glb = ptk.MeshConvert.usd_to_glb(path, os.path.splitext(path)[0] + ".glb", **kwargs)
        self.glb = glb
        return _read_glb(glb)

    def _valid(self):
        # A skinned mesh stays under the parts it belongs to, as an FBX's GLB
        # keeps it: a player leaves its parents' transforms out, so it stands right.
        report = ptk.GltfValidator.validate(self.glb, executable=gltf_validator())
        said = [m for m in ptk.GltfValidator.messages(report) if "NODE_SKINNED_MESH" not in m]
        self.assertEqual(said, [])

    def _follows(self, gltf, blob, stage, clip, codes, prims, atol=1e-5, space=_TO_GLTF):
        """Each of *prims* stands in *clip* where the stage puts it at each of
        *codes* (the clip starts at the first)."""
        rate = stage.GetTimeCodesPerSecond()
        for code in codes:
            worlds = _worlds(_posed(gltf, blob, clip, (code - codes[0]) / rate))
            for path in prims:
                prim = stage.GetPrimAtPath(path)
                (_, world), = worlds[prim.GetName()]
                np.testing.assert_allclose(world, space @ _usd_world(prim, code), atol=atol, err_msg=f"{path} at {code}")


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestMotion(_StageCase):
    """What moves: each shot a clip of its name starting at 0, every node where
    the stage puts it at that time."""

    def test_each_shot_is_a_clip_of_its_name_from_zero(self):
        from pxr import Gf, UsdGeom

        stage, path = self._stage()
        arm = UsdGeom.Xform.Define(stage, "/root/arm")
        slide, turn = arm.AddTranslateOp(), arm.AddRotateXYZOp()
        for code, x, r in ((0, 0, (0, 0, 0)), (10, 50, (0, 170, 40)), (24, 50, (90, 170, 40)), (48, 10, (200, -60, 0))):
            slide.Set(Gf.Vec3d(x, 5, 0), code)
            turn.Set(Gf.Vec3f(*r), code)
        self._mesh(stage, "/root/arm/hand").AddTranslateOp().Set(Gf.Vec3d(0, 0, 30))
        self._records(stage, animation=self._shots(Open=(0, 24), Close=(24, 48)))
        gltf, blob = self._glb(stage, path)
        self.assertEqual([a["name"] for a in gltf["animations"]], ["Open", "Close"])
        for clip, codes in (("Open", range(0, 25)), ("Close", range(24, 49))):
            first, last = _span(gltf, blob, clip)
            self.assertEqual(first, 0.0)
            self.assertAlmostEqual(last, 1.0, places=6)
            self._follows(gltf, blob, stage, clip, list(codes), ["/root/arm", "/root/arm/hand"])
        # The animation record is the GLB's own: a clip has no place on a timeline.
        record = ptk.SceneRecords.glb_block(ptk.MeshConvert.GlbEdit.read(self.glb).gltf, ptk.SceneRecords.SHOTS)
        self.assertEqual([s["clip"] for s in record["shots"]], ["Open", "Close"])
        self.assertFalse({"start", "end"} & {key for shot in record["shots"] for key in shot})
        self._valid()

    def test_a_shot_ends_on_the_frame_its_seconds_round_to(self):
        """A record states seconds: 1022 frames at 30 a second are 1022.0000000000001
        back, a hair past the sample at 1022, and the clip ended on two keys at one
        time (12 of the validator's errors on a real delivery). Added: 2026-12-06"""
        from pxr import Gf, UsdGeom

        stage, path = self._stage(rate=30.0, span=(982, 1022))
        slide = UsdGeom.Xform.Define(stage, "/root/arm").AddTranslateOp()
        for code in (982, 1000, 1022):
            slide.Set(Gf.Vec3d(code - 982, 0, 0), code)
        shots = self._shots(Open=(982, 1022))
        shots["fps"], shots["shots"][0]["start"], shots["shots"][0]["end"] = 30.0, 982 / 30.0, 1022 / 30.0
        self._records(stage, animation=shots)
        gltf, blob = self._glb(stage, path)
        (sampler,) = gltf["animations"][0]["samplers"]
        self.assertEqual(gltf["accessors"][sampler["input"]]["count"], 3)
        self._valid()

    def test_samples_closer_than_the_file_can_tell_apart_are_one_key(self):
        """A GLB states time as a 32-bit float: half an hour in, two samples a
        ten-thousandth of a frame apart are one time, the later its state."""
        from pxr import Gf, UsdGeom

        stage, path = self._stage(span=(0, 50000))
        slide = UsdGeom.Xform.Define(stage, "/root/arm").AddTranslateOp()
        for code, x in ((0, 0), (47999.9999, 5), (48000, 80), (50000, 80)):
            slide.Set(Gf.Vec3d(x, 0, 0), code)
        gltf, blob = self._glb(stage, path)
        self._valid()
        self._follows(gltf, blob, stage, ptk.MeshConvert.DEFAULT_CLIP_NAME, [0, 48000, 50000], ["/root/arm"])

    def test_a_prim_that_takes_no_parents_transform_stands_where_it_says(self):
        """``!resetXformStack!``: what a host writes for an object that inherits no
        transform. glTF has no such node, so it stands at the scene's root."""
        from pxr import Gf, UsdGeom

        stage, path = self._stage()
        carry = UsdGeom.Xform.Define(stage, "/root/carry").AddTranslateOp()
        carry.Set(Gf.Vec3d(100, 0, 0), 0)
        carry.Set(Gf.Vec3d(300, 50, 0), 48)
        free = self._mesh(stage, "/root/carry/free")
        free.SetResetXformStack(True)
        slide = free.AddTranslateOp()
        slide.Set(Gf.Vec3d(5, 6, 7), 0)
        slide.Set(Gf.Vec3d(9, 6, 7), 48)
        self._mesh(stage, "/root/carry/free/on_it").AddTranslateOp().Set(Gf.Vec3d(0, 0, 10))
        gltf, blob = self._glb(stage, path)
        self._follows(
            gltf, blob, stage, ptk.MeshConvert.DEFAULT_CLIP_NAME, [0, 20, 48], ["/root/carry", "/root/carry/free", "/root/carry/free/on_it"]
        )

    def test_a_scale_over_a_slide_moves_as_the_stage_does_between_samples(self):
        """An animated scale outside an animated translate (or scale) is their
        product, which no straight line between two samples is. Added: 2026-12-06"""
        from pxr import Gf

        stage, path = self._stage()
        for name, inner in (("slid", "AddTranslateOp"), ("sized", "AddScaleOp")):
            part = self._mesh(stage, f"/root/{name}")
            outer, op = part.AddScaleOp(opSuffix="outer"), getattr(part, inner)()
            kind = Gf.Vec3d if inner == "AddTranslateOp" else Gf.Vec3f
            for code, size, value in ((0, 1, 1), (24, 3, 5), (48, 3, 2)):
                outer.Set(Gf.Vec3f(size, size, size), code)
                op.Set(kind(value, 1, 1), code)
        gltf, blob = self._glb(stage, path)
        self._follows(
            gltf, blob, stage, ptk.MeshConvert.DEFAULT_CLIP_NAME, [0, 5, 12, 24, 30, 48], ["/root/slid", "/root/sized"]
        )
        self._valid()

    def test_a_stage_with_no_shots_is_one_clip_over_its_range(self):
        from pxr import Gf

        stage, path = self._stage(span=(10, 34))
        part = self._mesh(stage, "/root/part")
        slide = part.AddTranslateOp()
        slide.Set(Gf.Vec3d(0, 0, 0), 10)
        slide.Set(Gf.Vec3d(100, 0, 0), 34)
        gltf, blob = self._glb(stage, path)
        (clip,) = gltf["animations"]
        self.assertEqual(clip["name"], ptk.MeshConvert.DEFAULT_CLIP_NAME)
        self.assertAlmostEqual(_span(gltf, blob, clip["name"])[1], 1.0, places=6)
        self._follows(gltf, blob, stage, clip["name"], [10, 16, 22, 34], ["/root/part"])
        self._valid()

    def test_a_still_shot_keeps_its_clip_and_its_length(self):
        from pxr import Gf

        stage, path = self._stage()
        slide = self._mesh(stage, "/root/part").AddTranslateOp()
        for code, x in ((0, 0), (12, 10), (48, 10)):
            slide.Set(Gf.Vec3d(x, 0, 0), code)
        self._records(stage, animation=self._shots(Move=(0, 12), Still=(12, 48)))
        gltf, blob = self._glb(stage, path)
        self.assertEqual([a["name"] for a in gltf["animations"]], ["Move", "Still"])
        self.assertAlmostEqual(_span(gltf, blob, "Still")[1], 1.5, places=6)
        self._follows(gltf, blob, stage, "Still", [12, 30, 48], ["/root/part"])
        self._valid()

    def test_a_still_stage_has_no_clip(self):
        stage, path = self._stage()
        self._mesh(stage, "/root/part")
        gltf, _ = self._glb(stage, path)
        self.assertNotIn("animations", gltf)

    def test_a_node_scaled_flat_keeps_turning(self):
        from pxr import Gf

        stage, path = self._stage(span=(0, 4))
        part = self._mesh(stage, "/root/part")
        turn, size = part.AddRotateYOp(), part.AddScaleOp()
        for code in range(5):
            turn.Set(30.0 * code, code)
            size.Set(Gf.Vec3f(1, 0 if code in (1, 2) else 1, 1), code)
        gltf, blob = self._glb(stage, path)
        self._follows(gltf, blob, stage, ptk.MeshConvert.DEFAULT_CLIP_NAME, range(5), ["/root/part"])
        self._valid()

    def test_a_sheared_node_is_named(self):
        from pxr import Gf, UsdGeom

        stage, path = self._stage()
        outer = UsdGeom.Xform.Define(stage, "/root/outer")
        shear = Gf.Matrix4d(1.0)
        shear.SetRow(1, Gf.Vec4d(0.5, 1, 0, 0))
        op = outer.AddTransformOp()
        op.Set(shear, 0)
        op.Set(Gf.Matrix4d(1.0), 48)
        self._mesh(stage, "/root/outer/part")
        with self.assertLogs("pythontk.file_utils.mesh_convert._usd2glb", "WARNING") as said:
            self._glb(stage, path)
        self.assertTrue(any("/root/outer" in line and "shear" in line for line in said.output), said.output)

    def test_a_part_shown_only_at_some_times_is_gated_there(self):
        """Its ``visibility`` samples become the ``render_effects`` record a
        delivery states, where the stage carries none, and point at its node by the
        id it is given, never at another of its name."""
        stage, path = self._stage()
        self._mesh(stage, "/root/other/part")
        part = self._mesh(stage, "/root/part")
        shown = part.CreateVisibilityAttr()
        for code, word in ((0, "invisible"), (12, "inherited"), (36, "invisible")):
            shown.Set(word, code)
        gltf, _ = self._glb(stage, path)
        self.assertIn("part", [n.get("name") for n in gltf["nodes"]])
        record = ptk.SceneRecords.glb_block(ptk.MeshConvert.GlbEdit.read(self.glb).gltf, ptk.SceneRecords.VISIBILITY)
        (curve,) = record["curves"]
        self.assertEqual((curve["clip"], curve["target"], curve["channel"]), ("", "part", "visibility"))
        self.assertEqual(curve["keys"][:3], [[0.0, 0, "step"], [0.5, 1, "step"], [1.5, 0, "step"]])
        self.assertNotIn("target_path", curve)
        (node,) = [i for i, n in enumerate(gltf["nodes"]) if (n.get("extras") or {}).get("data_export_id") == curve["target_id"]]
        (root,) = [n for n in gltf["nodes"] if n.get("name") == "root"]
        self.assertIn(node, root["children"])
        (clip,) = gltf["animations"]
        gated = json.dumps([channel["target"] for channel in clip["channels"]])
        self.assertTrue(f'"node": {node}' in gated or f"/nodes/{node}/" in gated, gated)
        self._valid()

    def test_a_camera_is_one(self):
        from pxr import Gf, UsdGeom

        stage, path = self._stage()
        self._mesh(stage, "/root/part")
        eye = UsdGeom.Camera.Define(stage, "/root/eye")
        eye.AddTranslateOp().Set(Gf.Vec3d(0, -300, 50))
        eye.AddRotateXOp().Set(90.0)
        eye.CreateFocalLengthAttr(35.0)
        eye.CreateHorizontalApertureAttr(36.0)
        eye.CreateVerticalApertureAttr(20.25)
        eye.CreateClippingRangeAttr(Gf.Vec2f(10, 10000))
        flat = UsdGeom.Camera.Define(stage, "/root/flat")
        flat.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        flat.CreateHorizontalApertureAttr(2000.0)  # tenths of a unit: 200 cm
        flat.CreateVerticalApertureAttr(1000.0)
        flat.CreateClippingRangeAttr(Gf.Vec2f(1, 1000))
        gltf, _ = self._glb(stage, path)
        (index, world), = _worlds(gltf)["eye"]
        np.testing.assert_allclose(world, _TO_GLTF @ _usd_world(stage.GetPrimAtPath("/root/eye")), atol=1e-9)
        camera = gltf["cameras"][gltf["nodes"][index]["camera"]]
        self.assertEqual(camera["type"], "perspective")
        lens = camera["perspective"]
        self.assertAlmostEqual(lens["yfov"], 2 * np.arctan(20.25 / 70.0), places=6)
        self.assertAlmostEqual(lens["aspectRatio"], 16 / 9, places=6)
        self.assertAlmostEqual(lens["znear"], 0.1, places=6)
        self.assertAlmostEqual(lens["zfar"], 100.0, places=4)
        (index, _), = _worlds(gltf)["flat"]
        lens = gltf["cameras"][gltf["nodes"][index]["camera"]]["orthographic"]
        self.assertAlmostEqual(lens["xmag"], 1.0, places=6)  # half of 2 m
        self.assertAlmostEqual(lens["ymag"], 0.5, places=6)
        self._valid()


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestSkeleton(_StageCase):
    """A skeleton bends its mesh in the GLB as ``UsdSkel`` bends it."""

    JOINTS = ("hip", "hip/knee", "hip/knee/foot")

    def _leg(self, mesh_joints=None, influences=2, method=None, shapes=False):
        from pxr import Gf, Sdf, UsdGeom, UsdSkel, Vt

        stage, path = self._stage()
        UsdGeom.Xform(stage.GetPrimAtPath("/root")).AddTranslateOp().Set(Gf.Vec3d(0, 100, 0))
        root = UsdSkel.Root.Define(stage, "/root/leg")
        skeleton = UsdSkel.Skeleton.Define(stage, "/root/leg/rig")

        def at(z):
            return Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, z))

        skeleton.CreateJointsAttr(self.JOINTS)
        skeleton.CreateBindTransformsAttr(Vt.Matrix4dArray([at(0), at(10), at(20)]))
        skeleton.CreateRestTransformsAttr(Vt.Matrix4dArray([at(0), at(10), at(10)]))
        animation = UsdSkel.Animation.Define(stage, "/root/leg/rig/walk")
        animation.CreateJointsAttr(self.JOINTS)
        turns = animation.CreateRotationsAttr()
        moves = animation.CreateTranslationsAttr()
        sizes = animation.CreateScalesAttr()
        sizes.Set(Vt.Vec3hArray([Gf.Vec3h(1, 1, 1)] * 3))
        still = Gf.Quatf(1, 0, 0, 0)
        for code, degrees in ((0, 0), (24, 60), (48, -30)):
            bent = Gf.Quatf(Gf.Rotation(Gf.Vec3d(1, 0, 0), degrees).GetQuat())
            turns.Set(Vt.QuatfArray([still, bent, bent]), code)
            moves.Set(Vt.Vec3fArray([Gf.Vec3f(0, 0, degrees / 10.0), Gf.Vec3f(0, 0, 10), Gf.Vec3f(0, 0, 10)]), code)
        UsdSkel.BindingAPI.Apply(skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets([animation.GetPath()])

        points = [(x, 0, z) for z in (0, 10, 20, 30) for x in (-1, 1)]
        mesh = self._mesh(
            stage, "/root/leg/skin", points=points, counts=(4, 4, 4), indices=(0, 1, 3, 2, 2, 3, 5, 4, 4, 5, 7, 6)
        )
        mesh.AddTranslateOp().Set(Gf.Vec3d(3, 0, 0))  # no part of a skinned mesh's place
        binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
        binding.CreateSkeletonRel().SetTargets([skeleton.GetPath()])
        binding.CreateGeomBindTransformAttr(Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 2, 0)))
        order = list(mesh_joints or self.JOINTS)
        if mesh_joints:
            binding.CreateJointsAttr(order)
        indices, weights = [], []
        for _x, _y, z in points:
            row = {0: [(0, 1.0)], 10: [(0, 0.5), (1, 0.5)], 20: [(1, 0.25), (2, 0.75)], 30: [(2, 1.0)]}[z]
            row = [(order.index(self.JOINTS[j]), w) for j, w in row if self.JOINTS[j] in order] or [(0, 1.0)]
            total = sum(w for _j, w in row)
            row = [(j, w / total) for j, w in row] + [(0, 0.0)] * (influences - len(row))
            indices += [j for j, _w in row]
            weights += [w for _j, w in row]
        binding.CreateJointIndicesPrimvar(False, influences).Set(Vt.IntArray(indices))
        binding.CreateJointWeightsPrimvar(False, influences).Set(Vt.FloatArray(weights))
        if method:
            mesh.GetPrim().CreateAttribute("primvars:skel:skinningMethod", Sdf.ValueTypeNames.Token).Set(method)
        if shapes:
            animation.CreateBlendShapesAttr(["other", "wide"])
            weigh = animation.CreateBlendShapeWeightsAttr()
            weigh.Set(Vt.FloatArray([0.3, 0.0]), 0)
            weigh.Set(Vt.FloatArray([0.3, 1.0]), 24)
            wide = UsdSkel.BlendShape.Define(stage, "/root/leg/skin/wide")
            wide.CreateOffsetsAttr([(4, 0, 0), (0, 4, 0)])
            wide.CreatePointIndicesAttr([1, 7])
            wide.CreateNormalOffsetsAttr([(0, 0, 0), (0, 0, 0)])
            binding.CreateBlendShapesAttr(["wide"])
            binding.CreateBlendShapeTargetsRel().SetTargets([wide.GetPath()])
        stage.GetRootLayer().Save()
        return stage, path, root, mesh, skeleton

    def _usd_points(self, stage, root, mesh, skeleton, code, shapes=False):
        """Where ``UsdSkel`` puts the mesh's points at *code*, in glTF's space."""
        from pxr import Gf, Usd, UsdSkel, Vt

        cache = UsdSkel.Cache()
        cache.Populate(root, Usd.PrimDefaultPredicate)
        query = cache.GetSkelQuery(skeleton)
        skinning = cache.GetSkinningQuery(mesh.GetPrim())
        points = Vt.Vec3fArray([Gf.Vec3f(*p) for p in mesh.GetPointsAttr().Get()])
        if shapes:
            weight = query.GetAnimQuery().ComputeBlendShapeWeights(code)[1]
            listed = np.array(points, float)
            listed[1] += np.array((4, 0, 0)) * weight
            listed[7] += np.array((0, 4, 0)) * weight
            points = Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in listed])
        self.assertTrue(skinning.ComputeSkinnedPoints(query.ComputeSkinningTransforms(code), points, code))
        world = _TO_GLTF @ _usd_world(skeleton.GetPrim(), code)
        return (world @ np.column_stack([np.array(points, float), np.ones(len(points))]).T).T[:, :3]

    @staticmethod
    def _glb_points(gltf, blob, clip, seconds):
        """Where a glTF player puts the skinned mesh's vertices."""
        posed = _posed(gltf, blob, clip, seconds)
        worlds = {index: world for rows in _worlds(posed).values() for index, world in rows}
        (node,) = [n for n in posed["nodes"] if "skin" in n]
        skin = gltf["skins"][node["skin"]]
        acc = gltf["accessors"][skin["inverseBindMatrices"]]
        view = gltf["bufferViews"][acc["bufferView"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        inverse = np.frombuffer(blob, np.float32, acc["count"] * 16, start).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
        mesh = gltf["meshes"][node["mesh"]]
        (primitive,) = mesh["primitives"]
        read = {k: _accessor(gltf, blob, v).astype(float) for k, v in primitive["attributes"].items()}
        points = read["POSITION"]
        for weight, target in zip(node.get("weights") or mesh.get("weights") or [], primitive.get("targets") or []):
            points = points + weight * _accessor(gltf, blob, target["POSITION"])
        palette = np.array([worlds[j] @ inverse[i] for i, j in enumerate(skin["joints"])])
        bent = np.einsum("vi,vijk->vjk", read["WEIGHTS_0"], palette[read["JOINTS_0"].astype(int)])
        return np.einsum("vjk,vk->vj", bent, np.column_stack([points, np.ones(len(points))]))[:, :3]

    def _bends_alike(self, gltf, blob, stage, root, mesh, skeleton, codes=(0, 12, 24, 37, 48), shapes=False):
        (clip,) = gltf["animations"]
        for code in codes:
            want = self._usd_points(stage, root, mesh, skeleton, code, shapes)
            got = self._glb_points(gltf, blob, clip["name"], code / 24.0)
            gaps = np.linalg.norm(want[:, None] - got[None], axis=2)
            self.assertLess(gaps.min(axis=1).max(), 2e-5, f"at {code}: a point of the stage no vertex stands on")
            self.assertLess(gaps.min(axis=0).max(), 2e-5, f"at {code}: a vertex off every point of the stage")

    def test_a_skinned_mesh_bends_as_the_stage_bends_it(self):
        stage, path, root, mesh, skeleton = self._leg()
        gltf, blob = self._glb(stage, path)
        names = [gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]]
        self.assertEqual(names, ["hip", "knee", "foot"])
        self._bends_alike(gltf, blob, stage, root, mesh, skeleton)
        self._valid()

    def test_a_binds_rounding_is_no_perspective(self):
        """A host's bind matrix holds its own rounding where an affine one is 0:
        glTF takes an inverse bind whose last row is 0, 0, 0, 1 and no other (3 of
        the validator's errors on a real delivery). Added: 2026-12-06"""
        from pxr import Vt

        stage, path, root, mesh, skeleton = self._leg()
        binds = list(skeleton.GetBindTransformsAttr().Get())
        binds[1][0, 3], binds[1][1, 3] = 8.67361738e-19, -1.08420217e-19
        skeleton.GetBindTransformsAttr().Set(Vt.Matrix4dArray(binds))
        gltf, blob = self._glb(stage, path)
        self._bends_alike(gltf, blob, stage, root, mesh, skeleton)
        self._valid()

    def test_a_skinned_meshs_own_motion_is_not_written(self):
        """Its joints place it: glTF plays no transform of a skinned mesh's node, so
        a channel for one says nothing (120 of them on a real delivery)."""
        from pxr import Gf

        stage, path, root, mesh, skeleton = self._leg()
        slide = mesh.GetOrderedXformOps()[0]
        slide.Set(Gf.Vec3d(3, 0, 0), 0)
        slide.Set(Gf.Vec3d(30, 0, 0), 48)
        gltf, blob = self._glb(stage, path)
        moved = {c["target"]["node"] for a in gltf["animations"] for c in a["channels"]}
        self.assertTrue(moved)
        self.assertFalse({i for i in moved if "skin" in gltf["nodes"][i]})
        self._bends_alike(gltf, blob, stage, root, mesh, skeleton)

    def test_a_mesh_naming_its_own_joints_takes_those(self):
        stage, path, root, mesh, skeleton = self._leg(mesh_joints=("hip/knee/foot", "hip/knee"))
        gltf, blob = self._glb(stage, path)
        self.assertEqual([gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]], ["foot", "knee"])
        self._bends_alike(gltf, blob, stage, root, mesh, skeleton)
        self._valid()

    def test_more_influences_than_gltf_holds_keep_the_strongest(self):
        stage, path, root, mesh, skeleton = self._leg(influences=6)
        gltf, blob = self._glb(stage, path)
        self._bends_alike(gltf, blob, stage, root, mesh, skeleton)
        self._valid()

    def _held(self, *slots):
        """The GLB of a triangle each point of which *slots* ``(joint, weight)``
        hold, and ``{joint name: weight}`` of its first point."""
        from pxr import Gf, UsdGeom, UsdSkel, Vt

        stage, path = self._stage(span=None)
        UsdSkel.Root.Define(stage, "/root/held")
        skeleton = UsdSkel.Skeleton.Define(stage, "/root/held/rig")
        names = [f"j{i}" for i in range(5)]
        still = Vt.Matrix4dArray([Gf.Matrix4d(1)] * 5)
        skeleton.CreateJointsAttr(names)
        skeleton.CreateBindTransformsAttr(still)
        skeleton.CreateRestTransformsAttr(still)
        mesh = self._mesh(stage, "/root/held/skin")
        binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
        binding.CreateSkeletonRel().SetTargets([skeleton.GetPath()])
        points = len(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
        binding.CreateJointIndicesPrimvar(False, len(slots)).Set(Vt.IntArray([j for j, _w in slots] * points))
        binding.CreateJointWeightsPrimvar(False, len(slots)).Set(Vt.FloatArray([w for _j, w in slots] * points))
        gltf, blob = self._glb(stage, path)
        attributes = gltf["meshes"][0]["primitives"][0]["attributes"]
        order = [gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]]
        joints, weights = (_accessor(gltf, blob, attributes[k])[0] for k in ("JOINTS_0", "WEIGHTS_0"))
        return gltf, {order[int(j)]: float(w) for j, w in zip(joints, weights) if w > 0.0}

    def test_a_fifth_joint_of_a_point_is_left_out_and_said(self):
        """The file was written with four and nothing said. Added: 2026-12-06"""
        with self.assertLogs("pythontk.file_utils.mesh_convert._usd2glb", "WARNING") as said:
            _gltf, held = self._held((0, 0.3), (1, 0.25), (2, 0.2), (3, 0.15), (4, 0.1))
        self.assertEqual(sorted(held), ["j0", "j1", "j2", "j3"])
        self.assertAlmostEqual(held["j0"], 0.3 / 0.9, places=5)
        self.assertTrue(any("/root/held/skin" in line and "four" in line for line in said.output), said.output)

    def test_a_joint_listed_twice_is_one_before_the_strongest_are_kept(self):
        """Of five slots on three joints the fifth was dropped, and its joint
        with it. Added: 2026-12-06"""
        with self.assertNoLogs("pythontk.file_utils.mesh_convert._usd2glb", "WARNING"):
            _gltf, held = self._held((0, 0.25), (1, 0.2), (0, 0.2), (1, 0.2), (2, 0.15))
        self.assertEqual({k: round(v, 5) for k, v in held.items()}, {"j0": 0.45, "j1": 0.4, "j2": 0.15})

    def test_a_still_joint_keeps_its_shear(self):
        """glTF animates no matrix, but a joint nothing moves holds one: it was
        written without its shear, and nothing said so. Added: 2026-12-06"""
        from pxr import Gf, UsdSkel, Vt

        stage, path = self._stage(span=None)
        UsdSkel.Root.Define(stage, "/root/held")
        skeleton = UsdSkel.Skeleton.Define(stage, "/root/held/rig")
        sheared = Gf.Matrix4d(1, 0, 0, 0, 0.5, 1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1)
        skeleton.CreateJointsAttr(["lean"])
        skeleton.CreateBindTransformsAttr(Vt.Matrix4dArray([sheared]))
        skeleton.CreateRestTransformsAttr(Vt.Matrix4dArray([sheared]))
        gltf, _ = self._glb(stage, path)
        (node,) = [n for n in gltf["nodes"] if n.get("name") == "lean"]
        np.testing.assert_allclose(np.array(node["matrix"]).reshape(4, 4), np.array(sheared), atol=1e-9)

    def test_a_dual_quaternion_skin_is_said(self):
        stage, path, *_ = self._leg(method="dualQuaternion")
        with self.assertLogs("pythontk.file_utils.mesh_convert._usd2glb", "WARNING") as said:
            self._glb(stage, path)
        self.assertTrue(any("/root/leg/rig" in line and "linear" in line for line in said.output), said.output)

    def test_a_blend_shape_is_a_morph_target_its_weight_animated(self):
        stage, path, root, mesh, skeleton = self._leg(shapes=True)
        gltf, blob = self._glb(stage, path)
        (entry,) = gltf["meshes"]
        self.assertEqual(entry["extras"]["targetNames"], ["wide"])
        self._bends_alike(gltf, blob, stage, root, mesh, skeleton, shapes=True)
        self._valid()


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestDelivery(_StageCase):
    """A delivered USD says the same in its GLB as its FBX does: its records on
    ``data_export``, its files inside, its note at the head."""

    def _delivered(self):
        from pxr import Gf, Sdf, UsdGeom, UsdLux

        stage, path = self._stage("host")
        part = self._mesh(stage, "/root/part")
        slide = part.AddTranslateOp()
        slide.Set(Gf.Vec3d(0, 0, 0), 0)
        slide.Set(Gf.Vec3d(100, 0, 0), 24)
        part.GetPrim().CreateAttribute("userProperties:part_id", Sdf.ValueTypeNames.Int).Set(7)
        UsdLux.SphereLight.Define(stage, "/root/key")
        UsdLux.RectLight.Define(stage, "/root/panel")
        module = UsdGeom.Xform.Define(stage, "/root/module")
        own = UsdGeom.Xform.Define(stage, "/root/module/data_export").GetPrim()
        own.CreateAttribute("userProperties:kept", Sdf.ValueTypeNames.String).Set('{"mine": 1}')
        self.assertTrue(module)
        stage.GetRootLayer().Save()
        self.sound = os.path.join(self.out, "beep.wav")
        with open(self.sound, "wb") as fh:
            fh.write(b"RIFF....WAVE")
        self.audio = {
            "version": ptk.SceneRecords.AUDIO.version,
            "cues": [{"clip": "Open", "sound": "beep.wav", "time": 0.5, "offset": 0.0, "stop": 1.0}],
        }
        self.effects = {
            "version": ptk.SceneRecords.VISIBILITY.version,
            "tracks": [],
            "curves": [{"clip": "Open", "target": "part", "channel": "opacity", "keys": [[0, 0, "linear"], [1.0, 1, "linear"]]}],
        }
        records = {
            "animation": self._shots(Open=(0, 24)),
            "audio": self.audio,
            "render_effects": self.effects,
            "handoff": ptk.HandoffRecord.block("fbx", {}, {"scene": "leg"}, ["lights: key"]),
        }
        package = os.path.join(self.out, "leg.usdz")
        ptk.UsdDelivery.package(
            path, package, {key: json.dumps(value) for key, value in records.items()},
            track_files=lambda ids: [("beep.wav", self.sound)],
        )
        return package

    def test_its_records_sounds_and_note_are_the_glbs(self):
        package = self._delivered()
        report = {}
        glb = ptk.MeshConvert.usd_to_glb(package, os.path.join(self.out, "leg.glb"), report=report)
        raw, blob = _read_glb(glb)
        # On the one node at the file's root, as the FBX's GLB holds them.
        roots = [raw["nodes"][i] for i in raw["scenes"][0]["nodes"]]
        (carrier,) = [n for n in roots if n.get("name") == "data_export"]
        # (``rendering`` is what every delivered GLB states of its light.)
        stated = ["animation", "audio", "render_effects", "rendering"]
        self.assertEqual(sorted(by_name(carrier["extras"])), stated)
        edit = ptk.MeshConvert.GlbEdit.read(glb)
        audio = ptk.SceneRecords.glb_block(edit.gltf, ptk.SceneRecords.AUDIO)
        self.assertEqual(audio["cues"], self.audio["cues"])
        self.assertEqual(report["sounds"], {"carried": ["beep.wav"], "missing": []})
        (view,) = [v for v in raw["bufferViews"] if v.get("name") == "beep.wav"]
        self.assertEqual(blob[view["byteOffset"] : view["byteOffset"] + view["byteLength"]], b"RIFF....WAVE")
        effects = ptk.SceneRecords.glb_block(edit.gltf, ptk.SceneRecords.VISIBILITY)
        self.assertEqual(by_name({"render_effects": effects})["render_effects"]["curves"], self.effects["curves"])
        note = raw["asset"]["extras"]["handoff"]
        self.assertEqual(note["left_out"], ["lights: key"])
        self.assertEqual(sorted(note["records"]), stated)
        # The artist's own value stays on its own node.
        (part,) = [n for n in raw["nodes"] if n.get("name") == "part"]
        self.assertEqual(part["extras"]["part_id"], 7)
        self.assertEqual([a["name"] for a in raw["animations"]], ["Open"])

    def test_a_light_left_out_is_named_once(self):
        """In the report a caller says it from, else once in the log; the
        light glTF states is carried, never named (2026-12-08: it was left
        out)."""
        package = self._delivered()
        report = {}
        glb = os.path.join(self.out, "leg.glb")
        ptk.MeshConvert.usd_to_glb(package, glb, report=report)
        self.assertEqual(report["lights_left_out"], ["/root/panel"])
        with self.assertLogs("pythontk.file_utils.mesh_convert._usd2glb", "INFO") as said:
            ptk.MeshConvert.usd_to_glb(package, glb)
        self.assertEqual(str(said.output).count("/root/panel"), 1, said.output)
        self.assertNotIn("/root/key", str(said.output))
        raw, _blob = _read_glb(glb)
        self.assertEqual([light["name"] for light in raw["extensions"]["KHR_lights_punctual"]["lights"]], ["key"])


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestAGlbFromAUsdStatesItsLights(_StageCase):
    """Each light the stage states is the GLB's ``KHR_lights_punctual`` light,
    by the one rule (``LightStatement.punctual``), on a ``<node>_light`` child
    of its node turned to glTF's -Z: as a GLB converted from an FBX holds one.
    A light glTF has no form for is named. Added: 2026-12-08"""

    KEY = "KHR_lights_punctual"
    #: glTF's turn from a node's -Y to its child's -Z (x, y, z, w).
    TURN = [-np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]
    #: Each light by its prim's name: its statement.
    STATED = {
        "key": {"type": "SphereLight", "intensity": 40.0, "normalize": True},
        "bulb": {"type": "SphereLight", "intensity": 2000.0, "exposure": 1.0, "radius": 0.05, "color": [1.0, 0.5, 0.25]},
        "spot": {
            "type": "SphereLight",
            "intensity": 500.0,
            "radius": 0.1,
            "color": [2.0, 1.0, 0.5],
            "shaping:cone:angle": 30.0,
            "shaping:cone:softness": 0.5,
        },
        "sun": {"type": "DistantLight", "intensity": 3.0, "angle": 0.53},
    }
    #: Each prim: its path, translation and rotation (a rig above it scaled 2).
    PLACES = {
        "key": ("/root/key", (10, 20, 30), (0, 0, 0)),
        "bulb": ("/root/rig/bulb", (5, 0, 0), (0, 45, 0)),
        "spot": ("/root/spot", (0, 50, 100), (-60, 20, 10)),
        "sun": ("/root/sun", (0, 0, 0), (-50, 35, 0)),
        "panel": ("/root/panel", (0, 0, 200), (90, 0, 0)),
    }
    #: The lights glTF has no form for, by prim path: three with a surface, a
    #: dome, and a light that takes light away (glTF's minimum intensity is 0).
    UNSTATED = {
        "/root/panel": "RectLight",
        "/root/sky": "DomeLight",
        "/lamps/disc": "DiskLight",
        "/lamps/tube": "CylinderLight",
        "/lamps/sink": "SphereLight",
    }

    def _lit(self, name, unit=0.01, up="Z", samples=None, **kwargs):
        """``(stage, gltf, blob)``: a stage holding :attr:`STATED` (written by
        ``UsdLightPass``, *samples* ``{light: {key: [[time, value]]}}``) and
        :attr:`UNSTATED`, and its GLB."""
        from pxr import Gf, UsdGeom, UsdLux

        stage, path = self._stage(name, unit=unit, up=up)
        UsdGeom.Xform.Define(stage, "/root/rig").AddScaleOp().Set(Gf.Vec3f(2, 2, 2))
        for prim, at, turn in self.PLACES.values():
            xform = UsdGeom.Xform.Define(stage, prim)
            xform.AddTranslateOp().Set(Gf.Vec3d(*at))
            xform.AddRotateXYZOp().Set(Gf.Vec3f(*turn))
        samples = samples or {}
        entries = [
            ptk.LightTransfer.entry(
                self.PLACES[light][0].strip("/").split("/"),
                statement,
                samples=samples.get(light),
            )
            for light, statement in self.STATED.items()
        ]
        entries.append(
            ptk.LightTransfer.entry(
                ["root", "panel"], {"type": "RectLight", "width": 1.0, "height": 0.5}
            )
        )
        self.assertEqual(ptk.UsdLightPass.author(stage, entries), [])
        UsdLux.DomeLight.Define(stage, "/root/sky")
        UsdGeom.Scope.Define(stage, "/lamps")
        UsdLux.DiskLight.Define(stage, "/lamps/disc")
        UsdLux.CylinderLight.Define(stage, "/lamps/tube")
        UsdLux.SphereLight.Define(stage, "/lamps/sink").CreateIntensityAttr(-1.0)
        gltf, blob = self._glb(stage, path, **kwargs)
        return stage, gltf, blob

    def _held(self, gltf):
        """``{node name: (its light's child, the light)}``."""
        nodes, lights = gltf["nodes"], gltf["extensions"][self.KEY]["lights"]
        held = {}
        for node in nodes:
            for child in node.get("children", []):
                stated = (nodes[child].get("extensions") or {}).get(self.KEY)
                if stated:
                    held[node["name"]] = (nodes[child], lights[stated["light"]])
        return held

    def _same_light(self, got, statement):
        want = ptk.LightStatement.punctual(statement)
        self.assertEqual(got["type"], want["type"])
        np.testing.assert_allclose(got["color"], want["color"], rtol=1e-6, atol=1e-7)
        self.assertAlmostEqual(got["intensity"] / want["intensity"], 1.0, places=5)
        self.assertEqual("spot" in got, "spot" in want)
        for key, value in (want.get("spot") or {}).items():
            self.assertAlmostEqual(got["spot"][key], value, places=6, msg=key)

    def test_each_light_is_its_statement_as_gltf_states_it(self):
        """On a centimeter stage, Z up, and a meter one, Y up: a point,
        a sphere with a radius under a scaled rig, a spot and a sun."""
        for unit, up in ((0.01, "Z"), (1.0, "Y")):
            with self.subTest(unit=unit, up=up):
                _stage, gltf, _blob = self._lit(f"lit_{up}", unit, up)
                self.assertIn(self.KEY, gltf["extensionsUsed"])
                held = self._held(gltf)
                self.assertEqual(sorted(held), sorted(self.STATED))
                for name, statement in self.STATED.items():
                    child, light = held[name]
                    self.assertEqual((child["name"], light["name"]), (f"{name}_light", name))
                    self._same_light(light, statement)
                self._valid()

    def test_each_light_shines_where_its_prim_does(self):
        """The node is the prim, shining along its own -Y as an FBX's does;
        its ``<node>_light`` child is turned from that to glTF's -Z."""
        for unit, up, space in ((0.01, "Z", _TO_GLTF), (1.0, "Y", np.eye(4))):
            with self.subTest(unit=unit, up=up):
                stage, gltf, _blob = self._lit(f"placed_{up}", unit, up)
                worlds = _worlds(gltf)
                for name in self.STATED:
                    (_, node), = worlds[name]
                    (_, light), = worlds[f"{name}_light"]
                    usd = space @ _usd_world(stage.GetPrimAtPath(self.PLACES[name][0]))
                    want = usd[:3, :3] @ (0, 0, -1)
                    for got in (light[:3, :3] @ (0, 0, -1), node[:3, :3] @ (0, -1, 0)):
                        np.testing.assert_allclose(got / np.linalg.norm(got), want / np.linalg.norm(want), atol=1e-6)
                    np.testing.assert_allclose(light[:3, 3], usd[:3, 3], atol=1e-6)
                    child, _light = self._held(gltf)[name]
                    np.testing.assert_allclose(child["rotation"], self.TURN, atol=1e-12)

    def test_a_mesh_under_a_light_stands_where_the_stage_puts_it(self):
        """A light's node is turned for the light alone: a mesh child named as
        a shape (``geom``, ``<light>Shape``) is not folded onto it, where it
        stood turned 90 degrees, but stands as its own node. Added: 2026-12-08"""
        from pxr import Gf, UsdLux

        for name in ("geom", "lampShape"):
            with self.subTest(child=name):
                stage, path = self._stage(f"fixture_{name}", unit=1.0, up="Y")
                lamp = UsdLux.SphereLight.Define(stage, "/root/lamp")
                lamp.AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
                lamp.AddRotateXYZOp().Set(Gf.Vec3f(10, 20, 30))
                mesh = self._mesh(stage, f"/root/lamp/{name}")
                gltf, _blob = self._glb(stage, path)
                held = [
                    world
                    for worlds in _worlds(gltf).values()
                    for index, world in worlds
                    if "mesh" in gltf["nodes"][index]
                ]
                self.assertEqual(len(held), 1)
                np.testing.assert_allclose(
                    held[0], _usd_world(mesh.GetPrim()), atol=1e-6
                )

    def test_a_light_gltf_has_no_form_for_is_named_once(self):
        """A light with a surface, a dome and a light that takes light away,
        those under a scope that draws nothing included: by its path, in the
        report, else once in the log; the GLB passes its validator."""
        report = {}
        self._lit("named", report=report)
        self.assertEqual(sorted(report["lights_left_out"]), sorted(self.UNSTATED))
        self._valid()
        with self.assertLogs(
            "pythontk.file_utils.mesh_convert._usd2glb", "INFO"
        ) as said:
            self._lit("named_said")
        text = "\n".join(said.output)
        for path, kind in self.UNSTATED.items():
            self.assertEqual(text.count(path), 1, said.output)
            self.assertIn(f"{path} ({kind})", text)
        for name in self.STATED:
            self.assertNotIn(self.PLACES[name][0] + " ", text)

    def test_an_animated_value_is_written_at_rest_and_said(self):
        """glTF animates a light's value only through a pointer channel; its
        value is the stage's at rest, said as every value read once is."""
        with self.assertLogs("pythontk.file_utils.mesh_convert._usd2glb", "WARNING") as said:
            _stage, gltf, _blob = self._lit("animated", samples={"key": {"intensity": [[0, 10.0], [24, 80.0]]}})
        self._same_light(self._held(gltf)["key"][1], self.STATED["key"])
        self.assertIn("/root/key.inputs:intensity", "\n".join(said.output))

    @unittest.skipUnless(
        ptk.MeshConvert.resolve_binary(required=False, auto_install=False), "FBX2glTF is not installed"
    )
    def test_its_fbx_converts_back_to_the_same_lights(self):
        """The GLB an FBX of the same scene converts to (``gltf_to_fbx``, then
        ``fbx_to_glb``) holds each light as this one does: on the node of the
        same name and place, in a ``<node>_light`` child turned the same way,
        with the same numbers."""
        _stage, gltf, _blob = self._lit("agree")
        fbx = ptk.MeshConvert.gltf_to_fbx(self.glb, os.path.join(self.out, "agree.fbx"))
        back, _ = _read_glb(ptk.MeshConvert.fbx_to_glb(fbx, os.path.join(self.out, "agree_back.glb")))
        mine, theirs = _worlds(gltf), _worlds(back)
        held = self._held(back)
        self.assertEqual(sorted(held), sorted(self.STATED))
        for name, statement in self.STATED.items():
            child, light = held[name]
            self.assertEqual((child["name"], light["name"]), (f"{name}_light", name))
            np.testing.assert_allclose(child["rotation"], self.TURN, atol=1e-6)
            for which in (name, f"{name}_light"):
                (_, want), = mine[which]
                (_, got), = theirs[which]
                np.testing.assert_allclose(got, want, atol=1e-4, err_msg=which)
            self._same_light(light, statement)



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
            fh.write(ptk.ImgUtils.encode_png(bytes(rgba), 1, 1))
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
            kind = {
                "diffuseColor": Sdf.ValueTypeNames.Color3f,
                "emissiveColor": Sdf.ValueTypeNames.Color3f,
                "normal": Sdf.ValueTypeNames.Normal3f,
            }.get(input_name, Sdf.ValueTypeNames.Float)
            if isinstance(wired, tuple) and isinstance(wired[0], str):
                file, output, *read = wired
                texture = UsdShade.Shader.Define(stage, f"/root/Looks/Look/{input_name}_map")
                texture.CreateIdAttr("UsdUVTexture")
                texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
                texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
                for key, held in zip(("scale", "bias"), read):
                    texture.CreateInput(key, Sdf.ValueTypeNames.Float4).Set(held)
                texture.CreateOutput(output, Sdf.ValueTypeNames.Float3 if output == "rgb" else Sdf.ValueTypeNames.Float)
                surface.CreateInput(input_name, kind).ConnectToSource(texture.ConnectableAPI(), output)
            else:
                surface.CreateInput(input_name, kind).Set(wired)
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

    def _color(self, glb):
        """``((r, g, b, a), alphaMode)`` a glTF viewer draws at the texel, the
        color's channels as the image holds them, times each factor."""
        import io

        from PIL import Image

        gltf, blob = _read_glb(glb)
        (material,) = gltf["materials"]
        pbr = material["pbrMetallicRoughness"]
        texel = (1.0,) * 4
        if "baseColorTexture" in pbr:
            image = gltf["images"][gltf["textures"][pbr["baseColorTexture"]["index"]]["source"]]
            view = gltf["bufferViews"][image["bufferView"]]
            start = view.get("byteOffset", 0)
            with Image.open(io.BytesIO(blob[start : start + view["byteLength"]])) as im:
                texel = [c / 255.0 for c in im.convert("RGBA").getpixel((0, 0))]
        drawn = [round(f * t, 2) for f, t in zip(pbr.get("baseColorFactor", (1.0,) * 4), texel)]
        return drawn, material.get("alphaMode", "OPAQUE")

    def test_an_opacity_stated_beside_the_color_is_its_alpha(self):
        """glTF reads opacity from the color image's alpha and its factor, and
        nowhere else: a map or a value of its own was dropped, and a map over a
        plain color raised (2026-12-07)."""
        color = self._map("color.png", (255, 102, 0, 255))
        mask = self._map("mask.png", (51, 255, 255, 153))
        leaf = self._map("leaf.png", (255, 102, 0, 153))
        green = (0.25, 0.5, 0.75)
        for name, wiring, expected in (
            ("own map", {"diffuseColor": (color, "rgb"), "opacity": (mask, "r")}, [1.0, 0.4, 0.0, 0.2]),
            ("its scale", {"diffuseColor": (color, "rgb"), "opacity": (mask, "r", (0.5, 1, 1, 1))}, [1.0, 0.4, 0.0, 0.1]),
            ("its inverse", {"diffuseColor": (color, "rgb"), "opacity": (mask, "r", (-1, -1, -1, -1), (1, 1, 1, 1))}, [1.0, 0.4, 0.0, 0.8]),
            ("another map's alpha", {"diffuseColor": (color, "rgb"), "opacity": (mask, "a")}, [1.0, 0.4, 0.0, 0.6]),
            ("over a plain color", {"diffuseColor": green, "opacity": (mask, "r")}, [0.25, 0.5, 0.75, 0.2]),
            ("a value", {"diffuseColor": (color, "rgb"), "opacity": 0.25}, [1.0, 0.4, 0.0, 0.25]),
            ("the color's own alpha", {"diffuseColor": (leaf, "rgb"), "opacity": (leaf, "a")}, [1.0, 0.4, 0.0, 0.6]),
            # glTF multiplies its factor by the color image's alpha, which no part of this surface reads.
            ("a value over a picture with an alpha", {"diffuseColor": (leaf, "rgb"), "opacity": 0.25}, [1.0, 0.4, 0.0, 0.25]),
            ("a scale glTF holds none of", {"diffuseColor": (color, "rgb"), "opacity": (mask, "r", (3, 1, 1, 1))}, [1.0, 0.4, 0.0, 0.6]),
            ("its own by such a scale", {"diffuseColor": (leaf, "rgb"), "opacity": (leaf, "a", (1, 1, 1, 1.5))}, [1.0, 0.4, 0.0, 0.9]),
        ):
            with self.subTest(name):
                glb = self._look(name.replace(" ", "_"), **wiring)
                self.assertEqual(self._color(glb), (expected, "BLEND"))
                factor = _read_glb(glb)[0]["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1.0])
                self.assertLessEqual(max(factor), 1.0)

    def test_a_map_that_is_not_there_is_a_picture_that_changes_nothing(self):
        """Its stand-in was bytes no reader opened (2026-12-23), so the whole
        GLB failed to load in a viewer that decodes every image."""
        import io

        from PIL import Image

        gone = os.path.join(self.out, "gone.png")
        for name, neutral in (
            ("diffuseColor", (255, 255, 255, 255)),
            ("normal", (128, 128, 255, 255)),
            ("emissiveColor", (0, 0, 0, 255)),
        ):
            with self.subTest(name), self.assertLogs(level="WARNING"):
                gltf, blob = _read_glb(self._look(f"gone_{name}", **{name: (gone, "rgb")}))
                (image,) = gltf["images"]
                view = gltf["bufferViews"][image["bufferView"]]
                start = view.get("byteOffset", 0)
                self.assertEqual(image["mimeType"], "image/png")
                with Image.open(io.BytesIO(blob[start : start + view["byteLength"]])) as im:
                    self.assertEqual(im.convert("RGBA").getpixel((0, 0)), neutral)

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
        cls.fbx = ptk.MeshConvert.gltf_to_fbx(TestStage.glb, os.path.join(cls.out, "scene.fbx"), records=True)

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
        plain = ptk.MeshConvert.gltf_to_fbx(TestStage.glb, os.path.join(self.out, "plain.fbx"))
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

# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.file_utils.usd.materials`` -- ``UsdMaterials``: glTF
materials (the ``materials`` record's payload) written as ``UsdPreviewSurface``
networks and read back. Needs ``pxr`` (skipped without it; ``test_usd_layers``
fails under CI instead)."""

import base64
import copy
import math
import os
import shutil
import unittest

import numpy as np

from pythontk.file_utils.usd.layers import UsdLayers
from pythontk.file_utils.usd.materials import _FLIP_V, UsdMaterials

_HAVE = UsdLayers.available()

#: A valid 1 x 1 PNG.
PNG_BYTES = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fccfc0f01f0005050202b8bcf3ed0000000049454e44ae426082"
)
_HERE = os.path.dirname(os.path.abspath(__file__))

#: Every feature the record states, once.
DOCUMENT = {
    "asset": {"version": "2.0"},
    "extensionsUsed": ["KHR_materials_emissive_strength", "KHR_materials_unlit", "KHR_texture_transform"],
    "images": [{"uri": "albedo.png"}, {"uri": "orm.png"}, {"uri": "normal.png"}, {"uri": "glow.png"}],
    "samplers": [{"wrapS": 10497, "wrapT": 33071}, {"wrapS": 33648, "wrapT": 10497}],
    "textures": [
        {"source": 0, "sampler": 0},
        {"source": 1, "sampler": 0},
        {"source": 2, "sampler": 1},
        {"source": 3, "sampler": 0},
    ],
    "materials": [
        {
            "name": "painted_metal",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.2, 0.1, 1.0],
                "baseColorTexture": {
                    "index": 0,
                    "extensions": {"KHR_texture_transform": {"offset": [0.1, 0.2], "rotation": 0.3, "scale": [2.0, 3.0]}},
                },
                "metallicFactor": 0.9,
                "roughnessFactor": 0.7,
                "metallicRoughnessTexture": {"index": 1},
            },
            "normalTexture": {"index": 2, "texCoord": 1, "scale": 0.5},
            "occlusionTexture": {"index": 1, "strength": 0.8},
            "emissiveTexture": {"index": 3},
            "emissiveFactor": [1.0, 0.5, 0.25],
            "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 4.0}},
            "alphaMode": "MASK",
            "alphaCutoff": 0.4,
            "doubleSided": True,
        },
        {
            "name": "glass",
            "pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.9, 1.0, 0.3], "metallicFactor": 0.0, "roughnessFactor": 0.05},
            "alphaMode": "BLEND",
        },
        {
            "name": "screen",
            "pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.6, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0},
            "extensions": {"KHR_materials_unlit": {}},
        },
        {
            "name": "clear_but_blended",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.5},
            "alphaMode": "BLEND",
        },
    ],
}


def _resolved(doc):
    """Each material with every texture reference spelled out (image, sampler,
    texCoord, transform), so documents index alike or not compare by meaning."""

    def tex(info):
        texture = doc["textures"][info["index"]]
        sampler = doc.get("samplers", [{}])[texture["sampler"]] if "sampler" in texture else {}
        out = dict(info)
        out["index"] = (
            doc["images"][texture["source"]]["uri"],
            sampler.get("wrapS", 10497),
            sampler.get("wrapT", 10497),
        )
        return out

    materials = {}
    for material in copy.deepcopy(doc["materials"]):
        for key in ("normalTexture", "occlusionTexture", "emissiveTexture"):
            if key in material:
                material[key] = tex(material[key])
        pbr = material.get("pbrMetallicRoughness", {})
        for key in ("baseColorTexture", "metallicRoughnessTexture"):
            if key in pbr:
                pbr[key] = tex(pbr[key])
        materials[material.pop("name")] = material
    return materials


class _Close(unittest.TestCase):
    def assertJsonClose(self, got, want, path="", places=5):
        if isinstance(want, dict):
            self.assertIsInstance(got, dict, path)
            self.assertEqual(sorted(got), sorted(want), path)
            for key in want:
                self.assertJsonClose(got[key], want[key], f"{path}.{key}", places)
        elif isinstance(want, (list, tuple)):
            self.assertEqual(len(got), len(want), path)
            for i, (g, w) in enumerate(zip(got, want)):
                self.assertJsonClose(g, w, f"{path}[{i}]", places)
        elif isinstance(want, float):
            self.assertAlmostEqual(got, want, places, path)
        else:
            self.assertEqual(got, want, path)


class TestTransformArithmetic(_Close):
    """glTF's UV origin is top-left, USD's bottom-left: the same texel must be read."""

    def test_a_texel_lands_where_gltf_puts_it(self):
        t = {"offset": [0.1, 0.2], "rotation": 0.3, "scale": [2.0, -3.0]}
        usd = UsdMaterials._to_usd_transform(t)
        r = math.radians(usd["rotation"])
        m_usd = (
            np.array([[1, 0, usd["translation"][0]], [0, 1, usd["translation"][1]], [0, 0, 1]])
            @ np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
            @ np.diag([usd["scale"][0], usd["scale"][1], 1.0])
        )
        m_gltf = UsdMaterials._gltf_matrix(t)
        for u, v in ((0.0, 0.0), (0.25, 0.75), (1.0, 1.0)):
            gltf_uv = np.array([u, v, 1.0])
            want = _FLIP_V @ (m_gltf @ gltf_uv)  # glTF's answer, said in USD's UV space
            got = m_usd @ (_FLIP_V @ gltf_uv)
            np.testing.assert_allclose(got, want, atol=1e-12)

    def test_a_scale_alone_moves_the_origin_by_hand(self):
        """glTF scales about its top-left origin: v' = 3v. Said in USD's V
        (1 - v), v_usd' = 1 - 3(1 - v_usd) = 3 v_usd - 2, so translation (0, -2)."""
        usd = UsdMaterials._to_usd_transform({"scale": [2.0, 3.0]})
        self.assertJsonClose(usd, {"translation": [0.0, -2.0], "rotation": 0.0, "scale": [2.0, 3.0]}, places=9)

    def test_an_offset_alone_runs_the_other_way_in_v_by_hand(self):
        usd = UsdMaterials._to_usd_transform({"offset": [0.1, 0.2]})
        self.assertJsonClose(usd, {"translation": [0.1, -0.2], "rotation": 0.0, "scale": [1.0, 1.0]}, places=9)

    def test_the_transform_reads_back_as_written(self):
        t = {"offset": [0.1, 0.2], "rotation": 0.3, "scale": [2.0, -3.0]}
        usd = UsdMaterials._to_usd_transform(t)
        self.assertJsonClose(UsdMaterials._to_gltf_transform(usd["translation"], usd["rotation"], usd["scale"]), t, places=9)


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestRoundTrip(_Close):
    def setUp(self):
        from pxr import Usd, UsdGeom

        self.out = os.path.join(_HERE, "temp_tests", "usd_materials")
        shutil.rmtree(self.out, ignore_errors=True)
        os.makedirs(self.out)
        for image in DOCUMENT["images"]:  # the maps the layer names, beside it
            with open(os.path.join(self.out, image["uri"]), "wb") as fh:
                fh.write(PNG_BYTES)
        self.path = os.path.join(self.out, "look.usda")
        stage = Usd.Stage.CreateNew(self.path)
        UsdGeom.Xform.Define(stage, "/root")
        stage.SetDefaultPrim(stage.GetPrimAtPath("/root"))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.GetRootLayer().Save()

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)

    def test_every_feature_reads_back_as_written(self):
        UsdMaterials.write(self.path, DOCUMENT, uv_sets=("st", "lightmap"))
        got = UsdMaterials.read(self.path, uv_sets=("st", "lightmap"))
        self.assertJsonClose(_resolved(got), _resolved(DOCUMENT))
        self.assertEqual(got["extensionsUsed"], DOCUMENT["extensionsUsed"])

    def test_an_opacity_is_stated_as_coverage(self):
        # glTF's alpha is how much of the surface is there. USD's own default reads an opacity as glass, which keeps its
        # highlights where it is clear.
        from pxr import Usd

        UsdMaterials.write(self.path, DOCUMENT, uv_sets=("st", "lightmap"))
        stage = Usd.Stage.Open(self.path)
        modes = {m["name"]: stage.GetAttributeAtPath(f"/root/mtl/{m['name']}/surface.inputs:opacityMode") for m in DOCUMENT["materials"]}
        self.assertEqual(
            {name: mode.Get() if mode else None for name, mode in modes.items()},
            {"painted_metal": "presence", "glass": "presence", "screen": None, "clear_but_blended": "presence"},
        )

    def test_the_network_is_what_a_usd_reader_takes(self):
        from pxr import Usd, UsdShade

        UsdMaterials.write(self.path, DOCUMENT, uv_sets=("st", "lightmap"))
        stage = Usd.Stage.Open(self.path)
        surface = UsdShade.Material(stage.GetPrimAtPath("/root/mtl/painted_metal")).ComputeSurfaceSource()[0]
        self.assertEqual(surface.GetIdAttr().Get(), "UsdPreviewSurface")
        rough = surface.GetInput("roughness").GetConnectedSource()
        metal = surface.GetInput("metallic").GetConnectedSource()
        self.assertEqual((rough[0].GetPath(), rough[1]), (metal[0].GetPath(), "g"))  # one packed texture
        self.assertEqual(metal[1], "b")
        normal = UsdShade.Shader(stage.GetPrimAtPath("/root/mtl/painted_metal/normal"))
        self.assertEqual(list(normal.GetInput("bias").Get()), [-0.5, -0.5, -1.0, 0.0])
        reader = UsdShade.Shader(stage.GetPrimAtPath("/root/mtl/painted_metal/uv1"))
        self.assertEqual(reader.GetInput("varname").Get(), "lightmap")

    def test_a_hosts_material_is_written_over_and_keeps_its_bindings(self):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.Open(self.path)
        mesh = UsdGeom.Mesh.Define(stage, "/root/body")
        host = UsdShade.Material.Define(stage, "/root/Looks/painted_metal")
        shader = UsdShade.Shader.Define(stage, "/root/Looks/painted_metal/Principled_BSDF")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 0, 0))
        host.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(host)
        stage.GetRootLayer().Save()

        written = UsdMaterials.write(self.path, DOCUMENT)
        self.assertEqual(written["painted_metal"], "/root/Looks/painted_metal")
        stage = Usd.Stage.Open(self.path)
        bound, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/root/body")).ComputeBoundMaterial()
        self.assertEqual(str(bound.GetPath()), "/root/Looks/painted_metal")
        self.assertFalse(stage.GetPrimAtPath("/root/Looks/painted_metal/Principled_BSDF"))
        self.assertTrue(bound.ComputeSurfaceSource()[0].GetInput("diffuseColor").HasConnectedSource())

    def test_every_prim_of_a_materials_name_is_written(self):
        """A host may write one material under each root that wears it. Only the
        last was written, so a mesh bound to another kept the host's values.
        Fixed: 2026-12-07."""
        from pxr import Usd, UsdGeom, UsdShade

        stage = Usd.Stage.Open(self.path)
        for root in ("a", "b"):
            mesh = UsdGeom.Mesh.Define(stage, f"/root/{root}/body")
            host = UsdShade.Material.Define(stage, f"/root/{root}/mtl/painted_metal")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(host)
        stage.GetRootLayer().Save()
        with self.assertNoLogs("pythontk.file_utils.usd.materials", "WARNING"):
            written = UsdMaterials.write(self.path, DOCUMENT, only_existing=True)
        self.assertEqual(written, {"painted_metal": "/root/a/mtl/painted_metal"})  # the first of them
        stage = Usd.Stage.Open(self.path)
        for root in ("a", "b"):
            bound, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(f"/root/{root}/body")).ComputeBoundMaterial()
            self.assertTrue(bound.ComputeSurfaceSource()[0], root)

    def test_a_write_reaches_the_file_on_disk_when_this_session_holds_the_layer(self):
        """A host re-exported the layer while this process held its last read:
        the write must start from the file, never save the stale copy over it."""
        from pxr import Sdf, Usd, UsdShade

        held = Usd.Stage.Open(self.path)  # noqa: F841 -- the session's hold on the layer
        newer = Sdf.Layer.CreateAnonymous(".usda")
        newer.ImportFromString(Sdf.Layer.FindOrOpen(self.path).ExportToString())
        stage = Usd.Stage.Open(newer)
        UsdShade.Material.Define(stage, "/root/Looks/glass")
        with open(self.path, "w", encoding="utf-8") as fh:  # the re-export, behind pxr's back
            fh.write(newer.ExportToString())

        written = UsdMaterials.write(self.path, DOCUMENT, only_existing=True)
        self.assertEqual(written, {"glass": "/root/Looks/glass"})
        with open(self.path, encoding="utf-8") as fh:
            self.assertIn("Looks", fh.read())

    def test_a_network_another_renderer_reads_is_kept(self):
        from pxr import Gf, Sdf, Usd, UsdShade

        stage = Usd.Stage.Open(self.path)
        host = UsdShade.Material.Define(stage, "/root/Looks/glass")
        preview = UsdShade.Shader.Define(stage, "/root/Looks/glass/Principled_BSDF")
        preview.CreateIdAttr("UsdPreviewSurface")
        host.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")
        mtlx = UsdShade.Shader.Define(stage, "/root/Looks/glass/standard_surface")
        mtlx.CreateIdAttr("ND_standard_surface_surfaceshader")
        mtlx.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.9, 0.9, 1.0))
        host.CreateSurfaceOutput("mtlx").ConnectToSource(mtlx.ConnectableAPI(), "out")
        stage.GetRootLayer().Save()

        UsdMaterials.write(self.path, DOCUMENT, only_existing=True)
        stage = Usd.Stage.Open(self.path)
        material = UsdShade.Material(stage.GetPrimAtPath("/root/Looks/glass"))
        self.assertFalse(stage.GetPrimAtPath("/root/Looks/glass/Principled_BSDF"))  # the preview network gives way
        self.assertTrue(stage.GetPrimAtPath("/root/Looks/glass/standard_surface"))
        self.assertEqual(
            str(material.GetSurfaceOutput("mtlx").GetConnectedSource()[0].GetPath()),
            "/root/Looks/glass/standard_surface",
        )
        self.assertEqual(material.ComputeSurfaceSource()[0].GetIdAttr().Get(), "UsdPreviewSurface")

    def test_values_on_a_materials_interface_are_read_through(self):
        """USD's own shading tutorial (and Omniverse) put a material's values
        on its interface inputs and connect the shaders to them."""
        from pxr import Sdf, Usd, UsdShade

        stage = Usd.Stage.Open(self.path)
        material = UsdShade.Material.Define(stage, "/root/Looks/frame")
        file_in = material.CreateInput("diffuseTexture", Sdf.ValueTypeNames.Asset)
        file_in.Set("./albedo.png")
        rough_in = material.CreateInput("roughness", Sdf.ValueTypeNames.Float)
        rough_in.Set(0.25)
        st_in = material.CreateInput("frame:stPrimvarName", Sdf.ValueTypeNames.String)
        st_in.Set("lightmap")
        surface = UsdShade.Shader.Define(stage, "/root/Looks/frame/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        reader = UsdShade.Shader.Define(stage, "/root/Looks/frame/reader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).ConnectToSource(st_in)
        texture = UsdShade.Shader.Define(stage, "/root/Looks/frame/albedo")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).ConnectToSource(file_in)
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(rough_in)
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        stage.GetRootLayer().Save()

        doc = UsdMaterials.read(self.path, uv_sets=("st", "lightmap"))
        (frame,) = [m for m in doc["materials"] if m["name"] == "frame"]
        pbr = frame["pbrMetallicRoughness"]
        self.assertEqual(doc["images"][doc["textures"][pbr["baseColorTexture"]["index"]]["source"]]["uri"], "./albedo.png")
        self.assertEqual(pbr["baseColorTexture"].get("texCoord"), 1)
        self.assertAlmostEqual(pbr["roughnessFactor"], 0.25)

    def test_an_input_that_reads_no_texture_file_reads_as_no_texture(self):
        from pxr import Gf, Sdf, Usd, UsdShade

        stage = Usd.Stage.Open(self.path)
        material = UsdShade.Material.Define(stage, "/root/Looks/odd")
        surface = UsdShade.Shader.Define(stage, "/root/Looks/odd/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        blank = UsdShade.Shader.Define(stage, "/root/Looks/odd/blank")  # a texture naming no file
        blank.CreateIdAttr("UsdUVTexture")
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(blank.ConnectableAPI(), "rgb")
        graph = UsdShade.NodeGraph.Define(stage, "/root/Looks/odd/graph")  # a source that is no shader
        graph.CreateOutput("out", Sdf.ValueTypeNames.Float).Set(0.5)
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(graph.ConnectableAPI(), "out")
        surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.1, 0.2, 0.3))
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        stage.GetRootLayer().Save()

        (odd,) = UsdMaterials.read(self.path)["materials"]
        self.assertNotIn("baseColorTexture", odd["pbrMetallicRoughness"])
        self.assertNotIn("metallicRoughnessTexture", odd["pbrMetallicRoughness"])
        self.assertJsonClose(odd["emissiveFactor"], [0.1, 0.2, 0.3])

    def test_each_material_prim_is_read_once(self):
        """Two Material prims of one name are two materials (each asset of a
        composed stage keeps its own Looks; 2026-12-04 review: the second was
        dropped), and a material inside an instance is read once, however
        often it is placed."""
        from pxr import Gf, Sdf, Usd, UsdShade

        stage = Usd.Stage.Open(self.path)

        def material(at, rgb):
            made = UsdShade.Material.Define(stage, at)
            surface = UsdShade.Shader.Define(stage, f"{at}/surface")
            surface.CreateIdAttr("UsdPreviewSurface")
            surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            made.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")

        material("/root/a/Metal", (1, 0, 0))
        material("/root/b/Metal", (0, 0, 1))
        stage.CreateClassPrim("/proto")
        material("/proto/Looks/Paint", (0, 1, 0))
        for name in ("p1", "p2"):
            placed = stage.DefinePrim(f"/root/{name}", "Xform")
            placed.GetReferences().AddInternalReference("/proto")
            placed.SetInstanceable(True)
        stage.GetRootLayer().Save()
        materials = UsdMaterials.read(self.path)["materials"]
        self.assertEqual([m["name"] for m in materials], ["Metal", "Metal", "Paint"])
        colors = [m["pbrMetallicRoughness"]["baseColorFactor"][:3] for m in materials]
        self.assertEqual(colors, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])

    def test_a_material_is_named_by_its_display_name(self):
        """A prim name is only a USD spelling of a name: a material's own name,
        when it is no identifier ("Steel, brushed"), is its displayName, the
        name it reads back as (as usd_to_glb names a node)."""
        from pxr import Usd, UsdShade

        stage = Usd.Stage.Open(self.path)
        material = UsdShade.Material.Define(stage, "/root/mtl/Steel__brushed")
        surface = UsdShade.Shader.Define(stage, "/root/mtl/Steel__brushed/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        material.GetPrim().SetDisplayName("Steel, brushed")
        stage.GetRootLayer().Save()
        self.assertEqual([m["name"] for m in UsdMaterials.read(self.path)["materials"]], ["Steel, brushed"])

    def test_an_embedded_map_is_left_out_and_said(self):
        """USD names a map by its file: a GLB's embedded image (a bufferView,
        no uri) is written as no map, its factor kept, and said (2026-12-04
        review: the write raised a KeyError)."""
        document = {
            "images": [{"bufferView": 0, "mimeType": "image/png"}],
            "textures": [{"source": 0}],
            "materials": [
                {"name": "packed", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "baseColorFactor": [0.5, 0.5, 0.5, 1.0]}}
            ],
        }
        with self.assertLogs("pythontk.file_utils.usd.materials", "WARNING") as said:
            UsdMaterials.write(self.path, document)
        self.assertIn("packed", " ".join(said.output))
        (packed,) = UsdMaterials.read(self.path)["materials"]
        self.assertNotIn("baseColorTexture", packed["pbrMetallicRoughness"])
        self.assertJsonClose(packed["pbrMetallicRoughness"]["baseColorFactor"], [0.5, 0.5, 0.5, 1.0])

    def test_roughness_and_metallic_glTF_cannot_read_as_one_image_are_said(self):
        """glTF reads both from ONE texture (G, B). Two maps, each read through
        ``r``, with no packer to make one image of them: left out, each factor
        its own scale on the channel it reads, and said by the material's name
        (2026-12-04 review: the roughness map was bound as both, its blue
        channel driving metalness). Wired as glTF reads them, one map stays."""
        from pxr import Gf, Sdf, Usd, UsdShade

        stage = Usd.Stage.Open(self.path)
        for name, wiring in (("split", (("orm.png", "r", 0.8), ("glow.png", "r", 0.6))), ("packed", (("orm.png", "g", 0.7), ("orm.png", "b", 0.9)))):
            material = UsdShade.Material.Define(stage, f"/root/Looks/{name}")
            surface = UsdShade.Shader.Define(stage, f"/root/Looks/{name}/surface")
            surface.CreateIdAttr("UsdPreviewSurface")
            for input_name, (file, output, scale) in zip(("roughness", "metallic"), wiring):
                texture = UsdShade.Shader.Define(stage, f"/root/Looks/{name}/{input_name}_map")
                texture.CreateIdAttr("UsdUVTexture")
                texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{file}")
                texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(scale, scale, scale, 1.0))
                surface.CreateInput(input_name, Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(), output)
            material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        stage.GetRootLayer().Save()

        with self.assertLogs("pythontk.file_utils.usd.materials", "WARNING") as said:
            doc = UsdMaterials.read(self.path)
        materials = {m["name"]: m["pbrMetallicRoughness"] for m in doc["materials"]}
        self.assertNotIn("metallicRoughnessTexture", materials["split"])
        self.assertJsonClose([materials["split"]["roughnessFactor"], materials["split"]["metallicFactor"]], [0.8, 0.6])
        self.assertIn("split", " ".join(said.output))
        self.assertNotIn("packed", " ".join(said.output))
        packed = materials["packed"]
        self.assertEqual(doc["images"][doc["textures"][packed["metallicRoughnessTexture"]["index"]]["source"]]["uri"], "./orm.png")
        self.assertJsonClose([packed["roughnessFactor"], packed["metallicFactor"]], [0.7, 0.9])

    def test_names_that_spell_alike_as_prims_stay_two_materials(self):
        """A prim name is only a USD spelling of a material's name: names that
        spell alike ("Steel A", "Steel_A") stay two materials, each read back
        by its own name, its displayName, and a second write lands on the
        same prims (2026-12-04 review: the later replaced the earlier, and
        "Brick wall" read back as "Brick_wall")."""
        colors = {"Steel A": [1.0, 0.0, 0.0, 1.0], "Steel_A": [0.0, 0.0, 1.0, 1.0], "Brick wall": [0.6, 0.3, 0.2, 1.0]}
        document = {"materials": [{"name": n, "pbrMetallicRoughness": {"baseColorFactor": c}} for n, c in colors.items()]}
        written = UsdMaterials.write(self.path, document)
        self.assertEqual(len(set(written.values())), 3)
        self.assertEqual(UsdMaterials.write(self.path, document), written)
        got = {m["name"]: m["pbrMetallicRoughness"]["baseColorFactor"] for m in UsdMaterials.read(self.path)["materials"]}
        self.assertJsonClose(got, colors)

    def test_a_hosts_spelling_of_a_name_is_the_prim_written_over(self):
        """A host exports its material "Material.001" as the prim
        ``Material_001``: that prim is the one written (its bindings kept),
        and it reads back by the record's name."""
        from pxr import Usd, UsdShade

        stage = Usd.Stage.Open(self.path)
        host = UsdShade.Material.Define(stage, "/root/Looks/Material_001")
        surface = UsdShade.Shader.Define(stage, "/root/Looks/Material_001/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        host.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        stage.GetRootLayer().Save()
        document = {"materials": [{"name": "Material.001", "pbrMetallicRoughness": {"baseColorFactor": [0.0, 1.0, 0.0, 1.0]}}]}
        written = UsdMaterials.write(self.path, document, only_existing=True)
        self.assertEqual(written, {"Material.001": "/root/Looks/Material_001"})
        self.assertEqual([m["name"] for m in UsdMaterials.read(self.path)["materials"]], ["Material.001"])
        # Two names the host's one prim spells: the later replaces the earlier, and that is said.
        with self.assertLogs("pythontk.file_utils.usd.materials", "WARNING") as said:
            UsdMaterials.write(self.path, {"materials": [{"name": "Material_001"}, {"name": "Material.001"}]}, only_existing=True)
        self.assertIn("'Material_001' and 'Material.001'", " ".join(said.output))

    def test_an_image_is_the_file_its_uri_names(self):
        """glTF's ``uri`` is a URI: percent-encoded, it names the file decoded
        (``brick%20wall.png`` is ``brick wall.png``), and a ``data:`` URI names
        no file, so its map is left out and said, as an embedded image's is
        (2026-12-04 review: both were written as asset paths as they stood,
        neither resolving)."""
        from pxr import Usd, UsdValidation

        with open(os.path.join(self.out, "brick wall.png"), "wb") as fh:
            fh.write(PNG_BYTES)
        document = {
            "images": [{"uri": "brick%20wall.png"}, {"uri": "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()}],
            "textures": [{"source": 0}, {"source": 1}],
            "materials": [
                {"name": "brick", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
                {"name": "inline", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "baseColorFactor": [0.5, 0.5, 0.5, 1.0]}},
            ],
        }
        with self.assertLogs("pythontk.file_utils.usd.materials", "WARNING") as said:
            UsdMaterials.write(self.path, document)
        self.assertIn("inline", " ".join(said.output))
        doc = UsdMaterials.read(self.path)
        materials = {m["name"]: m["pbrMetallicRoughness"] for m in doc["materials"]}
        self.assertEqual(doc["images"][doc["textures"][materials["brick"]["baseColorTexture"]["index"]]["source"]]["uri"], "brick wall.png")
        self.assertNotIn("baseColorTexture", materials["inline"])
        validators = UsdValidation.ValidationRegistry().GetOrLoadAllValidators()
        errors = UsdValidation.ValidationContext(validators).Validate(Usd.Stage.Open(self.path))
        self.assertEqual([str(e.GetMessage()) for e in errors if e.GetType() == UsdValidation.ValidationErrorType.Error], [])

    def test_a_texture_whose_image_only_an_extension_names_is_left_out_and_said(self):
        """A texture may name its image only through an extension
        (``KHR_texture_basisu``'s KTX2, ``EXT_texture_webp``), which USD's
        texture reader does not decode: written as no map and said, as glTF
        has a reader without the extension do; one that also names a
        ``source`` (the fallback every reader decodes) is written with it
        (2026-12-04 review: a KeyError aborted the write)."""
        document = {
            "images": [{"uri": "albedo.ktx2"}, {"uri": "albedo.png"}, {"uri": "glow.webp"}],
            "textures": [
                {"extensions": {"KHR_texture_basisu": {"source": 0}}},
                {"source": 1, "extensions": {"KHR_texture_basisu": {"source": 0}}},
                {"extensions": {"EXT_texture_webp": {"source": 2}}},
            ],
            "materials": [
                {"name": "basis_only", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
                {"name": "with_fallback", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}},
                {"name": "webp_only", "emissiveTexture": {"index": 2}, "emissiveFactor": [1.0, 1.0, 1.0]},
            ],
        }
        with self.assertLogs("pythontk.file_utils.usd.materials", "WARNING") as said:
            UsdMaterials.write(self.path, document)
        text = " ".join(said.output)
        self.assertIn("basis_only", text)
        self.assertIn("webp_only", text)
        self.assertNotIn("with_fallback", text)
        doc = UsdMaterials.read(self.path)
        materials = {m["name"]: m for m in doc["materials"]}
        fallback = materials["with_fallback"]["pbrMetallicRoughness"]["baseColorTexture"]
        self.assertEqual(doc["images"][doc["textures"][fallback["index"]]["source"]]["uri"], "albedo.png")
        self.assertNotIn("baseColorTexture", materials["basis_only"]["pbrMetallicRoughness"])
        self.assertNotIn("emissiveTexture", materials["webp_only"])

    def test_a_layer_pxr_cannot_read_raises(self):
        """A damaged layer is no "no materials" (2026-12-04 review: it read as
        an empty look): pxr's own error, a RuntimeError."""
        path = os.path.join(self.out, "damaged.usda")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("#usda 1.0\n(\n    not usd\n")
        with self.assertRaises(RuntimeError):
            UsdMaterials.read(path)

    def test_a_layer_that_is_not_there_reads_as_no_materials(self):
        doc = UsdMaterials.read(os.path.join(self.out, "missing.usda"))
        self.assertEqual(doc["materials"], [])

    def test_usds_validation_framework_finds_no_error_in_the_layer(self):
        """usdchecker's framework (its ComplianceChecker is deprecated, and
        pythontk[usd]'s usd-core floor ships the framework)."""
        from pxr import Usd, UsdValidation

        UsdMaterials.write(self.path, DOCUMENT, uv_sets=("st", "lightmap"))
        validators = UsdValidation.ValidationRegistry().GetOrLoadAllValidators()
        errors = UsdValidation.ValidationContext(validators).Validate(Usd.Stage.Open(self.path))
        error = UsdValidation.ValidationErrorType.Error
        self.assertEqual([str(e.GetMessage()) for e in errors if e.GetType() == error], [])


if __name__ == "__main__":
    unittest.main()

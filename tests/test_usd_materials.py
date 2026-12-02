# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.file_utils.usd.materials`` -- ``UsdMaterials``: glTF
materials (the ``materials`` record's payload) written as ``UsdPreviewSurface``
networks and read back. Needs ``pxr`` (skipped without it; ``test_usd_layers``
fails under CI instead)."""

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

    def test_the_layer_passes_the_usd_compliance_checker(self):
        from pxr import UsdUtils

        UsdMaterials.write(self.path, DOCUMENT, uv_sets=("st", "lightmap"))
        checker = UsdUtils.ComplianceChecker()
        checker.CheckCompliance(self.path)
        self.assertEqual(list(checker.GetErrors()), [])
        self.assertEqual(list(checker.GetFailedChecks()), [])


if __name__ == "__main__":
    unittest.main()

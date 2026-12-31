# !/usr/bin/python
# coding=utf-8
"""MeshConvert.gltf_to_fbx -- glTF -> FBX with no DCC in the loop, and what
``GltfScene`` tells a receiver beside a file of it (its ``sections``).

Every assertion reads the FBX back through :class:`FbxFile`. Maya's own reading of
it (transforms, joints following the animation, skins binding) was verified in a
fresh mayapy on 2026-10-09. The same scene as a ``.ma`` is ``test_gltf2ma``'s.
Added: 2026-10-09
"""

import base64
import hashlib
import io
import json
import math
import os
import struct
import sys
import unittest
from unittest import mock

from conftest import by_name, pointed
from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.file_utils.mesh_convert import _gltf_scene
from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert
from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
from pythontk.file_utils.mesh_convert.glb.reader import GlbReader
from pythontk.file_utils.temp_artifacts import TempArtifacts
from pythontk.img_utils._img_utils import ImgUtils
from pythontk.math_utils.quaternion import Quaternion

TICKS = 46186158000


def png_bytes(rgba=(255, 0, 0, 255)):
    """A valid 1x1 RGBA PNG."""
    return ImgUtils.encode_png(bytes(rgba), 1, 1)


class GltfBuilder:
    """A glTF document assembled accessor by accessor, written as .glb or .gltf."""

    def __init__(self):
        self.blob = bytearray()
        self.views, self.accessors = [], []
        self.gltf = {"asset": {"version": "2.0"}}

    def _view(self, data):
        while len(self.blob) % 4:
            self.blob.append(0)
        self.views.append(
            {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)}
        )
        self.blob += data
        return len(self.views) - 1

    def accessor(self, values, kind, ctype=5126):
        fmt = {5126: "f", 5123: "H", 5121: "B", 5125: "I"}[ctype]
        flat = [
            v
            for item in values
            for v in (item if isinstance(item, (list, tuple)) else [item])
        ]
        entry = {
            "bufferView": self._view(struct.pack(f"<{len(flat)}{fmt}", *flat)),
            "componentType": ctype,
            "count": len(values),
            "type": kind,
        }
        if kind == "VEC3" and ctype == 5126:
            entry["min"] = [min(v[i] for v in values) for i in range(3)]
            entry["max"] = [max(v[i] for v in values) for i in range(3)]
        self.accessors.append(entry)
        return len(self.accessors) - 1

    def image(self, data, name):
        self.gltf.setdefault("images", []).append(
            {"bufferView": self._view(data), "mimeType": "image/png", "name": name}
        )
        return len(self.gltf["images"]) - 1

    def write_glb(self, path):
        gltf = dict(self.gltf, bufferViews=self.views, accessors=self.accessors)
        gltf["buffers"] = [{"byteLength": len(self.blob)}]
        payload = json.dumps(gltf).encode("utf-8")
        payload += b" " * ((4 - len(payload) % 4) % 4)
        blob = bytes(self.blob) + b"\x00" * ((4 - len(self.blob) % 4) % 4)
        rest = struct.pack("<I4s", len(blob), b"BIN\x00") + blob
        with open(path, "wb") as fh:
            fh.write(struct.pack("<4sII", b"glTF", 2, 20 + len(payload) + len(rest)))
            fh.write(struct.pack("<I4s", len(payload), b"JSON") + payload)
            fh.write(rest)
        return path

    def write_gltf(self, path):
        """The .gltf flavor: JSON beside an external .bin; images as data URIs."""
        gltf = json.loads(json.dumps(dict(self.gltf)))
        for image in gltf.get("images", []):
            view = self.views[image.pop("bufferView")]
            data = bytes(
                self.blob[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]
            )
            image["uri"] = "data:image/png;base64," + base64.b64encode(data).decode()
        gltf.update(bufferViews=self.views, accessors=self.accessors)
        bin_name = os.path.splitext(os.path.basename(path))[0] + ".bin"
        gltf["buffers"] = [{"byteLength": len(self.blob), "uri": bin_name}]
        with open(os.path.join(os.path.dirname(path), bin_name), "wb") as fh:
            fh.write(bytes(self.blob))
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(gltf, fh)
        return path


def scene_builder(animated=True):
    """Root -> two nodes sharing one two-material quad (split at its diagonal
    the way glTF splits a vertex), a matrix-placed group with a leaf marker,
    a skinned triangle on a two-joint chain, and one clip."""
    b = GltfBuilder()
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    uv = [(0, 1), (1, 1), (1, 0), (0, 0)]  # glTF V runs down the image
    normal = [(0, 0, 1)] * 3
    prims = []
    for material, tri in ((0, (0, 1, 2)), (1, (0, 2, 3))):
        prims.append(
            {
                "attributes": {
                    "POSITION": b.accessor([corners[i] for i in tri], "VEC3"),
                    "NORMAL": b.accessor(normal, "VEC3"),
                    "TEXCOORD_0": b.accessor([uv[i] for i in tri], "VEC2"),
                },
                "indices": b.accessor([0, 1, 2], "SCALAR", 5123),
                "material": material,
            }
        )
    skinned = {
        "attributes": {
            "POSITION": b.accessor([(0, 0, 0), (0, 1, 0), (1, 0.5, 0)], "VEC3"),
            "JOINTS_0": b.accessor(
                [(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)], "VEC4", 5121
            ),
            "WEIGHTS_0": b.accessor(
                [(1, 0, 0, 0), (1, 0, 0, 0), (0.5, 0.5, 0, 0)], "VEC4"
            ),
        },
    }
    ibm = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    ibm_j1 = ibm[:12] + [0, -1, 0, 1]
    half = math.sqrt(0.5)
    b.gltf.update(
        scene=0,
        scenes=[{"nodes": [0, 6]}],
        nodes=[
            {"name": "Root", "translation": [0, 1, 0], "children": [1, 2, 3, 5]},
            {"name": "Box.001", "mesh": 0, "translation": [1, 0, 0]},
            {"name": "Box.001", "mesh": 0, "translation": [-1, 0, 0]},
            {
                "name": "Turned",
                # 90 degrees about Y, then 2 m along Z (column-major).
                "matrix": [0, 0, -1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 2, 1],
                "children": [4],
            },
            {"name": "Marker"},
            {"name": "Skinned", "mesh": 1, "skin": 0, "translation": [5, 5, 5]},
            {"name": "J0", "children": [7]},
            {"name": "J1", "translation": [0, 1, 0]},
        ],
        meshes=[
            {"name": "Quad", "primitives": prims},
            {"name": "Tri", "primitives": [skinned]},
        ],
        skins=[
            {
                "joints": [6, 7],
                "inverseBindMatrices": b.accessor([ibm, ibm_j1], "MAT4"),
            }
        ],
        materials=[
            {
                "name": "Mat A",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 1},
                },
                "occlusionTexture": {"index": 1},
            },
            {
                "name": "Mat B",
                "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]},
            },
        ],
        textures=[{"source": 0}, {"source": 1}],
    )
    b.image(png_bytes((255, 0, 0, 255)), "red.png")
    b.image(png_bytes((255, 128, 0, 255)), "orm.png")
    if animated:
        times = [i / 30.0 for i in range(31)]
        b.gltf["animations"] = [
            {
                "name": "Move",
                "samplers": [
                    {
                        "input": b.accessor(times, "SCALAR"),
                        "output": b.accessor([(1 + t, 0, 0) for t in times], "VEC3"),
                    },
                    {
                        # Two keys a second apart: slerped, so resampled per frame.
                        "input": b.accessor([0.0, 1.0], "SCALAR"),
                        "output": b.accessor(
                            [(0, 0, 0, 1), (0, half, 0, half)], "VEC4"
                        ),
                    },
                ],
                "channels": [
                    {"sampler": 0, "target": {"node": 1, "path": "translation"}},
                    {"sampler": 1, "target": {"node": 3, "path": "rotation"}},
                ],
            }
        ]
    return b


class _ConvertCase(unittest.TestCase):
    """A glTF converted, its FBX read back."""

    def setUp(self):
        self.temp = TempArtifacts("test_gltf2fbx", policy="scoped")
        self.dir = self.temp.dir_path()

    def tearDown(self):
        self.temp.cleanup()

    def _convert(self, builder=None, gltf=False, **kw):
        builder = builder or scene_builder()
        src = os.path.join(self.dir, "scene.gltf" if gltf else "scene.glb")
        (builder.write_gltf if gltf else builder.write_glb)(src)
        report = {}
        dst = MeshConvert.gltf_to_fbx(
            src, os.path.join(self.dir, "out.fbx"), overwrite=True, report=report, **kw
        )
        fbx = FbxFile.load(dst, decode_arrays=True)
        asked = {key: kw[key] for key in ("fps", "include_animation") if key in kw}
        scene = _gltf_scene.GltfScene(
            _gltf_scene.GltfDocument(src), texture_dir=self.temp.dir_path(), delivery=kw.get("records", False), **asked
        )
        read = scene.read()
        return dst, fbx, {**read.sections(), "empties": read.empties()}, report

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _objects(fbx, kind):
        objects = next(r for r in fbx.roots if r["name"] == "Objects")
        return [c for c in objects["children"] if c["name"] == kind]

    @staticmethod
    def _name(record):
        return record["props"][1].split(b"\x00\x01")[0].decode()

    @staticmethod
    def _p70(record, name):
        p70 = next(c for c in record["children"] if c["name"] == "Properties70")
        row = next(c for c in p70["children"] if c["props"][0] == name.encode())
        return row["props"][4:]

    @staticmethod
    def _child(record, name):
        return next(c for c in record["children"] if c["name"] == name)

    @staticmethod
    def _links(fbx):
        conns = next(r for r in fbx.roots if r["name"] == "Connections")
        return [tuple(c["props"]) for c in conns["children"]]

    def _models(self, fbx):
        return {self._name(m): m for m in self._objects(fbx, "Model")}

    def _parent(self, fbx, name):
        """The name of model *name*'s parent model, or None at the scene root."""
        models = self._models(fbx)
        names = {m["props"][0]: n for n, m in models.items()}
        child = models[name]["props"][0]
        parents = [
            p
            for _, c, p, *_ in self._links(fbx)
            if c == child and (p == 0 or p in names)
        ]
        self.assertEqual(len(parents), 1, f"{name} links to {parents}")
        return names.get(parents[0])

    def _world_translation(self, fbx, name):
        """Model *name*'s world translation (cm), summed up its parent links --
        exact for the translate-only chains these fixtures build (asserted)."""
        models, world = self._models(fbx), [0.0, 0.0, 0.0]
        while name is not None:
            self.assertEqual(self._p70(models[name], "Lcl Rotation"), [0.0] * 3)
            self.assertEqual(self._p70(models[name], "Lcl Scaling"), [1.0] * 3)
            local = self._p70(models[name], "Lcl Translation")
            world = [w + t for w, t in zip(world, local)]
            name = self._parent(fbx, name)
        return world

    @staticmethod
    def _skinned_with_child(animated=False):
        """The scene with "Accessory" (1 m along Z) parented under the skinned
        node (5 m along each axis, under Root's 1 m along Y)."""
        builder = scene_builder(animated=animated)
        nodes = builder.gltf["nodes"]
        nodes.append({"name": "Accessory", "translation": [0, 0, 1]})
        nodes[5]["children"] = [len(nodes) - 1]
        return builder

    # ------------------------------------------------------------ hierarchy
    @staticmethod
    def _clip(builder, name, node, path, times, values, kind="VEC3", interpolation="LINEAR", pointer=None, ctype=5126):
        """Add a one-channel clip, or the channel to the clip of that name."""
        animations = builder.gltf.setdefault("animations", [])
        clip = next((a for a in animations if a["name"] == name), None)
        if clip is None:
            clip = {"name": name, "samplers": [], "channels": []}
            animations.append(clip)
        clip["samplers"].append(
            {
                "input": builder.accessor(times, "SCALAR"),
                "output": builder.accessor(values, kind, ctype),
                "interpolation": interpolation,
            }
        )
        target = {"path": path}
        if node is not None:
            target["node"] = node
        if pointer:
            target["extensions"] = {"KHR_animation_pointer": {"pointer": pointer}}
        clip["channels"].append({"sampler": len(clip["samplers"]) - 1, "target": target})

    def _windows(self, dst):
        return {name: tuple(round(v, 4) for v in span) for name, span in FbxFile.load(dst).take_windows().items()}

    def _animated(self, fbx, owner, prop):
        """Each take's ``{component: [(seconds, value), ...]}`` of *prop* on the object *owner*."""
        links = self._links(fbx)
        curves = {c["props"][0]: c for c in self._objects(fbx, "AnimationCurve")}
        layers = {link[1]: link[2] for link in links if link[0] == b"OO"}
        stacks = {s["props"][0]: self._name(s) for s in self._objects(fbx, "AnimationStack")}
        out = {}
        for link in links:
            if link[0] != b"OP" or link[2] != owner or link[3] != prop.encode():
                continue
            take = stacks[layers[layers[link[1]]]]
            out[take] = {
                held[3].decode(): [
                    (round(t / TICKS, 4), round(v, 4))
                    for t, v in zip(
                        self._child(curves[held[1]], "KeyTime")["props"][0],
                        self._child(curves[held[1]], "KeyValueFloat")["props"][0],
                    )
                ]
                for held in links
                if held[0] == b"OP" and held[2] == link[1]
            }
        return out


class Gltf2FbxTestCase(_ConvertCase):
    def test_a_delivered_glbs_carrier_is_no_object_of_the_fbx(self):
        """A delivered GLB carries its records on a root-level ``data_export``
        node (2026-12-05): that node is the file's carrier, no object of the
        scene, so the FBX holds one carrier when it carries records -- the
        one its ``materials`` record rides -- and none when it carries none,
        never an empty one. Added: 2026-12-05"""
        builder = scene_builder(animated=False)
        record = {"version": 3, "cues": []}
        builder.gltf["nodes"].append({"name": "data_export", "extras": {"audio": json.dumps(record)}})
        builder.gltf["scenes"][0]["nodes"].append(len(builder.gltf["nodes"]) - 1)
        for records, carriers in ((True, 1), (False, 0)):
            _dst, fbx, _manifest, _report = self._convert(builder, records=records)
            names = [self._name(m) for m in self._objects(fbx, "Model")]
            self.assertEqual(names.count("data_export"), carriers, (records, names))

    def test_every_node_lands_with_a_name_maya_holds(self):
        """Names fold to [A-Za-z0-9_] and collide apart with a numbered tail,
        the spelling the Blender pull's sanitize pass writes."""
        _, fbx, _, report = self._convert()
        models = self._models(fbx)
        self.assertEqual(
            set(models),
            {
                "Root",
                "Box_001",
                "Box_001_001",
                "Turned",
                "Marker",
                "Skinned",
                "J0",
                "J1",
            },
        )
        kinds = {name: m["props"][2].decode() for name, m in models.items()}
        self.assertEqual(kinds["Box_001"], "Mesh")
        self.assertEqual(kinds["Marker"], "Null")
        self.assertEqual(kinds["J1"], "LimbNode")
        self.assertEqual(report["nodes"], 8)

    def test_a_mesh_that_ships_no_normals_is_flat_shaded(self):
        """glTF's rule, on a triangle a hundredth of a millimeter wide too. Added: 2026-12-23"""
        builder = scene_builder(animated=False)
        for primitive in builder.gltf["meshes"][0]["primitives"]:
            del primitive["attributes"]["NORMAL"]
        tilted = [(0, 0, 0), (1e-5, 0, 0), (0, 3e-5, 4e-5)]  # its normal: X across (0, 3, 4)
        builder.gltf["meshes"][0]["primitives"][1]["attributes"]["POSITION"] = builder.accessor(tilted, "VEC3")
        src = builder.write_glb(os.path.join(self.dir, "flat.glb"))
        scene = _gltf_scene.GltfScene(_gltf_scene.GltfDocument(src), texture_dir=self.temp.dir_path()).read()
        normals = list(next(mesh for key, mesh in scene.geometries.items() if key[0] == 0).normals)
        for got, want in zip(normals, [0, 0, 1] * 3 + [0, -0.8, 0.6] * 3):
            self.assertAlmostEqual(got, want, places=6)
        self.assertEqual(len(normals), 18)

    def test_lengths_arrive_in_centimetres(self):
        _, fbx, _, _ = self._convert()
        models = self._models(fbx)
        self.assertEqual(
            self._p70(models["Box_001"], "Lcl Translation"), [100.0, 0.0, 0.0]
        )
        self.assertEqual(
            self._p70(models["Root"], "Lcl Translation"), [0.0, 100.0, 0.0]
        )
        settings = next(r for r in fbx.roots if r["name"] == "GlobalSettings")
        self.assertEqual(self._p70(settings, "UnitScaleFactor"), [1.0])
        self.assertEqual(self._p70(settings, "UpAxis"), [1])

    def test_a_matrix_node_decomposes_to_clean_euler(self):
        _, fbx, _, _ = self._convert()
        turned = self._models(fbx)["Turned"]
        rotation = self._p70(turned, "Lcl Rotation")
        for got, want in zip(rotation, (0.0, 90.0, 0.0)):
            self.assertAlmostEqual(got, want, places=4)
        self.assertEqual(self._p70(turned, "Lcl Translation"), [0.0, 0.0, 200.0])

    def test_a_shared_mesh_is_one_geometry(self):
        _, fbx, _, _ = self._convert()
        models = self._models(fbx)
        quad = next(
            g for g in self._objects(fbx, "Geometry") if self._name(g) == "Quad"
        )
        parents = [
            p for kind, child, p, *_ in self._links(fbx) if child == quad["props"][0]
        ]
        self.assertEqual(
            sorted(parents),
            sorted([models["Box_001"]["props"][0], models["Box_001_001"]["props"][0]]),
        )

    # ------------------------------------------------------------ geometry
    def test_split_vertices_weld_back_into_shared_points(self):
        """glTF split the quad's diagonal into six vertices across two
        primitives; the FBX mesh has its four, and one polygon per triangle."""
        _, fbx, _, _ = self._convert()
        quad = next(
            g for g in self._objects(fbx, "Geometry") if self._name(g) == "Quad"
        )
        self.assertEqual(len(self._child(quad, "Vertices")["props"][0]), 4 * 3)
        index = list(self._child(quad, "PolygonVertexIndex")["props"][0])
        self.assertEqual(len(index), 6)
        self.assertEqual(sum(1 for i in index if i < 0), 2)
        mats = self._child(quad, "LayerElementMaterial")
        self.assertEqual(
            self._child(mats, "MappingInformationType")["props"][0], b"ByPolygon"
        )
        self.assertEqual(list(self._child(mats, "Materials")["props"][0]), [0, 1])

    def test_uv_v_is_flipped_to_fbx_convention(self):
        _, fbx, _, _ = self._convert()
        quad = next(
            g for g in self._objects(fbx, "Geometry") if self._name(g) == "Quad"
        )
        layer = self._child(quad, "LayerElementUV")
        uvs = list(self._child(layer, "UV")["props"][0])
        index = list(self._child(layer, "UVIndex")["props"][0])
        # Corner 0 of the first triangle sat at glTF (0, 1): image bottom-left.
        self.assertEqual(uvs[index[0] * 2 : index[0] * 2 + 2], [0.0, 0.0])
        self.assertEqual(self._child(layer, "Name")["props"][0], b"map1")

    def test_every_uv_set_and_color_is_carried(self):
        """Two UV sets and one color crossed; the rest were left out, unsaid.
        Fixed: 2026-12-15."""
        b = scene_builder(animated=False)
        for prim in b.gltf["meshes"][0]["primitives"]:
            attributes = prim["attributes"]
            for k in (1, 2, 3):
                attributes[f"TEXCOORD_{k}"] = b.accessor([(k / 8, 1.0)] * 3, "VEC2")
            for k, color in enumerate(((1.0, 0.0, 0.0), (0.0, 0.5, 0.0))):
                attributes[f"COLOR_{k}"] = b.accessor([color] * 3, "VEC3")
        _, fbx, _, _ = self._convert(b)
        quad = next(g for g in self._objects(fbx, "Geometry") if self._name(g) == "Quad")
        layers = {"LayerElementUV": {}, "LayerElementColor": {}}
        for child in quad["children"]:
            if child["name"] in layers:
                layers[child["name"]][self._child(child, "Name")["props"][0].decode()] = list(
                    self._child(child, "UV" if child["name"].endswith("UV") else "Colors")["props"][0]
                )
        self.assertEqual(sorted(layers["LayerElementUV"]), ["map1", "map2", "map3", "map4"])
        self.assertEqual(layers["LayerElementUV"]["map4"], [0.375, 0.0])
        self.assertEqual(
            layers["LayerElementColor"], {"colorSet1": [1.0, 0.0, 0.0, 1.0], "colorSet2": [0.0, 0.5, 0.0, 1.0]}
        )
        # Each is in a layer of its own, where a reader finds it.
        held = {}
        for child in quad["children"]:
            if child["name"] == "Layer":
                for element in child["children"]:
                    if element["name"] == "LayerElement":
                        kind = self._child(element, "Type")["props"][0].decode()
                        held.setdefault(kind, []).append(
                            (child["props"][0], self._child(element, "TypedIndex")["props"][0])
                        )
        self.assertEqual(held["LayerElementUV"], [(0, 0), (1, 1), (2, 2), (3, 3)])
        self.assertEqual(held["LayerElementColor"], [(0, 0), (1, 1)])

    def test_a_nodes_custom_properties_are_carried_and_a_deliverys_records_are_not(self):
        """What a node states of its own came in through Blender's importer, and
        was lost, unsaid, without it. A module's carrier arrives as a plain node:
        its records are the delivery's, never the scene's it lands in. Fixed:
        2026-12-15."""
        b = scene_builder(animated=False)
        b.gltf["nodes"][0]["extras"] = {"note": "hello", "count": 3, "on": True, "aim": [1, 2, 3], "held": {"not": "a value"}}
        b.gltf["nodes"].append({"name": "MOD:data_export", "extras": {"audio": "{}"}})
        b.gltf["scenes"][0]["nodes"].append(len(b.gltf["nodes"]) - 1)
        _, fbx, _, _ = self._convert(b)
        models = self._models(fbx)

        def own(model):
            rows = self._child(models[model], "Properties70")["children"]
            return {r["props"][0].decode(): r["props"][4:] for r in rows if r["props"][3] == b"U"}

        self.assertEqual(own("Root"), {"note": [b"hello"], "count": [3], "on": [1], "aim": [1.0, 2.0, 3.0]})
        self.assertEqual(own("MOD_data_export"), {})

    # ------------------------------------------------------------ skins
    def test_a_skin_binds_through_clusters_and_a_bind_pose(self):
        _, fbx, _, report = self._convert()
        models = self._models(fbx)
        self.assertEqual(
            self._p70(models["Skinned"], "Lcl Translation"), [0.0, 0.0, 0.0]
        )
        clusters = {
            self._name(d): d
            for d in self._objects(fbx, "Deformer")
            if d["props"][2] == b"Cluster"
        }
        self.assertEqual(set(clusters), {"J0", "J1"})
        j1 = clusters["J1"]
        self.assertEqual(list(self._child(j1, "Indexes")["props"][0]), [1, 2])
        self.assertEqual(list(self._child(j1, "Weights")["props"][0]), [1.0, 0.5])
        link = list(self._child(j1, "TransformLink")["props"][0])
        self.assertEqual(link[12:15], [0.0, 100.0, 0.0])  # J1's bind world, in cm
        self.assertEqual(report["skins"], 1)
        self.assertEqual(len(self._objects(fbx, "Pose")), 1)

    def test_a_skinned_nodes_children_inherit_it_through_a_pivot(self):
        """glTF ignores a skinned mesh node's own transform for its vertices,
        not for its children. The mesh stays at the root at identity; a Null
        pivot in its place carries the transform the children inherit."""
        _, fbx, manifest, _ = self._convert(self._skinned_with_child())
        self.assertEqual(
            self._world_translation(fbx, "Accessory"), [500.0, 600.0, 600.0]
        )
        models = self._models(fbx)
        pivot = models["Skinned_pivot"]
        self.assertEqual(pivot["props"][2], b"Null")
        self.assertEqual(self._p70(pivot, "Lcl Translation"), [500.0, 500.0, 500.0])
        self.assertEqual(self._parent(fbx, "Skinned_pivot"), "Root")
        self.assertEqual(self._parent(fbx, "Accessory"), "Skinned_pivot")
        self.assertIsNone(self._parent(fbx, "Skinned"))
        self.assertEqual(
            self._p70(models["Skinned"], "Lcl Translation"), [0.0, 0.0, 0.0]
        )
        empties = {e["name"] for e in manifest["empties"]}
        self.assertIn("Skinned_pivot", empties)
        # The bind pose holds the joints and the mesh, never the pivot.
        pose = self._objects(fbx, "Pose")[0]
        posed = {
            self._child(n, "Node")["props"][0]
            for n in pose["children"]
            if n["name"] == "PoseNode"
        }
        self.assertNotIn(pivot["props"][0], posed)
        self.assertIn(models["Skinned"]["props"][0], posed)

    def test_a_childless_skinned_node_gets_no_pivot(self):
        _, fbx, _, report = self._convert()
        models = self._models(fbx)
        self.assertEqual([n for n in models if n.endswith("_pivot")], [])
        self.assertEqual(len(models), report["nodes"])
        self.assertIsNone(self._parent(fbx, "Skinned"))

    def test_a_skinned_node_under_a_skinned_node_chains_both_pivots(self):
        """The inner node's pivot links under the outer one's. A pivot never
        takes a node's name: a node already called "Skinned_pivot" keeps it,
        and the pivot takes the numbered tail."""
        builder = self._skinned_with_child()
        nodes = builder.gltf["nodes"]
        inner, leaf, taken = len(nodes), len(nodes) + 1, len(nodes) + 2
        nodes[5]["children"].append(inner)
        nodes.append(
            {
                "name": "Inner",
                "mesh": 1,
                "skin": 0,
                "translation": [0, 2, 0],
                "children": [leaf],
            }
        )
        nodes.append({"name": "Leaf", "translation": [1, 0, 0]})
        nodes.append({"name": "Skinned_pivot"})
        nodes[0]["children"].append(taken)
        _, fbx, _, _ = self._convert(builder)
        self.assertEqual(self._world_translation(fbx, "Leaf"), [600.0, 800.0, 500.0])
        self.assertEqual(self._parent(fbx, "Leaf"), "Inner_pivot")
        self.assertEqual(self._parent(fbx, "Inner_pivot"), "Skinned_pivot_001")
        self.assertEqual(self._parent(fbx, "Skinned_pivot_001"), "Root")
        self.assertEqual(self._parent(fbx, "Skinned_pivot"), "Root")
        self.assertIsNone(self._parent(fbx, "Inner"))

    def test_a_skinned_nodes_animation_lands_on_its_pivot(self):
        """Its curves drive what its children inherit; on the mesh model they
        would move vertices glTF never moved."""
        builder = self._skinned_with_child(animated=True)
        builder.gltf["animations"][0]["channels"].append(
            {"sampler": 0, "target": {"node": 5, "path": "translation"}}
        )
        _, fbx, _, _ = self._convert(builder)
        names = {m["props"][0]: n for n, m in self._models(fbx).items()}
        driven = {
            (names[link[2]], link[3])
            for link in self._links(fbx)
            if link[0] == b"OP" and link[2] in names
        }
        self.assertIn(("Skinned_pivot", b"Lcl Translation"), driven)
        self.assertNotIn("Skinned", {name for name, _ in driven})

    def test_a_pointer_channel_is_named_among_what_was_skipped(self):
        """A ``KHR_animation_pointer`` channel (an animated material or light
        property) names no node, so it fell out at the node check and the
        report said nothing. This writes no FBX curve for it, and says so."""
        builder = scene_builder()
        pointer = "/materials/0/pbrMetallicRoughness/baseColorFactor"
        builder.gltf["animations"][0]["channels"].append(
            {
                "sampler": 0,
                "target": {
                    "path": "pointer",
                    "extensions": {"KHR_animation_pointer": {"pointer": pointer}},
                },
            }
        )
        _, _, _, report = self._convert(builder)
        self.assertEqual(
            report["skipped"].get("animated properties (KHR_animation_pointer)"), [pointer]
        )

    def test_a_childless_skinned_nodes_animation_is_still_dropped(self):
        builder = scene_builder()
        builder.gltf["animations"][0]["channels"].append(
            {"sampler": 0, "target": {"node": 5, "path": "translation"}}
        )
        _, fbx, _, _ = self._convert(builder)
        skinned = self._models(fbx)["Skinned"]["props"][0]
        self.assertEqual(
            [
                link
                for link in self._links(fbx)
                if link[0] == b"OP" and link[2] == skinned
            ],
            [],
        )

    # ------------------------------------------------------------ animation
    def test_one_clip_keys_at_the_frame_rate_its_spacing_names(self):
        _, fbx, manifest, report = self._convert()
        self.assertEqual(report["fps"], 30.0)
        self.assertEqual(report["animation"], "Move")
        curves = self._objects(fbx, "AnimationCurve")
        lengths = sorted({len(self._child(c, "KeyTime")["props"][0]) for c in curves})
        self.assertEqual(lengths, [31])  # 31 baked keys; 2 slerped keys resampled
        values = [list(self._child(c, "KeyValueFloat")["props"][0]) for c in curves]
        self.assertIn(
            [round(100 + 100 * i / 30.0, 3) for i in range(31)],
            [[round(v, 3) for v in vs] for vs in values],
        )
        self.assertTrue(any(abs(vs[-1] - 90.0) < 1e-3 for vs in values))
        times = list(self._child(curves[0], "KeyTime")["props"][0])
        self.assertEqual((times[0], times[-1]), (0, TICKS))
        scene = manifest.get(HandoffManifest.SCENE)
        self.assertEqual(
            (scene["fps"], scene["frame_start"], scene["frame_end"]), (30.0, 0, 30)
        )

    def test_a_static_file_leaves_the_host_clock_alone(self):
        _, fbx, manifest, _ = self._convert(scene_builder(animated=False))
        self.assertIsNone(manifest.get(HandoffManifest.SCENE))
        self.assertEqual(self._objects(fbx, "AnimationStack"), [])

    def _rotation_keys(self, eulers):
        """The FBX Euler keys of "Marker" keyed one frame apart through the
        rotations *eulers* (XYZ degrees), each its glTF quaternion as stored
        (float32) beside it."""
        builder = scene_builder()
        quats = [Quaternion.from_euler("xyz", e) for e in eulers]
        stored = [struct.unpack("<4f", struct.pack("<4f", *q)) for q in quats]
        anim = builder.gltf["animations"][0]
        anim["samplers"].append(
            {
                "input": builder.accessor([i / 30.0 for i in range(len(quats))], "SCALAR"),
                "output": builder.accessor(stored, "VEC4"),
            }
        )
        anim["channels"].append(
            {"sampler": len(anim["samplers"]) - 1, "target": {"node": 4, "path": "rotation"}}
        )
        _, fbx, _, _ = self._convert(builder)
        marker = self._models(fbx)["Marker"]["props"][0]
        links = self._links(fbx)
        (node,) = [
            link[1]
            for link in links
            if link[0] == b"OP" and link[2] == marker and link[3] == b"Lcl Rotation"
        ]
        curves = {c["props"][0]: c for c in self._objects(fbx, "AnimationCurve")}
        axes = {
            link[3]: list(self._child(curves[link[1]], "KeyValueFloat")["props"][0])
            for link in links
            if link[0] == b"OP" and link[2] == node
        }
        keys = list(zip(axes[b"d|X"], axes[b"d|Y"], axes[b"d|Z"]))
        return keys, stored

    @staticmethod
    def _turn_between(q, euler):
        """Degrees between quaternion *q* and the XYZ Euler rotation *euler*."""
        dot = abs(sum(a * b for a, b in zip(Quaternion.normalize(q), Quaternion.from_euler("xyz", euler))))
        return math.degrees(2.0 * math.acos(min(1.0, dot)))

    def test_a_near_gimbal_key_lands_as_the_turn_it_states(self):
        """A key a hair off gimbal lock (Y 89.99 degrees) keeps its X and Z
        apart: its FBX Euler composes back to the glTF quaternion. The first
        reader folded every key within 4.5e-4 rad of the lock into X -- this
        one 3.5e-3 degrees off (measured 2026-11-01). Added: 2026-11-01"""
        keys, stored = self._rotation_keys([(30.0, 89.99, 20.0), (30.0, 89.99, 20.0)])
        for key, q in zip(keys, stored):
            self.assertLess(self._turn_between(q, key), 1e-3, key)

    def test_a_curve_sweeping_through_gimbal_lock_stays_continuous(self):
        """At the lock only X - Z is fixed, and a key takes the split the key
        before it carried: a turn swept through Y 90 on X stays on X, one on
        Z on Z. A fixed split (all on Z, or all on X) spiked whichever curve
        the sweep did not ride by the whole turn for one frame, composing
        right only AT the frame. Added: 2026-11-01"""
        for turn, lock in (
            ((30.0, 0.0), 90.0),
            ((0.0, 30.0), 90.0),
            ((-20.0, 50.0), 90.0),
            ((-20.0, 50.0), -90.0),
        ):
            with self.subTest(turn=turn, lock=lock):
                ys = [lock + d for d in (-6.0, -3.0, 0.0, 3.0, 6.0)]
                eulers = [(turn[0], y, turn[1]) for y in ys]
                keys, stored = self._rotation_keys(eulers)
                for key, q, want in zip(keys, stored, eulers):
                    self.assertLess(self._turn_between(q, key), 1e-3, key)
                    self.assertAlmostEqual(key[0], want[0], delta=1e-3, msg=key)
                    self.assertAlmostEqual(key[1], want[1], delta=1e-3, msg=key)
                    self.assertAlmostEqual(key[2], want[2], delta=1e-3, msg=key)

    def test_a_non_finite_key_is_refused_by_name(self):
        """glTF allows no NaN or infinity in an animation's values: such a file
        is refused with the node and channel named, and the repair said, never
        an arithmetic error from deep inside a key conversion."""
        builder = scene_builder()
        nan, half = float("nan"), math.sqrt(0.5)
        builder.gltf["animations"][0]["samplers"][1]["output"] = builder.accessor(
            [(nan, nan, nan, nan), (0, half, 0, half)], "VEC4"
        )
        with self.assertRaisesRegex(ValueError, r"'Turned'.*rotation") as caught:
            self._convert(builder)
        self.assertIn("fix_glb_nonfinite_keys", str(caught.exception))
        self.assertFalse(os.path.exists(os.path.join(self.dir, "out.fbx")))

    def test_a_non_finite_key_time_is_refused_by_name(self):
        builder = scene_builder()
        builder.gltf["animations"][0]["samplers"][1]["input"] = builder.accessor(
            [0.0, float("nan")], "SCALAR"
        )
        with self.assertRaisesRegex(ValueError, r"'Turned'.*rotation.*key time"):
            self._convert(builder)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "out.fbx")))

    def test_key_times_that_do_not_increase_are_refused_by_name(self):
        builder = scene_builder()
        builder.gltf["animations"][0]["samplers"][1]["input"] = builder.accessor(
            [0.5, 0.25], "SCALAR"
        )
        with self.assertRaisesRegex(ValueError, r"'Turned'.*rotation.*increase"):
            self._convert(builder)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "out.fbx")))

    def test_a_gltf_refusal_names_no_repair_it_cannot_open(self):
        """``fix_glb_nonfinite_keys`` opens a .glb only: a .gltf refused for a
        non-finite key is not sent to it."""
        builder = scene_builder()
        nan, half = float("nan"), math.sqrt(0.5)
        builder.gltf["animations"][0]["samplers"][1]["output"] = builder.accessor(
            [(nan, nan, nan, nan), (0, half, 0, half)], "VEC4"
        )
        with self.assertRaisesRegex(ValueError, r"'Turned'.*rotation") as caught:
            self._convert(builder, gltf=True)
        self.assertNotIn("fix_glb_nonfinite_keys", str(caught.exception))

    # ------------------------------------------------------------ materials
    def test_images_are_named_for_the_map_they_feed(self):
        """The consumer classifies a manifest file by FILENAME, so an image the
        glTF names "orm.png" lands as <material>_ORM, and the base color as
        <material>_Base_Color -- the Blender pull's naming."""
        _, _, manifest, report = self._convert()
        entries = manifest.get(HandoffManifest.MATERIALS)
        self.assertEqual([e["name"] for e in entries], ["Mat_A", "Mat_B"])
        entry = entries[0]
        # The entry is the material's reading: each image by the channel it
        # drives and the component glTF reads that role from.
        self.assertEqual(
            {
                m["channel"]: (os.path.basename(m["file"]), m.get("output"))
                for m in entry["maps"]
            },
            {
                "baseColor": ("Mat_A_Base_Color.png", None),
                "roughness": ("Mat_A_ORM.png", "g"),
                "metallic": ("Mat_A_ORM.png", "b"),
                "ambientOcclusion": ("Mat_A_ORM.png", "r"),
            },
        )
        self.assertTrue(all(os.path.isfile(m["file"]) for m in entry["maps"]))
        self.assertEqual((entry["family"], entry["shader_type"]), ("pbr", "gltf_pbr"))
        self.assertEqual(MaterialReading.check(entry), [])
        # Every name says what is stated of its file, so a receiver's engine
        # takes both by name.
        placed = MaterialReading.placement(entry)
        self.assertEqual(
            (sorted(os.path.basename(f) for f in placed["named"]), placed["stated"]),
            (["Mat_A_Base_Color.png", "Mat_A_ORM.png"], []),
        )
        self.assertEqual(sorted(entry["objects"]), ["Box_001", "Box_001_001"])
        self.assertEqual(
            sorted(manifest.get(HandoffManifest.SCENE_MATERIALS)), ["Mat_A", "Mat_B"]
        )
        self.assertEqual(report["textures"], 2)

    def _materials(self, materials):
        """The manifest's entries of the test scene converted with *materials*
        in place of its own two, by name."""
        builder = scene_builder(animated=False)
        builder.gltf["materials"] = materials
        _, _, manifest, _ = self._convert(builder)
        return {entry["name"]: entry for entry in manifest.get(HandoffManifest.MATERIALS)}

    def test_a_material_with_no_texture_is_an_entry_of_its_values(self):
        """An untextured material had no entry, so its metal and roughness --
        which FBX's lambert cannot hold -- never crossed. Its factors are its
        reading's values (``props``), in glTF's own defaults. Fixed: 2026-12-03."""
        entries = self._materials(
            [
                {"name": "Mat A", "pbrMetallicRoughness": {}},
                {
                    "name": "Mat B",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1, 0, 0, 0.25],
                        "metallicFactor": 0.75,
                        "roughnessFactor": 0.35,
                    },
                    "emissiveFactor": [0.5, 0.25, 0],
                    "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 4.0}},
                },
            ]
        )
        self.assertEqual(
            entries["Mat_B"]["props"],
            {
                "base_color": [1.0, 0.0, 0.0],
                "metallic": 0.75,
                "roughness": 0.35,
                "emission_color": [0.5, 0.25, 0.0],
                "emission_weight": 4.0,
            },
        )
        # glTF's own defaults where the material says nothing.
        self.assertEqual(
            entries["Mat_A"]["props"],
            {
                "base_color": [1.0, 1.0, 1.0],
                "metallic": 1.0,
                "roughness": 1.0,
                "emission_color": [0.0, 0.0, 0.0],
                "emission_weight": 1.0,
            },
        )
        for entry in entries.values():
            self.assertEqual((entry["maps"], entry["shader_type"]), ([], "gltf_pbr"))
            self.assertEqual(MaterialReading.check(entry), [])
            self.assertTrue(entry["objects"], "the objects that wear it are bound")

    def test_the_carriers_material_agrees_with_its_entry_on_an_unnamed_color(self):
        """A material that names no base color is glTF's default, white: the
        FBX's own material said 0.8 gray where its entry said 1.0, so a
        receiver that read no manifest got another color. Fixed: 2026-12-03."""
        builder = scene_builder(animated=False)
        builder.gltf["materials"] = [{"name": "Mat A"}, {"name": "Mat B"}]
        _, fbx, manifest, _ = self._convert(builder)
        stated = {e["name"]: e["props"]["base_color"] for e in manifest.get(HandoffManifest.MATERIALS)}
        for material in self._objects(fbx, "Material"):
            self.assertEqual(self._p70(material, "DiffuseColor"), stated[self._name(material)])
            self.assertEqual(self._p70(material, "DiffuseColor"), [1.0, 1.0, 1.0])

    def test_an_opacity_is_stated_only_where_the_material_blends(self):
        entries = self._materials(
            [
                {"name": "Mat A", "alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 0.25]}},
                {"name": "Mat B", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 0.25]}},
            ]
        )
        self.assertEqual(entries["Mat_A"]["props"]["opacity"], 0.25)
        self.assertNotIn("opacity", entries["Mat_B"]["props"])

    def test_a_factor_over_its_texture_is_its_weight_or_said(self):
        """glTF multiplies a factor into its texture; a reading states the map,
        the factor as the weight beside it where it is one
        (``MaterialFamilies.gltf_props``), and says what it cannot state."""
        entries = self._materials(
            [
                {
                    "name": "Mat A",
                    "alphaMode": "BLEND",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.5, 0.5, 0.5, 0.5],
                        "baseColorTexture": {"index": 0},
                        "metallicRoughnessTexture": {"index": 1},
                    },
                    "emissiveFactor": [1, 1, 1],
                    "emissiveTexture": {"index": 0},
                },
                {"name": "Mat B"},
            ]
        )
        self.assertEqual(entries["Mat_A"]["props"], {"base_weight": 0.5, "emission_weight": 1.0})
        self.assertEqual(len(entries["Mat_A"]["unread"]), 1)
        self.assertTrue(entries["Mat_A"]["unread"][0].startswith("opacity: "), entries["Mat_A"]["unread"])
        self.assertEqual(
            sorted(m["channel"] for m in entries["Mat_A"]["maps"]),
            ["baseColor", "emission", "metallic", "opacity", "roughness"],
        )

    def test_empties_are_recorded_for_the_locator_repair(self):
        _, _, manifest, _ = self._convert()
        empties = {e["name"] for e in manifest["empties"]}
        self.assertEqual(empties, {"Root", "Turned", "Marker"})

    def test_an_undecodable_ktx2_image_costs_its_texture_not_the_file(self):
        builder = scene_builder(animated=False)
        builder.gltf["textures"][0] = {
            "extensions": {"KHR_texture_basisu": {"source": 0}}
        }
        builder.gltf["images"][0]["mimeType"] = "image/ktx2"
        with mock.patch(
            "pythontk.img_utils.ktx2_encoder.Ktx2Encoder.resolve_ktx", return_value=None
        ):
            _, fbx, manifest, report = self._convert(builder)
        self.assertEqual(report["textures_missing"], 1)
        self.assertIn("textures (not decoded)", report["skipped"])
        self.assertEqual(len(self._objects(fbx, "Geometry")), 2)
        # Its entry says so, and states no value in the map's place: the base
        # color is the image's, which a receiver must not build from a factor.
        entry = manifest.get(HandoffManifest.MATERIALS)[0]
        self.assertNotIn("baseColor", [m["channel"] for m in entry["maps"]])
        self.assertNotIn("base_color", entry["props"])
        self.assertEqual(entry["unread"], ["baseColor: its image could not be decoded"])

    def _webp_builder(self):
        """Texture 0's image as WebP -- what EXT_texture_webp ships, and what
        Maya cannot read (a file node on a .webp reports 0 x 0)."""
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (4, 4), (200, 30, 10)).save(buf, format="WEBP", lossless=True)
        builder = scene_builder(animated=False)
        index = builder.image(buf.getvalue(), "lightmap.png")
        builder.gltf["images"][index]["mimeType"] = "image/webp"
        builder.gltf["textures"][0] = {
            "extensions": {"EXT_texture_webp": {"source": index}}
        }
        return builder

    def _assert_png_red(self, manifest):
        from PIL import Image

        base = next(
            m["file"]
            for m in manifest.get(HandoffManifest.MATERIALS)[0]["maps"]
            if m["channel"] == "baseColor"
        )
        self.assertTrue(base.endswith("Mat_A_Base_Color.png"), base)
        with Image.open(base) as im:
            self.assertEqual(im.format, "PNG")
            self.assertEqual(im.convert("RGB").getpixel((1, 1)), (200, 30, 10))

    def test_a_webp_image_lands_as_png(self):
        _, _, manifest, report = self._convert(self._webp_builder())
        self._assert_png_red(manifest)
        self.assertEqual(report["textures_missing"], 0)

    def test_without_pillow_ffmpeg_decodes_webp(self):
        """mayapy ships no Pillow; FFmpeg decodes the same pixels."""
        import pythontk as ptk

        if not ptk.VidUtils.resolve_ffmpeg(required=False):
            self.skipTest("FFmpeg absent")
        builder = self._webp_builder()  # built WITH Pillow, decoded without
        with mock.patch.dict(sys.modules, {"PIL": None}):
            _, _, manifest, _ = self._convert(builder)
        self._assert_png_red(manifest)

    def test_a_mesh_that_converts_to_nothing_leaves_its_nodes_empty(self):
        builder = scene_builder(animated=False)
        for prim in builder.gltf["meshes"][0]["primitives"]:
            prim["mode"] = 1  # lines: not carried
        _, fbx, _, report = self._convert(builder)
        models = self._models(fbx)
        self.assertEqual(models["Box_001"]["props"][2], b"Null")
        self.assertEqual(report["skipped"]["point/line primitives"], ["Quad"])
        self.assertEqual(report["meshes"], 1)

    # ------------------------------------------------------------ LODs
    @staticmethod
    def _lod_builder(coverage=(0.6, 0.3, 0.0)):
        """``props`` -> ``chair`` (its LOD0 holding MSFT_lod over two levels kept
        out of the node tree, the Scene Exporter's GLB) + ``lamp``."""
        b = GltfBuilder()
        meshes = []
        for size in (1.0, 0.5, 0.25, 2.0):
            corners = [(0, 0, 0), (size, 0, 0), (0, size, 0)]
            meshes.append(
                {
                    "primitives": [
                        {
                            "attributes": {"POSITION": b.accessor(corners, "VEC3")},
                            "indices": b.accessor([0, 1, 2], "SCALAR", 5123),
                        }
                    ]
                }
            )
        lod0 = {"name": "chair_LOD0", "mesh": 0, "extensions": {"MSFT_lod": {"ids": [4, 5]}}}
        if coverage is not None:
            lod0["extras"] = {"MSFT_screencoverage": list(coverage)}
        b.gltf.update(
            scene=0,
            scenes=[{"nodes": [0]}],
            nodes=[
                {"name": "props", "children": [1, 3]},
                {"name": "chair", "translation": [0, 0, 2], "children": [2]},
                lod0,
                {"name": "lamp", "mesh": 3},
                {"name": "chair_LOD1", "mesh": 1},
                {"name": "chair_LOD2", "mesh": 2},
            ],
            meshes=meshes,
            extensionsUsed=["MSFT_lod"],
        )
        return b

    def test_a_glb_lod_group_lands_as_an_fbx_lod_group(self):
        """Every level lands as a mesh under the group (FBX holds levels as
        nodes: engines read the names), and the group carries the LodGroup
        attribute at the GLB's heights, as a DCC's own writer states it."""
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        dst, fbx, _, report = self._convert(self._lod_builder())
        models = self._models(fbx)
        for level in ("chair_LOD0", "chair_LOD1", "chair_LOD2"):
            self.assertEqual(self._parent(fbx, level), "chair")
            self.assertEqual(models[level]["props"][2], b"Mesh")
        self.assertEqual(models["chair"]["props"][2], b"LodGroup")
        self.assertEqual(self._p70(models["chair"], "Lcl Translation"), [0.0, 0.0, 200.0])
        (attribute,) = [
            a for a in self._objects(fbx, "NodeAttribute") if a["props"][2] == b"LodGroup"
        ]
        self.assertEqual(self._p70(attribute, "ThresholdsUsedAsPercentage"), [1])
        self.assertEqual(self._p70(attribute, "Thresholds|Level0"), [60.0, b"cm"])
        self.assertEqual(self._p70(attribute, "Thresholds|Level1"), [30.0, b"cm"])
        self.assertEqual(FbxMedia.lod_heights(dst), {"chair": [0.6, 0.3, 0.0]}, "the round trip")
        self.assertEqual(report["lod_groups"], 1)
        self.assertNotIn("required extensions (ignored)", report["skipped"])

    def test_a_glb_lod_group_without_heights_takes_the_default_ladder(self):
        from pythontk.file_utils.lod_chain import LodChain
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        dst, _, _, _ = self._convert(self._lod_builder(coverage=None))
        self.assertEqual(FbxMedia.lod_heights(dst), {"chair": LodChain.default_heights(3)})

    # ------------------------------------------------------------ containers
    def test_a_gltf_with_an_external_buffer_converts_the_same(self):
        _, fbx, manifest, _ = self._convert(gltf=True)
        self.assertEqual(len(self._models(fbx)), 8)
        maps = manifest.get(HandoffManifest.MATERIALS)[0]["maps"]
        self.assertEqual(len({m["file"] for m in maps}), 2)

    def test_compressed_geometry_is_refused_before_anything_is_written(self):
        builder = scene_builder(animated=False)
        builder.gltf["extensionsRequired"] = ["KHR_draco_mesh_compression"]
        with self.assertRaises(ValueError):
            self._convert(builder)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "out.fbx")))

    def test_an_existing_destination_needs_overwrite(self):
        src = scene_builder().write_glb(os.path.join(self.dir, "a.glb"))
        dst = MeshConvert.gltf_to_fbx(src)
        with self.assertRaises(FileExistsError):
            MeshConvert.gltf_to_fbx(src, dst)

    # ------------------------------------------------------------ math
    def test_an_image_is_named_for_every_role_it_feeds(self):
        suffix = _gltf_scene._Gltf.map_suffix
        self.assertEqual(suffix({"Base Color", "Alpha"}), "Base_Color")
        self.assertEqual(suffix({"Metallic", "Roughness"}), "ORM")
        self.assertEqual(suffix({"Occlusion"}), "Ambient_Occlusion")
        self.assertEqual(suffix({"Normal"}), "Normal_OpenGL")
        self.assertIsNone(suffix(set()))


class TestEveryTake(_ConvertCase):
    """Each of a file's animations is a take of the FBX: its transforms, its
    blend shapes' weights and each node it shows or hides."""

    def test_each_animation_is_a_take_and_the_first_is_current(self):
        builder = scene_builder()
        self._clip(builder, "Back", 1, "translation", [0.0, 2.0], [(2, 0, 0), (1, 0, 0)])
        dst, fbx, manifest, report = self._convert(builder)
        self.assertEqual(self._windows(dst), {"Move": (0.0, 1.0), "Back": (0.0, 2.0)})
        takes = next(r for r in fbx.roots if r["name"] == "Takes")
        self.assertEqual(self._child(takes, "Current")["props"], [b"Move"])
        # A host importing one take onto its timeline takes the first's clock.
        self.assertEqual(manifest.get(HandoffManifest.SCENE)["frame_end"], 30)
        self.assertEqual((report["animation"], report["takes"]), ("Move", ["Move", "Back"]))
        self.assertNotIn("animations", " ".join(report["skipped"]))
        node = self._models(fbx)[self._node_name(builder, 1)]["props"][0]
        keys = self._animated(fbx, node, "Lcl Translation")
        self.assertEqual(keys["Back"]["d|X"], [(0.0, 200.0), (2.0, 100.0)])

    @staticmethod
    def _node_name(builder, index):
        return _gltf_scene._Gltf.safe_name(builder.gltf["nodes"][index]["name"], "")

    def test_a_hidden_node_is_hidden_by_its_visibility_never_its_scale(self):
        """A GLB states presence twice: a stepped scale every viewer plays and
        ``KHR_node_visibility``. FBX has the property itself."""
        builder = scene_builder()
        node = builder.gltf["nodes"][4]
        node["extensions"] = {"KHR_node_visibility": {"visible": True}}
        times = [0.0, 0.5]
        self._clip(builder, "Move", 4, "scale", times, [(1, 1, 1), (0, 0, 0)], interpolation="STEP")
        pointer = "/nodes/4/extensions/KHR_node_visibility/visible"
        self._clip(builder, "Move", None, "pointer", times, [1, 0], "SCALAR", "STEP", pointer, 5121)
        # Another node's own stepped scale is its motion.
        self._clip(builder, "Move", 1, "scale", times, [(1, 1, 1), (0, 0, 0)], interpolation="STEP")
        _, fbx, _, report = self._convert(builder)
        models = self._models(fbx)
        hidden = models[self._node_name(builder, 4)]["props"][0]
        self.assertEqual(self._animated(fbx, hidden, "Lcl Scaling"), {})
        self.assertEqual(
            self._animated(fbx, hidden, "Visibility"), {"Move": {"d|Visibility": [(0.0, 1.0), (0.5, 0.0)]}}
        )
        moved = models[self._node_name(builder, 1)]["props"][0]
        self.assertEqual(list(self._animated(fbx, moved, "Lcl Scaling")), ["Move"])
        self.assertEqual(report["skipped"], {})

    def test_a_node_hidden_at_rest_is_hidden(self):
        builder = scene_builder(animated=False)
        builder.gltf["nodes"][4]["extensions"] = {"KHR_node_visibility": {"visible": False}}
        _, fbx, _, _ = self._convert(builder)
        marker = self._models(fbx)[self._node_name(builder, 4)]
        self.assertEqual(self._p70(marker, "Visibility"), [0.0])

    def _morphing(self, own=()):
        """Two nodes wearing one mesh of two targets; *own* state their own weights."""
        b = GltfBuilder()
        b.gltf.update(
            scenes=[{"nodes": [0, 1]}],
            nodes=[{"name": "Face", "mesh": 0}, {"name": "Twin", "mesh": 0}],
            meshes=[
                {
                    "name": "FaceMesh",
                    "weights": [0.25, 0.0],
                    "extras": {"targetNames": ["smile", "blink"]},
                    "primitives": [
                        {
                            "attributes": {
                                "POSITION": b.accessor([(0, 0, 0), (1, 0, 0), (0, 1, 0)], "VEC3"),
                                "NORMAL": b.accessor([(0, 0, 1)] * 3, "VEC3"),
                            },
                            "targets": [
                                {"POSITION": b.accessor([(0, 0, 0), (0, 0, 0.5), (0, 0, 0)], "VEC3")},
                                {"POSITION": b.accessor([(0, -1, 0), (0, 0, 0), (0, 0, 0)], "VEC3")},
                            ],
                        }
                    ],
                }
            ],
        )
        for index, weights in own:
            b.gltf["nodes"][index]["weights"] = weights
        return b

    def _channels(self, fbx, model):
        """``{target: (percent, its deltas by point)}`` of the mesh *model* wears."""
        links = [link for link in self._links(fbx) if link[0] == b"OO"]
        deformers = {d["props"][0]: d for d in self._objects(fbx, "Deformer")}
        shapes = {g["props"][0]: g for g in self._objects(fbx, "Geometry")}
        geometry = next(c for _k, c, p in links if p == model and c in shapes)
        out = {}
        for _k, blend, parent in links:
            if parent != geometry or blend not in deformers:
                continue
            for _k, channel, held in links:
                if held != blend:
                    continue
                record = deformers[channel]
                shape = shapes[next(c for _k, c, p in links if p == channel)]
                flat = list(self._child(shape, "Vertices")["props"][0])
                points = list(self._child(shape, "Indexes")["props"][0])
                deltas = {p: tuple(flat[3 * i : 3 * i + 3]) for i, p in enumerate(points)}
                out[self._name(record)] = (channel, self._p70(record, "DeformPercent")[0], deltas)
        return out

    def test_a_morph_target_is_a_blend_shape_and_its_weight_is_keyed(self):
        builder = self._morphing()
        self._clip(builder, "Smile", 0, "weights", [0.0, 1.0], [0.0, 0.0, 1.0, 0.5], "SCALAR")
        _, fbx, _, report = self._convert(builder)
        models = self._models(fbx)
        face = self._channels(fbx, models["Face"]["props"][0])
        self.assertEqual({n: (p, d) for n, (_c, p, d) in face.items()}, {
            "smile": (25.0, {1: (0.0, 0.0, 50.0)}),
            "blink": (0.0, {0: (0.0, -100.0, 0.0)}),
        })
        self.assertEqual(
            self._animated(fbx, face["smile"][0], "DeformPercent"),
            {"Smile": {"d|DeformPercent": [(0.0, 0.0), (1.0, 100.0)]}},
        )
        self.assertEqual(
            self._animated(fbx, face["blink"][0], "DeformPercent"),
            {"Smile": {"d|DeformPercent": [(0.0, 0.0), (1.0, 50.0)]}},
        )
        # The twin does not play it: its mesh is its own.
        twin = self._channels(fbx, models["Twin"]["props"][0])
        self.assertEqual(self._animated(fbx, twin["smile"][0], "DeformPercent"), {})
        self.assertEqual(report["skipped"], {})

    def test_a_nodes_own_weights_are_its_meshs(self):
        _, fbx, _, _ = self._convert(self._morphing(own=[(1, [0.0, 1.0])]))
        models = self._models(fbx)
        self.assertEqual([p for _c, p, _d in self._channels(fbx, models["Twin"]["props"][0]).values()], [0.0, 100.0])
        self.assertEqual([p for _c, p, _d in self._channels(fbx, models["Face"]["props"][0]).values()], [25.0, 0.0])

    def test_a_camera_is_a_camera(self):
        builder = scene_builder(animated=False)
        yfov = math.radians(40.0)
        builder.gltf["cameras"] = [
            {"type": "perspective", "name": "Lens", "perspective": {"yfov": yfov, "aspectRatio": 1.5, "znear": 0.1, "zfar": 50.0}},
            {"type": "orthographic", "orthographic": {"xmag": 3.0, "ymag": 2.0, "znear": 0.01, "zfar": 9.0}},
        ]
        nodes = builder.gltf["nodes"]
        nodes += [
            {"name": "Shot", "camera": 0, "translation": [1, 2, 3]},
            {"name": "Plan", "camera": 1, "children": [len(nodes) + 2]},
            {"name": "Held"},
        ]
        builder.gltf["scenes"][0]["nodes"] += [len(nodes) - 3, len(nodes) - 2]
        _, fbx, _, report = self._convert(builder)
        self.assertEqual(report["skipped"], {})
        models = self._models(fbx)
        attributes = {
            parent: next(a for a in self._objects(fbx, "NodeAttribute") if a["props"][0] == child)
            for kind, child, parent in (link for link in self._links(fbx) if len(link) == 3)
            if child in {a["props"][0] for a in self._objects(fbx, "NodeAttribute")}
        }
        shot = models["Shot"]
        self.assertEqual(shot["props"][2], b"Camera")
        self.assertEqual(self._p70(shot, "Lcl Translation"), [100.0, 200.0, 300.0])
        # An FBX camera looks down +X and a glTF one down -Z: the turn between
        # them is the camera's own, so its rotation stays the node's.
        self.assertEqual(self._p70(shot, "PostRotation"), [0.0, -90.0, 0.0])
        lens = attributes[shot["props"][0]]
        high, wide = self._p70(lens, "FilmHeight")[0] * 25.4, self._p70(lens, "FilmWidth")[0] * 25.4
        self.assertAlmostEqual(2.0 * math.atan(high / 2.0 / self._p70(lens, "FocalLength")[0]), yfov, places=6)
        self.assertAlmostEqual(wide / high, 1.5, places=6)
        self.assertEqual((self._p70(lens, "NearPlane"), self._p70(lens, "FarPlane")), ([10.0], [5000.0]))
        # One that holds other nodes is a child of its own: they never take its turn.
        self.assertEqual(models["Plan"]["props"][2], b"Null")
        self.assertEqual(self._parent(fbx, "Held"), "Plan")
        self.assertEqual(self._parent(fbx, "Plan_camera"), "Plan")
        plan = attributes[models["Plan_camera"]["props"][0]]
        self.assertEqual((self._p70(plan, "CameraProjectionType"), self._p70(plan, "OrthoZoom")), ([1], [20.0]))

    def test_a_camera_folds_back_only_where_the_conversion_moved_it(self):
        """REGRESSION (2026-12-09): ``_Fbx2Gltf._hold_cameras`` moves a camera
        onto a turned ``<node>_camera`` only where its node has a child or a
        rotation key, but any camera-only child of that name and turn folded
        back: an authored ``shot01_camera`` vanished from the FBX. And an
        unnamed node's ``node<i>_camera`` never folded back, its base read
        off no name. Added: 2026-12-09"""
        from pythontk.file_utils.mesh_convert._fbx2gltf import _Fbx2Gltf

        builder = scene_builder(animated=False)
        builder.gltf["cameras"] = [{"type": "perspective", "perspective": {"yfov": 0.7, "aspectRatio": 1.5, "znear": 0.1}}]
        nodes = builder.gltf["nodes"]
        base, turn = len(nodes), list(_Fbx2Gltf.CAMERA_TURN)
        nodes += [
            {"name": "shot01", "children": [base + 1]},
            {"name": "shot01_camera", "rotation": turn, "camera": 0},
            {"name": "rig", "children": [base + 3, base + 4]},
            {"name": "rig_camera", "rotation": turn, "camera": 0},
            {"name": "rig_part"},
            {"children": [base + 6, base + 7]},
            {"name": f"node{base + 5}_camera", "rotation": turn, "camera": 0},
            {"name": "loose_part"},
        ]
        builder.gltf["scenes"][0]["nodes"] += [base, base + 2, base + 5]
        _, fbx, _, _ = self._convert(builder)
        kinds = {name: model["props"][2] for name, model in self._models(fbx).items()}
        with self.subTest("shot01"):  # authored: the camera's own node stays, under its Null
            self.assertEqual((kinds.get("shot01"), kinds.get("shot01_camera")), (b"Null", b"Camera"))
            self.assertEqual(self._parent(fbx, "shot01_camera"), "shot01")
        # Moved by the conversion: the camera is its node's again.
        unnamed = f"node{base + 5}"
        for name in ("rig", unnamed):
            with self.subTest(name):
                self.assertEqual(kinds.get(name), b"Camera")
                self.assertNotIn(f"{name}_camera", kinds)


class TestAnFbxFromAGlbStatesItsLights(_ConvertCase):
    """Each ``KHR_lights_punctual`` light is an FBX light by
    ``MeshConvert.FBX_LIGHT_CONVENTION``, shining where the glTF one does,
    and the FBX converts back to the same lights. Added: 2026-12-08"""

    KEY = "KHR_lights_punctual"
    #: glTF's turn from a node's -Y to its child's -Z (x, y, z, w).
    TURN = [-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    LIGHTS = [
        {"type": "point", "name": "Bulb", "color": [1.0, 0.5, 0.25], "intensity": 12.5},
        {"type": "spot", "intensity": 300.0, "spot": {"innerConeAngle": 0.2, "outerConeAngle": 0.6}},
        {"type": "directional", "color": [0.9, 0.95, 1.0], "intensity": 2.5},
        {"type": "point"},
    ]
    #: What glTF means by each of :attr:`LIGHTS`: its own defaults filled in.
    MEANT = [
        {"type": "point", "color": [1.0, 0.5, 0.25], "intensity": 12.5},
        {
            "type": "spot",
            "color": [1.0, 1.0, 1.0],
            "intensity": 300.0,
            "spot": {"innerConeAngle": 0.2, "outerConeAngle": 0.6},
        },
        {"type": "directional", "color": [0.9, 0.95, 1.0], "intensity": 2.5},
        {"type": "point", "color": [1.0, 1.0, 1.0], "intensity": 1.0},
    ]
    #: Each FBX light by its model: the glTF node holding its light, and the light.
    MODELS = {"Lamp": ("Lamp", 0), "Rig_light": ("Rig", 1), "KEY": ("KEY_light", 2), "Glow_light": ("Glow", 3)}

    def _lit(self):
        """The scene, and: a light alone on its node, one on a node holding
        another, one as this pipeline places it (a ``<node>_light`` child
        turned by :attr:`TURN`), and one on a mesh's node."""
        b = scene_builder(animated=False)
        b.gltf["extensionsUsed"] = [self.KEY]
        b.gltf["extensions"] = {self.KEY: {"lights": json.loads(json.dumps(self.LIGHTS))}}
        nodes = b.gltf["nodes"]
        n = len(nodes)
        tilt = [math.sin(0.4), 0.0, 0.0, math.cos(0.4)]
        nodes += [
            {
                "name": "Lamp",
                "translation": [1, 2, 3],
                "rotation": [0.0, math.sin(0.3), 0.0, math.cos(0.3)],
                "extensions": {self.KEY: {"light": 0}},
            },
            {"name": "Rig", "translation": [0, 3, 0], "rotation": tilt, "children": [n + 2], "extensions": {self.KEY: {"light": 1}}},
            {"name": "Held", "translation": [0, 0, 1]},
            {
                "name": "KEY",
                "translation": [4, 5, 6],
                "rotation": list(Quaternion.from_euler("xyz", (30.0, -20.0, 45.0))),
                "children": [n + 4],
            },
            {"name": "KEY_light", "rotation": list(self.TURN), "extensions": {self.KEY: {"light": 2}}},
            {"name": "Glow", "mesh": 0, "translation": [0, 0, -2], "rotation": tilt, "extensions": {self.KEY: {"light": 3}}},
        ]
        b.gltf["scenes"][0]["nodes"] += [n, n + 1, n + 3, n + 5]
        return b

    def _same(self, got, want):
        """*got* holds every value of the FBX or glTF light *want*, to float tolerance."""
        for key, value in want.items():
            if isinstance(value, dict):
                self._same(got[key], value)
            elif isinstance(value, (list, tuple)):
                self.assertEqual(len(got[key]), len(value), key)
                for a, b in zip(got[key], value):
                    self.assertAlmostEqual(a, b, places=6, msg=key)
            elif isinstance(value, str):
                self.assertEqual(got[key], value, key)
            elif isinstance(value, int):  # a bool too: an enum or a switch is an integer in the file
                self.assertEqual(got[key], int(value), key)
                self.assertIsInstance(got[key], int, key)
            else:
                self.assertAlmostEqual(got[key] / value, 1.0, places=5, msg=key)

    def _fbx_turn(self, fbx, name):
        """Model *name*'s world rotation as an FBX reader composes it: each
        model's ``Lcl Rotation``, its ``PostRotation`` undone, up its parents."""
        models, turn = self._models(fbx), list(Quaternion.IDENTITY)
        while name is not None:
            model = models[name]
            rows = {c["props"][0]: c["props"][4:] for c in self._child(model, "Properties70")["children"]}
            own = Quaternion.from_euler("xyz", rows[b"Lcl Rotation"])
            post = Quaternion.from_euler("xyz", rows.get(b"PostRotation", [0.0, 0.0, 0.0]))
            turn = Quaternion.multiply(Quaternion.multiply(own, Quaternion.conjugate(post)), turn)
            name = self._parent(fbx, name)
        return turn

    @staticmethod
    def _gltf_turn(nodes, name):
        """Node *name*'s world rotation."""
        parents = {c: i for i, node in enumerate(nodes) for c in node.get("children", [])}
        index = next(i for i, node in enumerate(nodes) if node.get("name") == name)
        turn = list(Quaternion.IDENTITY)
        while index is not None:
            turn = Quaternion.multiply(nodes[index].get("rotation", Quaternion.IDENTITY), turn)
            index = parents.get(index)
        return turn

    def test_each_light_is_an_fbx_light_by_the_convention(self):
        """``MeshConvert.fbx_light_values`` of what glTF means by it, on a
        centimeter file; an enum and a switch as integers."""
        dst, _fbx, _manifest, report = self._convert(self._lit())
        self.assertEqual(report["skipped"], {})
        held = {light["name"]: light["rows"] for light in FbxFile.load(dst).lights()}
        self.assertEqual(sorted(held), sorted(self.MODELS))
        for model, (_holder, index) in self.MODELS.items():
            want = MeshConvert.fbx_light_values(self.MEANT[index], 0.01)
            self.assertEqual(sorted(held[model]), sorted(want), model)
            self._same(held[model], want)

    def test_each_light_is_its_nodes_own_where_nothing_else_takes_its_turn(self):
        """A light alone on its node is the node's model, turned from glTF's
        -Z to FBX's -Y by its ``PostRotation``; a node holding a mesh or
        other nodes keeps it on a ``<node>_light`` child, which takes the
        turn alone; a light this pipeline placed on a turned child is its
        node's own, unturned, under the node's name."""
        _dst, fbx, manifest, _report = self._convert(self._lit())
        models = self._models(fbx)
        kinds = {name: models[name]["props"][2] for name in ("Lamp", "Rig", "Rig_light", "KEY", "Glow", "Glow_light")}
        self.assertEqual(
            kinds,
            {"Lamp": b"Light", "Rig": b"Null", "Rig_light": b"Light", "KEY": b"Light", "Glow": b"Mesh", "Glow_light": b"Light"},
        )
        self.assertNotIn("KEY_light", models)
        for name in ("Lamp", "Rig_light", "Glow_light"):
            self.assertEqual(self._p70(models[name], "PostRotation"), [-90.0, 0.0, 0.0], name)
        with self.assertRaises(StopIteration):
            self._p70(models["KEY"], "PostRotation")
        self.assertEqual((self._parent(fbx, "Rig_light"), self._parent(fbx, "Held")), ("Rig", "Rig"))
        self.assertEqual(self._parent(fbx, "Glow_light"), "Glow")
        self.assertNotIn("Lamp", [e["name"] for e in manifest["empties"]])

    def test_each_light_shines_where_the_gltf_light_does(self):
        """Down its model's -Y, as every reader of the convention takes it,
        the way the glTF light shines down its node's -Z."""
        b = self._lit()
        _dst, fbx, _manifest, _report = self._convert(b)
        for model, (holder, _index) in self.MODELS.items():
            got = Quaternion.rotate(self._fbx_turn(fbx, model), (0.0, -1.0, 0.0))
            want = Quaternion.rotate(self._gltf_turn(b.gltf["nodes"], holder), (0.0, 0.0, -1.0))
            for a, w in zip(got, want):
                self.assertAlmostEqual(a, w, places=6, msg=model)

    def test_the_fbx_read_as_its_converter_reads_it_states_the_same_lights(self):
        """The loop closed with no converter at hand: the FBX's rows read as
        the FBX converter reads them (its ``Intensity`` over 100, its angles
        in radians), then made glTF's (``state_glb_lights``)."""
        dst = self._convert(self._lit())[0]
        types = {0: "point", 1: "directional", 2: "spot"}
        lights, nodes = [], []
        for light in FbxFile.load(dst).lights():
            rows = light["rows"]
            read = {"type": types[rows["LightType"]], "color": list(rows["Color"]), "intensity": rows["Intensity"] / 100.0}
            if read["type"] == "spot":
                read["spot"] = {k: math.radians(rows[a]) for k, a in (("innerConeAngle", "InnerAngle"), ("outerConeAngle", "OuterAngle"))}
            nodes.append({"name": light["name"], "extensions": {self.KEY: {"light": len(lights)}}})
            lights.append(read)
        converted = GltfBuilder()
        converted.gltf.update(
            scene=0, scenes=[{"nodes": list(range(len(nodes)))}], nodes=nodes,
            extensionsUsed=[self.KEY], extensions={self.KEY: {"lights": lights}},
        )
        glb = converted.write_glb(os.path.join(self.dir, "read.glb"))
        self.assertEqual(MeshConvert.state_glb_lights(glb, dst), [])
        with MeshConvert.open_glb(glb) as edit:
            stated = edit.gltf["extensions"][self.KEY]["lights"]
            names = [n["name"] for n in edit.gltf["nodes"]]
        for model, (_holder, index) in self.MODELS.items():
            self._same(stated[names.index(model)], self.MEANT[index])

    @unittest.skipUnless(
        MeshConvert.resolve_binary(required=False, auto_install=False), "FBX2glTF is not installed"
    )
    def test_each_light_converts_back_to_the_same_light(self):
        """Through the FBX converter: the same numbers, shining the same way
        from the same place; the light placed on a turned child comes back
        so placed, on the node of its name."""
        dst = self._convert(self._lit())[0]
        source = GlbReader.load(os.path.join(self.dir, "scene.glb"))
        back = GlbReader.load(MeshConvert.fbx_to_glb(dst, os.path.join(self.dir, "lit_back.glb")))
        lights = back.gltf["extensions"][self.KEY]["lights"]
        for model, (holder, index) in self.MODELS.items():
            child = back.node_index(f"{model}_light")
            self.assertIsNotNone(child, model)
            node = back.gltf["nodes"][child]
            for a, b in zip(node["rotation"], self.TURN):
                self.assertAlmostEqual(a, b, places=6)
            self._same(lights[node["extensions"][self.KEY]["light"]], self.MEANT[index])
            for got, want in zip(back.world_matrix(child)[2][:3], source.world_matrix(holder)[2][:3]):
                self.assertAlmostEqual(got, want, places=4, msg=model)
            for got, want in zip(back.world_position(child), source.world_position(holder)):
                self.assertAlmostEqual(got, want, places=4, msg=model)
        self.assertEqual(back.node_index("KEY_light_light"), None)

    def test_what_an_fbx_light_has_no_place_for_is_named(self):
        """A light's range, and a node naming no light the file holds."""
        b = self._lit()
        b.gltf["extensions"][self.KEY]["lights"][0]["range"] = 25.0
        b.gltf["nodes"][-1]["extensions"][self.KEY]["light"] = 9
        _dst, fbx, _manifest, report = self._convert(b)
        self.assertEqual(report["skipped"], {"light ranges (KHR_lights_punctual)": ["Lamp"], "lights": ["Glow"]})
        self.assertEqual(self._models(fbx)["Lamp"]["props"][2], b"Light")
        self.assertNotIn("Glow_light", self._models(fbx))

    def test_an_animated_light_value_is_named_where_a_record_plays_the_rest(self):
        """A delivery's records play its materials' animated values; none
        plays a light's, so its channel is named all the same."""
        b = self._lit()
        curves = [{"clip": "Glow", "target": "Marker", "channel": "visibility", "keys": [[0.0, 1.0, "step"], [0.5, 0.0, "step"]]}]
        record = {"version": SceneRecords.VISIBILITY.version, "tracks": [], "curves": curves}
        b.gltf["nodes"].append({"name": "data_export", "extras": {SceneRecords.VISIBILITY.key: json.dumps(record)}})
        b.gltf["scenes"][0]["nodes"].append(len(b.gltf["nodes"]) - 1)
        pointer = f"/extensions/{self.KEY}/lights/0/intensity"
        self._clip(b, "Glow", None, "pointer", [0.0, 1.0], [10.0, 20.0], kind="SCALAR", pointer=pointer)
        report = self._convert(b, records=True)[3]
        self.assertEqual(report["skipped"].get("animated properties (KHR_animation_pointer)"), [pointer])


class TestDeliveredGlb(_ConvertCase):
    """``records=True``: the FBX is the delivery the GLB is, whole."""

    KNOCK = b"RIFF" + b"a knock" * 40

    def _delivered(self, gated=True):
        """A delivered GLB: two shots, one still but for what its records play,
        a sound, an HDR lightmap as its web encoding, and a note."""
        from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord

        b = scene_builder()
        b.gltf["animations"][0]["name"] = "1.2 Move"
        b.gltf["nodes"][4]["name"] = "Marker.001"
        self._clip(b, "1.3 Still", 1, "translation", [0.0, 1.5], [(1, 0, 0), (1, 0, 0)])
        view = b._view(self.KNOCK)
        b.views[view].update(name="knock.wav", extras={"mimeType": "audio/wav"})
        records = {
            "animation": {"version": 3, "fps": 30.0, "shots": [{"clip": "1.2 Move"}, {"clip": "1.3 Still"}]},
            "audio": {
                "version": 3,
                "cues": [{"clip": "1.3 Still", "sound": "knock.wav", "time": 0.5, "offset": 0.0, "stop": 1.0}],
                "media": {"knock.wav": hashlib.sha256(self.KNOCK).hexdigest()},
            },
            "render_effects": {
                "version": SceneRecords.VISIBILITY.version,
                "tracks": [],
                "curves": [
                    {
                        "clip": "1.3 Still",
                        "target": "Marker.001",
                        "channel": "visibility",
                        "keys": [[0.0, 1.0, "step"], [0.5, 0.0, "step"], [1.5, 0.0, "step"]],
                    }
                ],
            },
        }
        for index, held in pointed([(node["name"], None) for node in b.gltf["nodes"]], records).items():
            b.gltf["nodes"][index].setdefault("extras", {})[SceneRecords.OBJECT_ID] = held
        b.gltf["nodes"].append(
            {"name": "data_export", "extras": {key: json.dumps(record) for key, record in records.items()}}
        )
        b.gltf["scenes"][0]["nodes"].append(len(b.gltf["nodes"]) - 1)
        HandoffRecord.put_glb_note(b.gltf, HandoffRecord.block("glb", records, {"application": "a test"}))
        src = b.write_glb(os.path.join(self.dir, "delivery.glb"))
        if gated:
            MeshConvert.apply_glb_visibility(src)
        return src, records

    def _deliver(self, src):
        report = {}
        dst = MeshConvert.gltf_to_fbx(src, os.path.join(self.dir, "delivery.fbx"), records=True, report=report)
        return dst, FbxFile.load(dst, decode_arrays=True), report

    def test_every_record_is_carried_and_named_by_the_note(self):
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        src, records = self._delivered()
        dst, _fbx, _report = self._deliver(src)
        held = by_name(FbxMedia.records(dst))
        for key, record in by_name(records).items():
            self.assertEqual(held.get(key), record, key)
        self.assertIn("materials", held)
        note = FbxMedia.note(dst)
        self.assertEqual(note["extras"]["source"], {"application": "a test"})
        self.assertEqual(set(note["records"]), set(held))

    def test_an_integer_beyond_32_bits_is_carried(self):
        """An FBX ``int`` holds 32 bits and an extra any number: the conversion
        stopped on one. Fixed: 2026-12-07."""
        extras = {"small": -5, "most": 2**31 - 1, "uid": 2**40 + 7, "low": -(2**33), "huge": 2**70}
        b = scene_builder(animated=False)
        b.gltf["nodes"][0]["extras"] = extras
        _dst, fbx, _manifest, _report = self._convert(b, records=True)
        rows = self._child(self._models(fbx)["Root"], "Properties70")["children"]
        named = {row["props"][0].decode(): row["props"] for row in rows}
        held = {key: (named[key][1].decode(), named[key][4]) for key in extras}
        held["huge"] = (held["huge"][0], held["huge"][1].decode())
        self.assertEqual(
            held,
            {
                "small": ("int", -5),
                "most": ("int", 2**31 - 1),
                "uid": ("double", float(2**40 + 7)),
                "low": ("double", float(-(2**33))),
                "huge": ("KString", str(2**70)),  # no number of an FBX holds it exactly
            },
        )

    def test_it_holds_no_transfer_document(self):
        """A delivery, and any FBX an application opens, says nothing beside its
        own nodes. Fixed: 2026-12-17."""
        from pythontk.core_utils.handoff.manifest import HandoffManifest

        src, _records = self._delivered()
        for records in (True, False):
            with self.subTest(records=records):
                dst = MeshConvert.gltf_to_fbx(src, os.path.join(self.dir, "asked.fbx"), overwrite=True, records=records)
                self.assertFalse(HandoffManifest.read(dst))

    def test_a_sound_rides_in_the_fbxs_own_slot_as_it_is(self):
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        dst, _fbx, _report = self._deliver(self._delivered()[0])
        out = self.temp.dir_path()
        self.assertEqual(list(FbxMedia.extract(dst, out, ["knock.wav"])), ["knock.wav"])
        with open(os.path.join(out, "knock.wav"), "rb") as fh:
            self.assertEqual(fh.read(), self.KNOCK)

    def test_the_names_are_the_ones_its_records_name(self):
        """A take and an object are named as the glTF names them: the records
        say "1.3 Still" and "Marker.001", not a name a host would fold."""
        dst, fbx, _report = self._deliver(self._delivered()[0])
        self.assertEqual(self._windows(dst), {"1.2 Move": (0.0, 1.0), "1.3 Still": (0.0, 1.5)})
        self.assertIn("Marker.001", self._models(fbx))

    def test_a_converters_root_is_the_files_own_root(self):
        """FBX2glTF roots a file's nodes under a ``RootNode`` that stands for the
        FBX's scene: a delivery holds none, its records naming no node under it."""
        src, _records = self._delivered()
        with MeshConvert.open_glb(src) as edit:
            scene = edit.gltf["scenes"][0]
            rest = {"translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]}
            edit.gltf["nodes"].append({"name": "RootNode", "children": scene["nodes"], **rest})
            scene["nodes"] = [len(edit.gltf["nodes"]) - 1]
            edit.dirty = True
        _dst, fbx, _report = self._deliver(src)
        self.assertNotIn("RootNode", self._models(fbx))
        self.assertEqual({fbx.object_path(m) for m in self._objects(fbx, "Model")} & {"data_export"}, {"data_export"})

    def test_an_object_is_hidden_as_the_record_says(self):
        for gated in (True, False):
            with self.subTest(gated=gated):
                src, _records = self._delivered(gated)
                _dst, fbx, report = self._deliver(src)
                marker = self._models(fbx)["Marker.001"]["props"][0]
                keys = self._animated(fbx, marker, "Visibility")["1.3 Still"]["d|Visibility"]
                self.assertEqual([v for t, v in keys if t < 0.5], [1.0] * sum(1 for t, _v in keys if t < 0.5))
                self.assertEqual(keys[-1][1], 0.0)
                self.assertEqual(self._animated(fbx, marker, "Lcl Scaling"), {})
                self.assertEqual(report["skipped"], {})
                os.remove(_dst)

    def test_a_lightmap_comes_back_as_the_file_the_record_names(self):
        """A GLB holds an HDR map as 8-bit sRGB times a scale; an FBX embeds
        the map itself."""
        import numpy as np

        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        try:
            import cv2
            from PIL import Image
        except ImportError:
            self.skipTest("cv2 and Pillow write and read the maps")
        src, _records = self._delivered()
        stored = io.BytesIO()
        Image.fromarray(np.full((4, 4, 3), 188, dtype=np.uint8)).save(stored, "PNG")
        with MeshConvert.open_glb(src) as edit:
            MeshConvert._media.put(edit, "Room_Lightmap.exr", stored.getvalue(), "image/png", 4.0)
            name = edit.gltf["nodes"][1]["name"]
            edit.gltf.setdefault("extras", {})["lightmaps"] = {
                "version": SceneRecords.LIGHTMAPS.version,
                "objects": [{"name": name, "map": "Room_Lightmap.exr", "scaleOffset": [1.0, 1.0, 0.0, 0.0], "hierarchy": [name]}],
            }
            edit.dirty = True
        dst, _fbx, _report = self._deliver(src)
        out = self.temp.dir_path()
        self.assertEqual(list(FbxMedia.extract(dst, out, ["Room_Lightmap.exr"])), ["Room_Lightmap.exr"])
        read = cv2.imread(os.path.join(out, "Room_Lightmap.exr"), cv2.IMREAD_UNCHANGED)
        self.assertAlmostEqual(float(np.asarray(read)[0, 0, 0]), 4.0 * ((188 / 255 + 0.055) / 1.055) ** 2.4, places=2)

    @unittest.skipUnless(
        MeshConvert.resolve_binary(required=False, auto_install=False), "FBX2glTF is not installed"
    )
    def test_the_delivery_converts_back(self):
        """A delivered FBX is converted as any is (a file preview's): FBX2glTF
        crashes on a sound in FBX's own slot, so it is handed none, and the GLB
        takes the sound off the delivery."""
        src, records = self._delivered()
        with MeshConvert.open_glb(src) as edit:
            edit.gltf["cameras"] = [{"type": "perspective", "perspective": {"yfov": 0.7, "aspectRatio": 1.5, "znear": 0.1, "zfar": 50.0}}]
            turned = [0.0, math.sin(0.3), 0.0, math.cos(0.3)]
            edit.gltf["nodes"].append({"name": "Shot", "camera": 0, "translation": [1, 2, 3], "rotation": turned})
            edit.gltf["scenes"][0]["nodes"].append(len(edit.gltf["nodes"]) - 1)
            edit.dirty = True
        fbx, _fbx, _report = self._deliver(src)
        back = MeshConvert.fbx_to_glb(fbx, os.path.join(self.dir, "back.glb"))
        with MeshConvert.open_glb(back) as edit:
            gltf = edit.gltf
            self.assertEqual(sorted(a["name"] for a in gltf["animations"]), ["1.2 Move", "1.3 Still"])
            self.assertEqual(MeshConvert._media.sounds_held(edit, ["knock.wav"]), {"knock.wav": self.KNOCK})
            self.assertEqual(gltf["extras"]["audio"], records["audio"])
            shot = next(i for i, n in enumerate(gltf["nodes"]) if n.get("name") == "Shot")
            lens = gltf["cameras"][0]["perspective"]
            self.assertAlmostEqual(lens["yfov"], 0.7, places=3)
            # In meters, as glTF has them: the converter leaves them in centimeters.
            self.assertAlmostEqual(lens["znear"], 0.1, places=4)
            self.assertAlmostEqual(lens["zfar"], 50.0, places=3)
        # It looks where it looked: down its own -Z.
        reader = GlbReader.load(back)
        holder = next(i for i, n in enumerate(gltf["nodes"]) if n.get("camera") is not None)
        look = [-v for v in reader.world_matrix(holder)[2][:3]]
        for got, want in zip(look, (-math.sin(0.6), 0.0, -math.cos(0.6))):
            self.assertAlmostEqual(got, want, places=4)
        for got, want in zip(reader.world_position(shot), (1.0, 2.0, 3.0)):
            self.assertAlmostEqual(got, want, places=4)

    @unittest.skipUnless(
        MeshConvert.resolve_binary(required=False, auto_install=False), "FBX2glTF is not installed"
    )
    def test_an_orthographic_view_converts_back(self):
        """FBX2glTF swaps its near and far planes, states its zoom (30 units of
        the view's width) as half that width, and its height as its width.
        Added: 2026-12-06"""
        builder = scene_builder(animated=False)
        views = [
            {"xmag": 3.0, "ymag": 2.0, "znear": 0.01, "zfar": 9.0},
            {"xmag": 0.5, "ymag": 2.0, "znear": 0.1, "zfar": 50.0},
        ]
        builder.gltf["cameras"] = [{"type": "orthographic", "orthographic": v} for v in views]
        nodes = builder.gltf["nodes"]
        nodes += [{"name": "Plan", "camera": 0}, {"name": "Side", "camera": 1, "children": [len(nodes) + 2]}, {"name": "Held"}]
        builder.gltf["scenes"][0]["nodes"] += [len(nodes) - 3, len(nodes) - 2]
        fbx = self._convert(builder)[0]
        back = MeshConvert.fbx_to_glb(fbx, os.path.join(self.dir, "ortho.glb"))
        with MeshConvert.open_glb(back) as edit:
            read = [c["orthographic"] for c in edit.gltf["cameras"]]
        self.assertEqual(len(read), 2)
        for got, want in zip(sorted(read, key=lambda v: -v["xmag"]), views):
            for key, value in want.items():
                self.assertAlmostEqual(got[key], value, places=4, msg=key)

    def test_a_plain_conversion_carries_none_of_it(self):
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        src, _records = self._delivered()
        dst = MeshConvert.gltf_to_fbx(src, os.path.join(self.dir, "plain.fbx"))
        self.assertEqual(FbxMedia.records(dst), {})
        self.assertIn("Marker_001", self._models(FbxFile.load(dst)))


if __name__ == "__main__":
    unittest.main(verbosity=2)

# !/usr/bin/python
# coding=utf-8
"""MeshConvert.gltf_to_ma -- a glTF as Maya's own scene text, with no Maya in the loop.

Every assertion reads the written file back by the reader a ``.ma`` of Maya's own goes
through (``MaText``, ``MaEval``, ``MaMesh``, ``MaSkin``). That Maya opens it as the same
scene is held where Maya runs. Added: 2026-12-17
"""

import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pythontk as ptk
from pythontk.file_utils.ma_file.ma_nodes import MaNodes
from test_gltf2fbx import GltfBuilder, scene_builder

HALF = math.sqrt(0.5)


def _cube(b):
    """A cube of hard faces, over 24 split vertices, with two UV sets and a color."""
    points, normals, corners = [], [], []
    for axis in range(3):
        for side in (-1, 1):
            u, v, first = (axis + 1) % 3, (axis + 2) % 3, len(points)
            for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                point, normal = [0, 0, 0], [0, 0, 0]
                point[axis], point[u], point[v], normal[axis] = side, x, y, side
                points.append(tuple(point))
                normals.append(tuple(normal))
            corners += [first + k for k in ((0, 1, 2, 0, 2, 3) if side > 0 else (0, 2, 1, 0, 3, 2))]
    return {
        "attributes": {
            "POSITION": b.accessor(points, "VEC3"),
            "NORMAL": b.accessor(normals, "VEC3"),
            "TEXCOORD_0": b.accessor([(0.25, 0.25)] * 24, "VEC2"),
            "TEXCOORD_1": b.accessor([(0.5, 0.25)] * 24, "VEC2"),
            "COLOR_0": b.accessor([(1, 0, 0, 1)] * 24, "VEC4"),
        },
        "indices": b.accessor(corners, "SCALAR", 5123),
        "material": 1,
    }


def _strip(b):
    """A bent strip whose normals are smooth, and one morph target of it."""
    points, normals, corners = [], [], []
    for step in range(5):
        turn = step * math.pi / 8
        for z in (0, 1):
            points.append((math.cos(turn), math.sin(turn), z))
            normals.append((math.cos(turn), math.sin(turn), 0))
    for step in range(0, 8, 2):
        corners += [step, step + 2, step + 1, step + 1, step + 2, step + 3]
    moved = [(0, 0, 0.5 * (k % 2)) for k in range(10)]
    return {
        "attributes": {"POSITION": b.accessor(points, "VEC3"), "NORMAL": b.accessor(normals, "VEC3")},
        "indices": b.accessor(corners, "SCALAR", 5123),
        "targets": [{"POSITION": b.accessor(moved, "VEC3")}],
    }


def rich_builder():
    """``scene_builder``'s scene and what else a glTF holds: a cube with levels of detail,
    a morphing strip, a node that is hidden, a camera and a light that hold a part each, and a
    clip that disagrees with the first."""
    b = scene_builder()
    g = b.gltf
    cube = len(g["meshes"])
    g["meshes"] += [
        {"name": "Cube", "primitives": [_cube(b)]},
        {"name": "Strip", "primitives": [_strip(b)], "weights": [0.25], "extras": {"targetNames": ["wide"]}},
    ]
    n = len(g["nodes"])
    lod = {"extensions": {"MSFT_lod": {"ids": [n + 1]}}, "extras": {"MSFT_screencoverage": [0.5, 0.1]}}
    off = {"KHR_node_visibility": {"visible": False}}
    lit = {"KHR_lights_punctual": {"light": 0}}
    g["nodes"] += [
        {"name": "Crate", "mesh": cube, "translation": [3, 0, 0], **lod},
        {"name": "Crate_LOD1", "mesh": cube, "translation": [3, 0, 0]},
        {"name": "Strip", "mesh": cube + 1, "translation": [0, 0, 3]},
        {"name": "Off", "mesh": cube, "translation": [0, 0, 6], "extensions": off},
        {"name": "Eye", "camera": 0, "translation": [0, 2, 8], "children": [n + 6]},
        {"name": "Lamp", "translation": [0, 4, 0], "rotation": [-HALF, 0, 0, HALF], "extensions": lit, "children": [n + 7]},
        {"name": "Hood", "mesh": cube, "translation": [0, 0, -1]},
        {"name": "Shade", "mesh": cube, "translation": [0, 0, -2]},
    ]
    g["cameras"] = [{"type": "perspective", "perspective": {"yfov": 0.6, "aspectRatio": 1.5, "znear": 0.1, "zfar": 100.0}}]
    g["extensions"] = {
        "KHR_lights_punctual": {
            "lights": [{"type": "spot", "color": [1, 0.5, 0.25], "intensity": 800.0, "spot": {"outerConeAngle": 0.5, "innerConeAngle": 0.25}}]
        }
    }
    g["extensionsUsed"] = ["MSFT_lod", "KHR_node_visibility", "KHR_lights_punctual"]
    g["scenes"][0]["nodes"] += [n, n + 2, n + 3, n + 4, n + 5]
    move = g["animations"][0]
    move["samplers"].append({"input": b.accessor([0.0, 0.5, 1.0], "SCALAR"), "output": b.accessor([0, 1, 0.5], "SCALAR")})
    move["channels"].append({"sampler": 2, "target": {"node": n + 2, "path": "weights"}})
    other = {"input": b.accessor([0.0, 1.0], "SCALAR"), "output": b.accessor([(0, 0, 0), (0, 0, 7)], "VEC3")}
    g["animations"].append(
        {
            "name": "Other",
            "samplers": [other],
            "channels": [{"sampler": 0, "target": {"node": node, "path": "translation"}} for node in (6, 1)],
        }
    )
    return b


class _Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def convert(self, builder, **options):
        """The scene *builder* holds, converted and read back."""
        src = builder.write_glb(os.path.join(self.folder, "a.glb"))
        self.report = {}
        self.path = ptk.MeshConvert.gltf_to_ma(src, overwrite=True, report=self.report, **options)
        self.ma = ptk.MaText.load(self.path)
        self.values = ptk.MaEval(self.ma)
        return self.ma

    def one(self, path):
        (found,) = self.ma.find(path)
        return found

    def stands(self, path):
        """Where the node of that path stands, as rows of a matrix."""
        return np.reshape(self.values.world(self.one(path)), (4, 4))

    def nodes(self):
        return MaNodes(self.values, [self.ma.nodes[uid] for uid in self.ma.roots])

    def mesh(self, path):
        return ptk.MaMesh.of(self.values, self.one(path))

    def keys(self, path, plug):
        """``[(frame, value)]`` of what keys *plug*; None where nothing does."""
        node = self.one(path)
        source = self.values.source(node, self.ma.canon(node, plug))
        return source and sorted(tuple(row) for row in self.values.run(source[0], "keyTimeValue", 2).values())

    def near(self, got, wanted, within=1e-4):
        np.testing.assert_allclose(np.asarray(got, "f8"), np.asarray(wanted, "f8"), atol=within)


class TestPlaces(_Case):
    def test_every_node_stands_where_the_gltf_puts_it(self):
        """Meters arrive in centimeters, a matrix and a quaternion as the turn they state."""
        self.convert(rich_builder(), include_animation=False)
        self.near(self.stands("Root")[3, :3], (0, 100, 0))
        self.near(self.stands("Box_001")[3, :3], (100, 100, 0))
        self.near(self.stands("Marker")[3, :3], (0, 100, 200))
        self.near(self.stands("Turned")[:3, :3], [[0, 0, -1], [0, 1, 0], [1, 0, 0]])
        self.near(self.stands("J1")[3, :3], (0, 100, 0))

    def test_a_part_under_a_camera_or_a_light_stays_where_it_was(self):
        """The FBX carried a camera's own turn on its node, and all under it turned along."""
        self.convert(rich_builder(), include_animation=False)
        self.near(self.stands("Hood")[3, :3], (0, 200, 700))
        self.near(self.stands("Shade")[3, :3], (0, 200, 0))  # 2 m down the light, which looks down

    def test_a_camera_and_a_light_look_down_their_own_minus_z(self):
        for up, down in (("y", (0, -1, 0)), ("z", (0, 0, -1))):
            with self.subTest(up=up):
                self.convert(rich_builder(), include_animation=False, up_axis=up)
                self.near(-self.stands("Lamp_light")[2, :3], down)
                self.near(-self.stands("Eye_camera")[2, :3], (0, 0, -1) if up == "y" else (0, 1, 0))
                self.assertEqual(self.one("Lamp_lightShape").type, "spotLight")
                self.assertEqual(self.one("Eye_cameraShape").type, "camera")

    def test_a_light_says_what_the_gltf_says(self):
        self.convert(rich_builder(), include_animation=False)
        light = self.one("Lamp_lightShape")
        self.near(self.values.three(light, "color"), (1, 0.5, 0.25))
        self.near(self.values.number(light, "coneAngle"), 0.5)  # whole angles, where a glTF's are half
        self.near(self.values.number(light, "penumbraAngle"), 0.25)
        self.assertEqual(self.values.number(light, "decayRate"), 2)

    def test_a_z_up_file_is_the_same_scene_turned(self):
        self.convert(rich_builder(), include_animation=False, up_axis="z")
        self.assertEqual(self.values.up, "z")
        self.near(self.stands("Root")[3, :3], (0, 0, 100))
        self.near(self.stands("Marker")[3, :3], (0, -200, 100))
        self.near(self.stands("Hood")[3, :3], (0, -700, 200))

    def test_a_hidden_node_is_hidden(self):
        self.convert(rich_builder())
        self.assertFalse(self.values.number(self.one("Off"), "visibility", 1.0))
        self.assertTrue(self.values.number(self.one("Strip"), "visibility", 1.0))

    def test_levels_of_detail_switch_under_one_group(self):
        self.convert(rich_builder())
        group = self.one("Crate")
        self.assertEqual(group.type, "lodGroup")
        for index, name in enumerate(("Crate_LOD0", "Crate_LOD1")):
            source = self.values.source(self.one(name), "lodVisibility")
            self.assertEqual((source[0].id, source[1]), (group.id, f"output[{index}]"))

    def test_custom_properties_come_along(self):
        builder = scene_builder()
        builder.gltf["nodes"][4]["extras"] = {"label": "left door", "count": 3}
        self.convert(builder)
        marker = self.one("Marker")
        self.assertEqual(self.values.get(marker, "label"), "left door")
        self.assertEqual(self.values.number(marker, "count"), 3)


    def test_a_custom_property_comes_along_or_is_named(self):
        """One no attribute holds, or named as one of Maya's own, went with no word. Fixed: 2026-12-17"""
        builder = scene_builder()
        extras = {"aim": [1, 2.5, 3], "tags": ["a", "b"], "visibility": 1, "t": 7, "fromFBX": {"isTruePBR": False}}
        builder.gltf["nodes"][0]["extras"] = extras
        with self.assertLogs("pythontk", "WARNING") as said:
            self.convert(builder)
        root = self.one("|Root")
        self.assertEqual([self.values.number(root, f"aim{axis}") for axis in "XYZ"], [1, 2.5, 3])
        self.assertEqual(self.report["skipped"], {"custom properties": ["tags", "visibility", "t"]})
        told = " ".join(said.output)
        self.assertTrue(all(name in told for name in ("tags", "visibility")), told)
        self.assertNotIn("fromFBX", told)  # a converter's own note

    def test_a_matrix_that_flattens_is_a_scale_of_zero(self):
        """It read as a scale of one: what it hid came back. Fixed: 2026-12-17"""
        builder = scene_builder()
        turned = [0, 2, 0, 0, -3, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 1]  # a quarter turn about Z, flat along it
        builder.gltf["nodes"][0].pop("rotation", None)
        for key in ("translation", "scale"):
            builder.gltf["nodes"][0].pop(key, None)
        for matrix in (turned, [0] * 12 + [1, 2, 3, 1]):
            builder.gltf["nodes"][0]["matrix"] = matrix
            self.convert(builder)
            wanted = np.reshape(matrix, (4, 4)).astype("f8")
            wanted[3, :3] *= 100
            self.near(self.stands("|Root"), wanted)

    def test_what_stands_outside_the_scene_is_named(self):
        builder = scene_builder()
        gltf = builder.gltf
        gltf["nodes"].append({"name": "Stray"})
        stray = len(gltf["nodes"]) - 1
        gltf["scenes"].append({"name": "Second", "nodes": [stray]})
        skin = gltf["skins"][0]
        skin["joints"] = [*skin["joints"][:-1], stray]
        move = {"input": builder.accessor([0.0, 1.0], "SCALAR"), "output": builder.accessor([(0, 0, 0), (0, 0, 7)], "VEC3")}
        gltf["animations"].append(
            {"name": "Lost", "samplers": [move], "channels": [{"sampler": 0, "target": {"node": stray, "path": "translation"}}]}
        )
        self.convert(builder)
        wanted = {
            "other scenes": ["Second"],
            "skin joints outside the scene": ["Stray"],
            "keys of nodes outside the scene": ["Stray"],
            "animations that key nothing here": ["Lost"],
        }
        self.assertEqual({what: names for what, names in self.report["skipped"].items() if what in wanted}, wanted)


class TestMeshes(_Case):
    def test_a_shared_mesh_is_one_shape_under_both(self):
        self.convert(scene_builder())
        shape = self.one("|Root|Box_001|Box_001Shape")
        self.assertIs(self.one("|Root|Box_001_001|Box_001Shape"), shape)
        self.assertEqual(len(self.ma.chains(shape.id)), 2)

    def test_split_vertices_weld_and_hard_edges_stay_hard(self):
        self.convert(rich_builder())
        cube = self.mesh("|Crate|Crate_LOD0|Crate_LOD0Shape")
        self.assertEqual((len(cube.points), len(cube.faces)), (8, 12))
        self.assertEqual(sum(hard for _a, _b, hard in cube.edges), 12)  # its 6 diagonals are soft
        strip = self.mesh("StripShapeOrig")
        self.assertEqual((len(strip.points), len(strip.faces)), (10, 8))
        inner = [edge for edge in strip.edges if sum(set(edge[:2]) <= set(face) for face in strip.faces) == 2]
        self.assertFalse(any(hard for _a, _b, hard in inner))

    def test_the_normals_are_the_files(self):
        self.convert(rich_builder())
        cube = self.mesh("|Crate|Crate_LOD0|Crate_LOD0Shape")
        at = iter(cube.corner_normals())  # as Maya shows them: its hard edges give these
        for face in cube.faces:
            corners = np.array([cube.points[point] for point in face])
            flat = np.cross(corners[1] - corners[0], corners[2] - corners[0])
            for _corner in face:
                self.near(next(at), flat / np.linalg.norm(flat))

    def test_every_uv_set_and_color_is_stated(self):
        self.convert(rich_builder())
        cube = self.mesh("|Crate|Crate_LOD0|Crate_LOD0Shape")
        self.assertEqual([name for name, _values, _faces in cube.uv_sets], ["map1", "map2"])
        self.near(cube.uv_sets[0][1], [(0.25, 0.75)])  # a glTF counts V down
        self.near(cube.uv_sets[1][1], [(0.5, 0.75)])
        self.near(cube.color_sets[0][1], [(1, 0, 0, 1)])

    def test_a_corner_of_no_color_has_none(self):
        """All zeros is how an export from Maya says a corner was never colored. Bug, fixed 2026-12-30: a face whose
        first corner has none lost the color of its others."""
        builder = rich_builder()
        (cube,) = (mesh for mesh in builder.gltf["meshes"] if mesh["name"] == "Cube")
        cube["primitives"][0]["attributes"]["COLOR_0"] = builder.accessor([(0, 0, 0, 0)] * 13 + [(0, 0, 0, 1)] * 11, "VEC4")
        self.convert(builder)
        _name, values, corners = self.mesh("|Crate|Crate_LOD0|Crate_LOD0Shape").color_sets[0]
        told = [sum(corner >= 0 for corner in face or ()) for face in corners]
        self.assertEqual(sorted(told), [0] * 6 + [2] * 2 + [3] * 4)
        self.near(values[max(corner for face in corners for corner in face or ())], (0, 0, 0, 1))

    def test_each_face_wears_its_material(self):
        self.convert(scene_builder())
        nodes = self.nodes()
        shape = self.one("|Root|Box_001|Box_001Shape")
        for way in self.ma.chains(shape.id):
            shaders, faces = nodes.worn(shape, way)
            self.assertEqual([shader.name for shader in shaders], ["Mat_A", "Mat_B"])
            self.assertEqual([faces.get(face, 0) for face in range(2)], [0, 1])

    def test_a_mesh_with_no_material_wears_mayas_own(self):
        """The default shader of the Maya the file requires: ``standardSurface1`` from 2024."""
        self.convert(scene_builder())
        shape = self.one("SkinnedShape")
        shaders, _faces = self.nodes().worn(shape, self.ma.chains(shape.id)[0])
        self.assertEqual([shader.name for shader in shaders], ["standardSurface1"])

    def test_a_map_on_the_second_uv_set_reads_that_set(self):
        builder = rich_builder()
        builder.gltf["materials"][1]["emissiveFactor"] = [1, 1, 1]
        builder.gltf["materials"][1]["emissiveTexture"] = {"index": 0, "texCoord": 1}
        self.convert(builder)
        (entry,) = [each for each in ptk.MaReading(self.path).materials()["materials"] if each["name"] == "Mat_B"]
        self.assertEqual([(row["channel"], row["uv"]) for row in entry["maps"]], [("emission", {"set": "map2"})])


class TestDeformation(_Case):
    def test_a_skin_holds_its_joints_weights_and_bind(self):
        self.convert(scene_builder())
        mesh = self.mesh("SkinnedShape")
        skin = ptk.MaSkin(self.values, mesh.skin)
        self.assertEqual([joint.name for joint in skin.joints.values()], ["J0", "J1"])
        weights = {tuple(round(v) for v in mesh.points[p]): row for p, row in skin.weights.items()}
        self.assertEqual(weights[0, 0, 0], {0: 1.0})
        self.assertEqual(weights[0, 100, 0], {1: 1.0})
        self.assertEqual(weights[100, 50, 0], {0: 0.5, 1: 0.5})
        self.near(np.reshape(skin.binds[1], (4, 4))[3, :3], (0, -100, 0))
        self.near(skin.moved(mesh.points), mesh.points)  # bound where its joints stand

    def test_a_morph_target_is_a_blend_shape_at_its_weight(self):
        self.convert(rich_builder(), include_animation=False)
        nodes = self.nodes()
        ((_index, name, weight, shapes),) = nodes.shapes(nodes.of_node[self.one("Strip").id])
        self.assertEqual((name, weight), ("wide", 0.25))
        ((at, moves),) = shapes
        self.assertEqual((at, len(moves)), (1.0, 5))
        self.near(list(moves.values()), [(0, 0, 50)] * 5)


    def test_a_blend_shape_is_read_by_the_name_a_person_gave_it(self):
        """The other app keeps a mesh's shapes under one name (its block of shape keys):
        the name a person gave the blend shape, none where the app made it."""
        self.convert(rich_builder(), include_animation=False)
        (blend,) = [node for node in self.ma.nodes.values() if node.type == "blendShape"]
        for given, read in (("face_BS", "face_BS"), ("blendShape3", "")):
            self.ma.rename(blend, given)
            nodes = self.nodes()
            self.assertEqual(nodes.shapes_name(nodes.of_node[self.one("Strip").id]), read)

class TestMotion(_Case):
    def test_the_first_clip_plays(self):
        self.convert(rich_builder())
        self.assertEqual(self.report["playing"], ["Move"])
        keys = self.keys("Box_001", "translateX")
        self.assertEqual(keys[0], (0.0, 100.0))
        self.near(keys[-1], (30.0, 200.0))
        self.assertIsNone(self.keys("Box_001", "translateY"))  # it stands still
        self.near(self.keys("Strip_shapes", "weight[0]"), [(0, 0), (15, 1), (30, 0.5)])
        turn = self.keys("Turned", "rotateY")
        self.near(turn[-1][1] - turn[0][1], 90.0, within=1e-2)
        self.assertEqual(len(turn), 31)  # a turn between two keys is the one the glTF states

    def test_a_clip_that_disagrees_is_held_beside_whole(self):
        """Nothing in the scene is keyed by it: Maya's Key Stash holds it, as it holds one a
        person parked."""
        self.convert(rich_builder())
        self.assertEqual(self.report["parked"], ["Other"])
        self.assertIsNone(self.keys("J0", "translateZ"))
        scene = ptk.MaTextScene(self.ma)
        (clip,) = ptk.MaKeyStash.read(scene, self.path)
        self.assertEqual((clip.label, clip.metadata["take"]), ("Other", "Other"))
        rows = {(said["node"].name, said["plug"]): [(key.time, key.value) for key in scene.key_curve(said["curve"]).keys] for said in clip.curves}
        self.near(rows["J0", "translateZ"], [(0, 0), (30, 700)])
        self.near(rows["Box_001", "translateZ"], [(0, 0), (30, 700)])

    def test_a_key_of_a_film_rate_is_on_its_frame(self):
        """29.97 is 30000/1001: told by the rounded one, a key drifts off its frame. Fixed: 2026-12-17"""
        builder = scene_builder()
        clip = builder.gltf["animations"][0]
        seconds = [k * 1001 / 30000 for k in range(0, 3001, 1000)] + [3001 * 1001 / 30000]
        clip["samplers"] = [{"input": builder.accessor(seconds, "SCALAR"), "output": builder.accessor([(k, 0, 0) for k in range(5)], "VEC3")}]
        clip["channels"] = [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]
        self.convert(builder, fps=29.97)
        self.near([frame for frame, _value in self.keys("|Root", "tx")], [0, 1000, 2000, 3000, 3001], 2e-4)

    def test_no_clip_is_written_where_none_is_asked_for(self):
        self.convert(rich_builder(), include_animation=False)
        self.assertFalse([n for n in self.ma.nodes.values() if n.type.startswith("animCurve") or n.type == "network"])


class TestMaterials(_Case):
    def test_the_images_are_written_beside_and_read(self):
        self.convert(scene_builder())
        files = [self.values.get(node, "fileTextureName") for node in self.ma.nodes.values() if node.type == "file"]
        self.assertEqual(len(files), 2)
        for path in files:
            self.assertTrue(os.path.isfile(path), path)
        entries = {entry["name"]: entry for entry in ptk.MaReading(self.path).materials()["materials"]}
        self.assertEqual(set(entries), {"Mat_A", "Mat_B"})  # the bare mesh wears Maya's default: no material

    def test_the_document_beside_it_holds_what_the_file_does_not_say(self):
        """Its instances, lights and clips are the file's own to state."""
        self.convert(rich_builder())
        self.assertFalse({"instances", "lights", "rig", "empties"} & set(ptk.HandoffManifest.read(self.path)))


    def test_a_material_is_told_by_the_name_the_file_gives_it(self):
        """One named as a material of Maya's own is numbered, and read of the file by the
        shader's name: no note beside it says another."""
        builder = scene_builder()
        builder.gltf["materials"][0]["name"] = "lambert1"
        ma = self.convert(builder)
        self.assertFalse(ptk.HandoffManifest.read(self.path).carries("materials"))
        manifest = ptk.MaReading(self.path).manifest()
        told = [entry["name"] for entry in manifest["materials"]]
        self.assertEqual([ma.find(name)[0].type for name in told], ["standardSurface"] * len(told))
        self.assertLessEqual(set(told), set(manifest["scene_materials"]))


class TestTheCall(_Case):
    def test_an_existing_file_is_kept_unless_asked(self):
        src = scene_builder().write_glb(os.path.join(self.folder, "a.glb"))
        dst = os.path.join(self.folder, "a.ma")
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write("mine")
        with self.assertRaises(FileExistsError):
            ptk.MeshConvert.gltf_to_ma(src, dst)
        with open(dst, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "mine")

    def test_geometry_it_cannot_unpack_is_refused_before_anything_is_written(self):
        builder = scene_builder()
        builder.gltf["extensionsRequired"] = ["KHR_draco_mesh_compression"]
        src = builder.write_glb(os.path.join(self.folder, "a.glb"))
        with self.assertRaises(Exception) as raised:
            ptk.MeshConvert.gltf_to_ma(src)
        self.assertIn("KHR_draco_mesh_compression", str(raised.exception))
        self.assertEqual(os.listdir(self.folder), ["a.glb"])

    def test_a_file_with_no_scene_is_an_empty_one(self):
        self.convert(GltfBuilder())
        self.assertFalse([n for n in self.ma.nodes.values() if n.type in ("transform", "mesh") and not n.name.startswith(":")])


if __name__ == "__main__":
    unittest.main()

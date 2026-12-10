# !/usr/bin/python
# coding=utf-8
"""MeshConvert.scale_glb_roots -- a written GLB's length unit, changed at its roots.

Each root node and each key of a channel that moves or scales one is scaled;
what hangs under a root rides it and is left as written. Added: 2026-12-09
"""

import json
import struct
import unittest

from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert
from pythontk.file_utils.temp_artifacts import TempArtifacts

_WIDTH = {1: "SCALAR", 3: "VEC3", 4: "VEC4", 16: "MAT4"}


def _glb(path, nodes, samplers=(), channels=(), external=False):
    """A GLB of *nodes* whose one clip has *samplers* (``(times, values)``,
    each value a tuple) and *channels* (``(sampler, node, path)``). With
    *external* its buffer names a file instead of the BIN."""
    views, accessors, bin_chunk = [], [], b""

    def add(floats, count, kind):
        nonlocal bin_chunk
        payload = struct.pack(f"<{len(floats)}f", *floats)
        views.append({"buffer": 0, "byteOffset": len(bin_chunk), "byteLength": len(payload)})
        accessors.append({"bufferView": len(views) - 1, "componentType": 5126, "count": count, "type": kind})
        bin_chunk += payload
        return len(accessors) - 1

    gltf_samplers = []
    for times, values in samplers:
        flat = [c for v in values for c in v]
        gltf_samplers.append(
            {
                "input": add(times, len(times), "SCALAR"),
                "output": add(flat, len(values), _WIDTH[len(values[0])]),
                "interpolation": "LINEAR",
            }
        )
    gltf = {"asset": {"version": "2.0"}, "nodes": nodes, "scenes": [{"nodes": [0]}], "scene": 0}
    if gltf_samplers:
        gltf["animations"] = [
            {
                "name": "clip",
                "samplers": gltf_samplers,
                "channels": [{"sampler": s, "target": {"node": n, "path": p}} for s, n, p in channels],
            }
        ]
        gltf.update(bufferViews=views, accessors=accessors)
        buffer = {"byteLength": len(bin_chunk)}
        if external:
            buffer["uri"] = "keys.bin"
        gltf["buffers"] = [buffer]
    payload = json.dumps(gltf).encode("utf-8")
    payload += b" " * ((4 - len(payload) % 4) % 4)
    rest = b"" if external or not bin_chunk else struct.pack("<I4s", len(bin_chunk), b"BIN\x00") + bin_chunk
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(payload) + len(rest)))
        fh.write(struct.pack("<I4s", len(payload), b"JSON") + payload)
        fh.write(rest)
    return path


def _keys(path, node, target_path):
    """The values the clip's channel on *node*'s *target_path* plays."""
    edit = MeshConvert._read_glb(path)
    clip = edit.gltf["animations"][0]
    for channel in clip["channels"]:
        if channel["target"] == {"node": node, "path": target_path}:
            output = clip["samplers"][channel["sampler"]]["output"]
            return [struct.unpack("<3f", key) for key in MeshConvert._accessor_elements(edit, output)]
    return None


class ScaleGlbRootsTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = TempArtifacts("test_glb_units", policy="scoped")

    def tearDown(self):
        self.temp.cleanup()

    def _path(self):
        return self.temp.path(extension=".glb")

    def assertNear(self, got, want):
        self.assertEqual(len(got), len(want), (got, want))
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, places=6, msg=(got, want))

    def test_a_root_and_its_keys_scale_and_what_hangs_under_it_rides(self):
        path = _glb(
            self._path(),
            [
                {"name": "root", "translation": [0.0, 2.0, 0.0], "children": [1]},
                {"name": "kid", "translation": [1.0, 0.0, 0.0]},
            ],
            samplers=[([0.0, 1.0], [(0.0, 2.0, 0.0), (0.0, 4.0, 0.0)]), ([0.0, 1.0], [(1.0, 1.0, 1.0), (2.0, 2.0, 2.0)])],
            channels=[(0, 0, "translation"), (1, 0, "scale")],
        )
        self.assertEqual(MeshConvert.scale_glb_roots(path, 0.01), 1)
        nodes = MeshConvert._read_glb(path).gltf["nodes"]
        self.assertNear(nodes[0]["translation"], [0.0, 0.02, 0.0])
        self.assertNear(nodes[0]["scale"], [0.01, 0.01, 0.01])
        self.assertEqual(nodes[1], {"name": "kid", "translation": [1.0, 0.0, 0.0]})
        self.assertNear([c for key in _keys(path, 0, "translation") for c in key], [0.0, 0.02, 0.0, 0.0, 0.04, 0.0])
        self.assertNear([c for key in _keys(path, 0, "scale") for c in key], [0.01] * 3 + [0.02] * 3)

    def test_a_matrix_root_scales_its_top_three_rows(self):
        matrix = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0, 4.0, 5.0, 1.0]
        path = _glb(self._path(), [{"name": "root", "matrix": matrix}])
        self.assertEqual(MeshConvert.scale_glb_roots(path, 2.0), 1)
        node = MeshConvert._read_glb(path).gltf["nodes"][0]
        self.assertNear(node["matrix"], [2.0, 0, 0, 0, 0, 2.0, 0, 0, 0, 0, 2.0, 0, 6.0, 8.0, 10.0, 1.0])
        self.assertNotIn("scale", node)

    def test_a_sampler_a_child_shares_keeps_the_childs_keys_as_written(self):
        path = _glb(
            self._path(),
            [{"name": "root", "children": [1]}, {"name": "kid"}],
            samplers=[([0.0, 1.0], [(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])],
            channels=[(0, 0, "translation"), (0, 1, "translation")],
        )
        MeshConvert.scale_glb_roots(path, 0.5)
        self.assertNear([c for key in _keys(path, 0, "translation") for c in key], [0.5, 0, 0, 1.0, 0, 0])
        self.assertNear([c for key in _keys(path, 1, "translation") for c in key], [1.0, 0, 0, 2.0, 0, 0])

    def test_a_factor_of_one_leaves_the_file_as_written(self):
        path = _glb(self._path(), [{"name": "root", "translation": [0.0, 2.0, 0.0]}])
        with open(path, "rb") as fh:
            before = fh.read()
        self.assertEqual(MeshConvert.scale_glb_roots(path, 1.0), 0)
        with open(path, "rb") as fh:
            self.assertEqual(fh.read(), before)

    def test_keys_it_cannot_rewrite_raise_and_nothing_is_written(self):
        path = _glb(
            self._path(),
            [{"name": "root", "translation": [0.0, 2.0, 0.0]}],
            samplers=[([0.0, 1.0], [(0.0, 2.0, 0.0), (0.0, 4.0, 0.0)])],
            channels=[(0, 0, "translation")],
            external=True,
        )
        with open(path, "rb") as fh:
            before = fh.read()
        with self.assertRaises(ValueError):
            MeshConvert.scale_glb_roots(path, 0.01)
        with open(path, "rb") as fh:
            self.assertEqual(fh.read(), before)


if __name__ == "__main__":
    unittest.main()

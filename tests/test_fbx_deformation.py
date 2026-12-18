# !/usr/bin/python
# coding=utf-8
"""Unit tests for :meth:`pythontk.FbxMedia.state_deformation`: a mesh's sampled
points, stated in a written FBX as blend shapes any reader plays.

Added: 2026-12-15 (a mesh moved by a wave or a lattice landed frozen in every
reader of the file, with nothing said).
"""

import math
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pythontk.file_utils.mesh_convert._fbx_writer import FbxNode, FbxWriter  # noqa: E402
from pythontk.file_utils.mesh_convert.fbx_file import FbxFile  # noqa: E402
from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia  # noqa: E402
from pythontk.file_utils.temp_artifacts import TempArtifacts  # noqa: E402

FPS = 24
TICKS = FbxFile.TICKS_PER_SECOND
SIDE = 9


def grid():
    """``(points, faces)``: a 10 by 10 sheet of 8 by 8 quads, facing up."""
    points = np.array([(10.0 * x / 8, 0.0, 10.0 * z / 8) for z in range(SIDE) for x in range(SIDE)])
    faces = [
        (z * SIDE + x, (z + 1) * SIDE + x, (z + 1) * SIDE + x + 1, z * SIDE + x + 1)
        for z in range(SIDE - 1)
        for x in range(SIDE - 1)
    ]
    return points, faces


def write_meshes(path, names, takes=(), scale=1.0, skinned=(), groups=None):
    """An FBX of one sheet per name in *names* at *scale* of the host's unit,
    each under the group *groups* names for it, with empty *takes* ``{name:
    (first frame, last frame)}``; a name in *skinned* has a skin already."""
    w, points, faces = FbxWriter, *grid()
    objects, links = FbxNode("Objects"), FbxNode("Connections")
    uid = iter(range(1000, 99999))
    corners = [c if n < 3 else -c - 1 for face in faces for n, c in enumerate(face)]
    for at, name in enumerate(names):
        model, mesh = next(uid), next(uid)
        above = (groups or {}).get(at)
        if above:
            group = next(uid)
            objects.add("Model", w.i64(group), f"{above}\x00\x01Model", "Null").add("Version", 232)
            links.add("C", "OO", w.i64(group), w.i64(0))
        objects.add("Model", w.i64(model), f"{name}\x00\x01Model", "Mesh").add("Version", 232)
        shape = objects.add("Geometry", w.i64(mesh), f"{name}\x00\x01Geometry", "Mesh")
        shape.add("Vertices", w.array("d", (points * scale).ravel().tolist()))
        shape.add("PolygonVertexIndex", w.array("i", corners))
        links.add("C", "OO", w.i64(model), w.i64(group if above else 0))
        links.add("C", "OO", w.i64(mesh), w.i64(model))
        if name in skinned:
            skin = next(uid)
            objects.add("Deformer", w.i64(skin), f"{name}\x00\x01Deformer", "Skin").add("Version", 101)
            links.add("C", "OO", w.i64(skin), w.i64(mesh))
    played = FbxNode("Takes")
    for name, (first, last) in dict(takes).items():
        stack = objects.add("AnimationStack", w.i64(next(uid)), f"{name}\x00\x01AnimStack", "").add("Properties70")
        for row, frame in (("LocalStart", first), ("LocalStop", last)):
            stack.p(row, "KTime", "Time", "", w.i64(round(frame * TICKS / FPS)))
    definitions = FbxNode("Definitions")
    definitions.add("Count", len(objects.children))
    return w.write(path, [*w.header_records("pythontk test"), definitions, objects, links, played])


def played(path, name, frame, take=None):
    """*name*'s points at *frame*, as a reader of the FBX plays its shapes: the
    sheet, and each shape at its curve's percent there."""
    fbx = FbxFile.load(path, decode_arrays=True)
    records = {r["props"][0]: r for r in fbx.iter_objects()}
    children = {}
    for _kind, child, parent, prop in fbx.connections():
        children.setdefault(parent, []).append((child, prop))

    def below(uid, kind):
        return [c for c, _p in children.get(uid, ()) if records[c]["name"] == kind]

    def array(uid, tag):
        return np.array(next(c["props"][0] for c in records[uid]["children"] if c["name"] == tag))

    stacks = [u for u, r in records.items() if r["name"] == "AnimationStack"]
    stack = next(u for u in stacks if take in (None, fbx.object_name(records[u])))
    layer = below(stack, "AnimationLayer")[0]
    model = next(u for u, r in records.items() if r["name"] == "Model" and fbx.object_name(r) == name)
    mesh = below(model, "Geometry")[0]
    points = array(mesh, "Vertices").reshape(-1, 3).copy()
    for blend in below(mesh, "Deformer"):
        for channel in below(blend, "Deformer"):
            shape = below(channel, "Geometry")[0]
            percent = 0.0
            for node in below(channel, "AnimationCurveNode"):
                if node not in below(layer, "AnimationCurveNode"):
                    continue
                curve = below(node, "AnimationCurve")[0]
                times = array(curve, "KeyTime") * FPS / TICKS
                percent = np.interp(frame, times, array(curve, "KeyValueFloat"))
            points[array(shape, "Indexes")] += percent / 100 * array(shape, "Vertices").reshape(-1, 3)
    return points


class StateDeformation(unittest.TestCase):
    def setUp(self):
        self.tmp = TempArtifacts("fbx_deformation", policy="scoped")
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.dir_path(), "sheet.fbx")
        self.rest, _faces = grid()
        self.frames = range(1, 25)

    def sampled(self, at, rest=None):
        return {
            "times": [f / FPS for f in self.frames],
            "points": np.array([at(f) for f in self.frames]),
            "rest": self.rest if rest is None else rest,
        }

    def wave(self, frame):
        moved = self.rest.copy()
        moved[:, 1] = np.sin(moved[:, 0] + 0.4 * (frame - 1)) - np.sin(moved[:, 0])
        return moved

    def lifted(self, frame, upto=30):
        moved = self.rest.copy()
        moved[:upto, 1] += 6.0 * (frame - 1) / 23
        return moved

    def assertPlays(self, at, frames=None, name="sheet", scale=1.0, take=None):
        for frame in frames or self.frames:
            off = np.abs(played(self.path, name, frame, take) - at(frame) * scale).max()
            self.assertLess(off, 2e-3 * scale, f"frame {frame}")

    def test_a_part_lifted_plays_by_one_shape_of_the_points_it_moves(self):
        write_meshes(self.path, ["sheet"], {"Take 001": (1, 24)})
        report = FbxMedia.state_deformation(self.path, {"sheet": self.sampled(self.lifted)})
        self.assertEqual(report, {"shapes": {"sheet": 1}, "still": {}, "near": {}})
        self.assertPlays(self.lifted)
        shapes = [r for r in FbxFile.load(self.path, decode_arrays=True).iter_objects() if r["name"] == "Geometry" and r["props"][2] == b"Shape"]
        self.assertEqual(len(next(c["props"][0] for c in shapes[0]["children"] if c["name"] == "Indexes")), 30)

    def test_a_travelling_wave_plays_whole_and_no_weight_is_below_zero(self):
        write_meshes(self.path, ["sheet"], {"Take 001": (1, 24)})
        report = FbxMedia.state_deformation(self.path, {"sheet": self.sampled(self.wave)})
        self.assertLessEqual(report["shapes"]["sheet"], 4)
        self.assertPlays(self.wave)
        curves = [r for r in FbxFile.load(self.path, decode_arrays=True).iter_objects() if r["name"] == "AnimationCurve"]
        values = [v for r in curves for c in r["children"] if c["name"] == "KeyValueFloat" for v in c["props"][0]]
        self.assertGreaterEqual(min(values), 0.0)
        self.assertLessEqual(max(values), 100.001)

    def test_each_take_plays_its_own_window(self):
        write_meshes(self.path, ["sheet"], {"first": (1, 10), "second": (11, 24)})
        FbxMedia.state_deformation(self.path, {"sheet": self.sampled(self.wave)})
        self.assertPlays(self.wave, range(1, 11), take="first")
        self.assertPlays(self.wave, range(11, 25), take="second")

    def test_a_file_nothing_else_moves_in_gains_the_take_it_plays_on(self):
        write_meshes(self.path, ["sheet"])
        FbxMedia.state_deformation(self.path, {"sheet": self.sampled(self.lifted)}, take="Scene")
        self.assertEqual(FbxFile.load(self.path).take_windows(), {"Scene": (1 / FPS, 1.0)})
        self.assertPlays(self.lifted)

    def test_the_files_own_unit_for_the_points_is_found(self):
        write_meshes(self.path, ["sheet"], {"Take 001": (1, 24)}, scale=100.0)
        FbxMedia.state_deformation(self.path, {"sheet": self.sampled(self.wave)})
        self.assertPlays(self.wave, scale=100.0)

    def test_a_file_written_undeformed_plays_from_that_pose(self):
        """A host may write a mesh as it is without its deformer, wherever the
        scene stands: it names both poses."""
        write_meshes(self.path, ["sheet"], {"Take 001": (1, 24)})
        poses = np.array([self.lifted(12), self.rest])
        report = FbxMedia.state_deformation(self.path, {"sheet": self.sampled(self.lifted, rest=poses)})
        self.assertEqual(report["shapes"], {"sheet": 1})
        self.assertPlays(self.lifted)

    def test_a_shape_states_how_far_it_turns_each_points_normal(self):
        def slope(frame):  # up to 45 degrees
            moved = self.rest.copy()
            moved[:, 1] = moved[:, 0] * (frame - 1) / 23
            return moved

        write_meshes(self.path, ["sheet"], {"Take 001": (1, 24)})
        FbxMedia.state_deformation(self.path, {"sheet": self.sampled(slope)})
        shape = next(r for r in FbxFile.load(self.path, decode_arrays=True).iter_objects() if r["name"] == "Geometry" and r["props"][2] == b"Shape")
        turned = np.array(next(c["props"][0] for c in shape["children"] if c["name"] == "Normals")).reshape(-1, 3)
        half = math.sqrt(0.5)
        self.assertLess(np.abs(turned - (-half, half - 1.0, 0.0)).max(), 1e-6)

    def test_a_mesh_it_cannot_state_is_named_with_the_reason_and_the_file_left(self):
        write_meshes(self.path, ["skinned", "other", "twin", "twin"], {"Take 001": (1, 24)}, skinned=["skinned"])
        before = open(self.path, "rb").read()
        fewer = {key: value[:, :40] if key == "points" else value for key, value in self.sampled(self.lifted).items()}
        turned = self.sampled(self.lifted, rest=self.rest[:, [1, 0, 2]] * 1.0)
        report = FbxMedia.state_deformation(
            self.path,
            {"skinned": self.sampled(self.lifted), "other": fewer, "gone": self.sampled(self.lifted)},
        )
        self.assertEqual(sorted(report["still"]), ["gone", "other", "skinned"])
        self.assertIn("skin", report["still"]["skinned"])
        self.assertIn("81 points of it and the scene 40", report["still"]["other"])
        self.assertIn("no mesh of that name", report["still"]["gone"])
        report = FbxMedia.state_deformation(self.path, {"other": turned, "twin": self.sampled(self.lifted)})
        self.assertIn("a pose the scene does not", report["still"]["other"])
        self.assertIn("twin", report["still"])
        self.assertEqual(open(self.path, "rb").read(), before)

    def test_a_path_tells_two_meshes_of_one_name_apart(self):
        write_meshes(self.path, ["sheet", "sheet"], {"Take 001": (1, 24)}, groups={0: "left", 1: "right"})
        report = FbxMedia.state_deformation(self.path, {"|right|sheet": self.sampled(self.lifted)})
        self.assertEqual(report["shapes"], {"|right|sheet": 1})

    def test_a_mesh_that_holds_still_adds_nothing(self):
        write_meshes(self.path, ["sheet"], {"Take 001": (1, 24)})
        before = open(self.path, "rb").read()
        report = FbxMedia.state_deformation(self.path, {"sheet": self.sampled(lambda f: self.rest)})
        self.assertEqual(report, {"shapes": {}, "still": {}, "near": {}})
        self.assertEqual(open(self.path, "rb").read(), before)

    def test_motion_past_what_one_mesh_is_given_is_the_nearest_and_says_so(self):
        noise = np.random.default_rng(7).normal(size=(100, SIDE * SIDE, 3))
        self.frames = range(1, 101)
        write_meshes(self.path, ["sheet"], {"Take 001": (1, 100)})
        report = FbxMedia.state_deformation(self.path, {"sheet": self.sampled(lambda f: self.rest + noise[f - 1])})
        self.assertEqual(list(report["near"]), ["sheet"])
        off = max(np.linalg.norm(played(self.path, "sheet", f) - self.rest - noise[f - 1], axis=1).max() for f in (1, 50, 100))
        self.assertLessEqual(off, report["near"]["sheet"] + 1e-3)

    def test_a_long_clip_of_few_points_is_solved_by_its_points(self):
        """A curve of 50 points over a 4,742 frame scene took minutes each: the fit
        solved a matrix of the frames' size (2026-12-16)."""
        self.frames = range(1, 601)
        write_meshes(self.path, ["sheet"], {"Take 001": (1, 600)})
        with mock.patch.object(np.linalg, "eigh", wraps=np.linalg.eigh) as solve:
            report = FbxMedia.state_deformation(self.path, {"sheet": self.sampled(self.wave)})
        self.assertEqual([call.args[0].shape for call in solve.call_args_list], [(self.rest.size,) * 2])
        self.assertLessEqual(report["shapes"]["sheet"], 4)
        self.assertPlays(self.wave, frames=(1, 7, 300, 600))


if __name__ == "__main__":
    unittest.main()

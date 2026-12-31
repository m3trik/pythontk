# !/usr/bin/python
# coding=utf-8
"""``MaCurve``: a key curve of a ``.ma`` as Maya 2025 plays it, measured (``fixtures/ma_curve_law_measured.json.gz``: 622
curves drawn at random, saved, opened again and asked: every kind of tangent on either side of a key, weighted and not,
stated ones upright and too long for their span, every infinity, whole and split frames of eight time units, frames past a
million, and driven keys; ``{unit: [the scene, {curve: [inputs, values] or [[dx, dy into its keys, dx, dy out of them]]}]}``).

``MaMatrix``: a size of 0 as Maya 2025 makes a matrix of it, and what its nodes read of one, measured
(``ma_least_sizes_measured.json.gz``: transforms, joints, ``composeMatrix`` and parent constraints of sizes of 0 and next to it,
drawn at random; ``{"ma": the scene, "truth": {plug: its numbers}, "parts": [[a matrix, the scale, shear and
rotate a decomposeMatrix gives of it]]}``), and the scenes of them (``ma_sized_to_nothing``, ``ma_held_by_nothing``) frame by frame."""

import gzip
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_parts import MaParts

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
FIXTURE = os.path.join(FIXTURES, "ma_curve_law_measured.json.gz")


class CurveLaw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(FIXTURE, "rt", encoding="utf-8") as held:
            measured = json.load(held)
        cls.scenes, cls.blank = [], []  # (values, {curve: what was measured}) of each time unit; the scene again, to write in
        with tempfile.TemporaryDirectory() as home:
            for unit, (scene, rows) in measured.items():
                path = os.path.join(home, f"{unit}.ma")
                with open(path, "w", encoding="utf-8") as file:
                    file.write(scene)
                cls.scenes.append((ptk.MaEval(ptk.MaText.load(path)), rows))
                cls.blank.append(ptk.MaText.load(path))

    def sampled(self):
        """``(values, node, inputs, what Maya gives there)`` of each curve that was asked its values: an angle in radians."""
        for values, rows in self.scenes:
            for name, (at, *gives) in rows.items():
                if gives:
                    yield values, values.scene.find(name)[0], np.array(at), np.array(gives[0])

    def assertPlays(self, node, at, got, want, near):
        off = np.abs(np.asarray(got) - want) / np.maximum(1.0, np.abs(want))
        worst = int(np.argmax(off))
        self.assertLessEqual(off[worst], near, (node.name, node.type, at[worst], got[worst], want[worst], int((off > near).sum())))

    def test_a_curve_plays_as_maya_plays_it(self):
        """Bug, fixed 2026-12-30: a tangent slow, fast, plateau or eased one of the newer ways was read as an auto one, a
        weighted one too long for its span bent it another way, a clamped one lay level where Maya's does not, a curve went
        on past its ends by another slope, and a driven one held its keys finer than Maya does: 3% of a random curve's values."""
        for values, node, at, want in self.sampled():
            curve, rate = values.curve(node), values.fps if node.is_time_curve else 1.0
            with self.subTest(node.name, fps=values.fps):
                self.assertPlays(node, at, [curve.at(x / rate) for x in at], want, 1e-8)
                self.assertPlays(node, at, curve.at_each(at / rate), want, 1e-8)

    def test_a_tangent_is_the_one_maya_works_out(self):
        for values, rows in self.scenes:
            for name, (held, *gives) in rows.items():
                if gives:
                    continue
                curve = values.curve(values.scene.find(name)[0])
                for side, (dxs, dys) in zip(curve.tangents(), (held[:2], held[2:])):
                    for (dx, dy), x, y in zip(side, dxs, dys):
                        with self.subTest(name):
                            self.assertAlmostEqual(curve.slope_of((dx, dy)), y / x if x else 0.0, delta=1e-6 * max(1.0, abs(y / x) if x else 0.0))

    def test_the_curve_another_app_is_given_plays_it_too(self):
        """As the same keys in any app's terms (``KeyCurve``), but where a repeat jumps back: an app gives either end there."""
        for values, node, at, want in self.sampled():
            rate = values.fps if node.is_time_curve else 1.0
            told = values.key_curve(node, rate)
            apart = ~told._seams(at) if len(told.keys) > 1 else np.ones(len(at), bool)
            near = self.reach(told, at)
            with self.subTest(node.name, fps=values.fps):
                off = np.abs(np.asarray(told.values_at(at)) - want) - near
                self.assertLessEqual(off[apart].max(initial=0.0), 0.0, (node.name, node.type, at[apart][np.argmax(off[apart])] if apart.any() else None))

    def test_it_comes_home_as_it_was(self):
        """The keys an app was given, written as a Maya curve's again, play what the first did. Bug, fixed 2026-12-30:
        the key it needs beside a handle longer than its span came home as one of the person's, and those handles cut."""
        homes = {id(values): (scene, MaParts(scene)) for (values, _rows), scene in zip(self.scenes, self.blank)}
        made = []
        for values, node, at, want in self.sampled():
            rate, (scene, parts) = values.fps if node.is_time_curve else 1.0, homes[id(values)]
            told, held = self.single(values.key_curve(node, rate)), scene.find(node.name)[0]
            parts.key(held, told.with_values_mapped(1.0 / values.scales(node.units).get(values.GIVES.get(node.type[10], ""), 1.0)))
            apart = np.abs(np.asarray(told.values_at(at)) - want) * ~told._seams(at) if len(told.keys) > 1 else 0.0  # what single precision takes there, not the way home
            made.append((scene, held, rate, at, want, self.reach(told, at) + apart, values.curve(node)))
        back = {id(scene): ptk.MaEval(scene) for scene in self.blank}
        for scene, node, rate, at, want, near, was in made:
            with self.subTest(node.name):
                home = back[id(scene)].curve(node)
                self.assertEqual(len(home.xs), len(was.xs))
                got = np.array(home.at_each(at / rate))
                off = np.abs(got - want) - near
                self.assertLessEqual(off.max(), 0.0, (node.name, node.type, at[np.argmax(off)], got[np.argmax(off)], want[np.argmax(off)]))

    def test_a_key_added_that_was_moved_is_the_persons(self):
        """What a tool added is joined to the cubic it parts only while it lies on it."""
        for values, node, _at, _want in self.sampled():
            told = self.single(values.key_curve(node, values.fps if node.is_time_curve else 1.0))
            for i, key in enumerate(told.keys):
                if not (key.generated and key.interpolation == "bezier"):
                    continue
                for what in ("value", "time", "in_handle", "out_handle"):
                    moved = told.copy()
                    before, part, after = moved.keys[i - 1 : i + 2]
                    if what == "value":
                        part.value += 0.05 * max(abs(after.value - before.value), abs(before.out_handle[1]), abs(after.in_handle[1]), 1e-3 * abs(part.value))
                    elif what == "time":
                        part.time += 0.1 * min(part.time - before.time, after.time - part.time)
                    else:
                        x, y = getattr(part, what)
                        setattr(part, what, (0.5 * x, 0.5 * y + 0.05 * (abs(after.value - before.value) + abs(before.out_handle[1]) + 0.1 * abs(part.value))))
                    with self.subTest(node.name, key=i, what=what):
                        self.assertIn(part.time, [one.time for one in moved._without_reach().keys])

    @staticmethod
    def single(told):
        """*told* as an app of single precision holds it."""
        told = told.copy()
        for key in told.keys:
            ends = [[float(np.float32(at + by)) for at, by in zip((key.time, key.value), handle)] for handle in (key.in_handle, (0.0, 0.0), key.out_handle)]
            key.time, key.value = ends[1]
            key.in_handle, key.out_handle = ((end[0] - key.time, end[1] - key.value) for end in ends[::2])
        return told

    @staticmethod
    def reach(told, at):
        """How far a value may be off for a number of *told* that single precision holds."""
        rounding = 2.0**-23
        size = max([1.0, *(abs(key.value) for key in told.keys), *(abs(h[1]) for key in told.keys for h in (key.in_handle, key.out_handle) if h)])
        aside = [np.abs(np.asarray(told.values_at(at + s * np.maximum(1.0, np.abs(at)) * rounding)) - np.asarray(told.values_at(at))) for s in (-1.0, 1.0)]
        return 1e-6 * size + np.maximum(*aside)


class SizesOfNothing(unittest.TestCase):
    """Bug, fixed 2026-12-30: a size of 0 is a matrix of 1e-12 in Maya, so what hangs in it keeps a place, and what takes it
    off again (a joint's inverse scale, a target's) is whole; read as 0 it left a joint flat that Maya draws full size, and
    the frame with no inverse to count from."""

    @classmethod
    def setUpClass(cls):
        with gzip.open(os.path.join(FIXTURES, "ma_least_sizes_measured.json.gz"), "rt", encoding="utf-8") as held:
            cls.measured = json.load(held)

    def test_what_maya_makes_of_it(self):
        with tempfile.TemporaryDirectory() as home:
            path = os.path.join(home, "least.ma")
            with open(path, "w", encoding="utf-8") as file:
                file.write(self.measured["ma"])
            values = ptk.MaEval(ptk.MaText.load(path))
            for plug, want in self.measured["truth"].items():
                name, _dot, attr = plug.partition(".")
                node, want = values.scene.find(name)[0], np.array(want)
                got = np.array(values.matrix(node, attr) if len(want) == 16 else values.three(node, attr))
                with self.subTest(plug):
                    self.assertLessEqual((np.abs(got - want) / np.maximum(1.0, np.abs(want))).max(), 1e-6)

    def test_what_its_nodes_read_of_it(self):
        """A share of an axis under 1e-10 is none, and one left as short is no way: neither is divided by. Bug, fixed
        2026-12-30: an angle within 0.0006 degrees of a quarter turn is told as locked, not within a millionth of that."""
        for index, (matrix, *wants) in enumerate(self.measured["parts"]):
            size, shear, turn, _move = MaMatrix.upright(matrix)
            for got, want in zip((size, shear, np.degrees(MaMatrix.picked(turn))), wants):
                with self.subTest(index):
                    self.assertLessEqual((np.abs(np.subtract(got, want)) / np.maximum(1.0, np.abs(want))).max(), 1e-7, (matrix, list(got), want))

    def test_which_sizes_are_none(self):
        """Bug, fixed 2026-12-30: a real size of a millionth was told as one of 0. What stands for 0 where singles hold a frame is
        a number no one sets, told by what it is and not by how small."""
        self.assertEqual(MaMatrix.landed((0.0, 0.0, 1e-12)), [MaMatrix.LANDED] * 3)
        for sizes in ((1e-8, 1e-8, 1e-8), (0.0, 2.0, 1e-9)):
            self.assertEqual(MaMatrix.landed(sizes), [size or 1e-12 for size in sizes])
        for scale in (1.0, 0.01, 0.0254):  # as an object at the top holds one in another unit, and gives it back
            held = np.float32(np.array([0.0, 1e-12, MaMatrix.LANDED, 1e-8, 1e-9, 7e-9, 1e-6, -1.0]) * scale)
            self.assertEqual(MaMatrix.unsized(held.astype("f8") / scale).tolist(), [True] * 3 + [False] * 5)

    def test_the_scenes_of_it_frame_by_frame(self):
        for scene in ("ma_sized_to_nothing", "ma_held_by_nothing"):
            with tempfile.TemporaryDirectory() as home:
                path = os.path.join(home, f"{scene}.ma")
                with gzip.open(os.path.join(FIXTURES, f"{scene}.ma.gz"), "rb") as said, open(path, "wb") as plain:
                    shutil.copyfileobj(said, plain)
                values = ptk.MaEval(ptk.MaText.load(path))
            with gzip.open(os.path.join(FIXTURES, f"{scene}.json.gz"), "rt", encoding="utf-8") as said:
                truth = json.load(said)
            for frame in set(truth) - {"moved"}:
                values.go(float(frame))
                for name, want in truth[frame].items():
                    if "." not in name:
                        with self.subTest(scene, node=name, frame=frame):
                            off = np.abs(np.subtract(values.world(values.scene.find(name)[0]), want[:16]))
                            self.assertLessEqual(off.max(), 1e-6 * max(1.0, np.abs(want).max()))


if __name__ == "__main__":
    unittest.main()

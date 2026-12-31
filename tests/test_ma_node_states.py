# !/usr/bin/python
# coding=utf-8
"""A deformer that is switched off, by its node state as it stands or as it plays: held to points Maya 2025 moved, each
setup of ``ma_node_states_measured.json.gz`` a small file and where it has a shape's points in the world at each frame,
and to what another app is told of it.

Run: python -m pytest tests/test_ma_node_states.py
"""

import gzip
import json
import os
import tempfile
import unittest

import numpy as np

from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_math import MaCurve
from pythontk.file_utils.ma_file.ma_reading import MaReading
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape
from pythontk.file_utils.ma_file.ma_text import MaText
from pythontk.file_utils.ma_file.ma_unread import MaUnread

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class _Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(os.path.join(FIXTURES, "ma_node_states_measured.json.gz"), "rt", encoding="utf-8") as held:
            cls.scenes = json.load(held)

    def load(self, name):
        held = self.scenes[name]
        return MaEval(MaText.parse(held["ma"].encode("utf-8"))), held["truth"]


    def read(self, name):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, "scene.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(self.scenes[name]["ma"])
        return MaReading(path)


class TestMeasured(_Case):
    def test_each_plays_as_maya_does(self):
        for name in self.scenes:
            values, truth = self.load(name)
            for frame, rows in truth.items():
                values.go(float(frame))
                for shape, want in rows.items():
                    ((node, *_),), want = (values.scene.find(shape),), np.reshape(want, (-1, 3))
                    if node.type == "lattice":
                        continue
                    with self.subTest(name, frame=frame, shape=shape):
                        got = MaDeforms.points(values, node) if node.type == "mesh" else np.array(MaCurveShape.of(values, node).points, "f8")
                        world = np.reshape(values.world(node), (4, 4))
                        self.assertLess(np.abs(got[:, :3] @ world[:3, :3] + world[3, :3] - want).max(), 3e-6)


class TestHalves(unittest.TestCase):
    def test_a_curve_gives_the_bits_maya_does(self):
        """Bug, fixed 2026-12-29: a node state halfway from 0 to 1 is off or on in Maya by the last bit of what its curve
        gives there, which one worked out in another order lands on the other side of (each a frame halfway between
        two keys of one kind, a curve's only two, at 24 and 30 frames a second, by the kind of their tangents)."""
        with gzip.open(os.path.join(FIXTURES, "ma_curve_bits_measured.json.gz"), "rt", encoding="utf-8") as held:
            rows = json.load(held)
        for fps, kind, weighted, start, span, a, b, frame, value in rows:
            curve = MaCurve([start / fps, (start + span) / fps], [float(a), float(b)], [kind] * 2, [kind] * 2, [None] * 2, [None] * 2, weighted, (0, 0))
            for got in (curve.at(frame / fps), curve.at_each([frame / fps] * 3)[0]):
                self.assertEqual(got, value, (fps, kind, weighted, start, span, a, b))


class TestCarried(_Case):
    #: The one that arrives without: off for good, and such as no hook holds were it on.
    LEFT = {"curve_painted_one": "1 curve (m) arrives without a deformer that moves no point of a curve in Maya (cluster switched off)."}
    #: The keys of the state of those that have two deformers that play, the other's.
    OTHER = {"shape_front_keys": [(1.0, 0.0), (7.0, 1.0), (18.0, 0.0)], "shape_pair_both_keys": [(1.0, 0.0), (8.0, 1.0), (17.0, 0.0)]}

    def test_each_arrives_live(self):
        """Bug, fixed 2026-12-29: a deformer whose node state something plays, or only sets, was left out, and most were
        told to have their history deleted."""
        for name in self.scenes:
            with self.subTest(name):
                values, _truth = self.load(name)
                self.assertEqual(MaUnread(values.scene, values).sentences(), [self.LEFT[name]] if name in self.LEFT else [])

    def test_one_that_is_keyed_is_told_by_its_keys(self):
        """1 where it works, 0 where it does not, held from key to key."""
        for name in (name for name in self.scenes if name.endswith("_keys") and not name.startswith("curve_painted")):
            with self.subTest(name):
                nodes = self.read(name).nodes
                curves = nodes.curves()
                held = [moves["weight"][0].curve for uid, moves in curves.items() if uid in nodes.targets and "weight" in moves and nodes.targets[uid][1] == "nodeState"]
                told = sorted([(round(key.time, 6), round(key.value, 6)) for key in curve.keys] for curve in held)
                self.assertEqual(told, sorted([[(1.0, 1.0), (5.0, 0.0), (10.0, 1.0), (15.0, 0.0), (20.0, 1.0)], *filter(None, [self.OTHER.get(name)])]))
                self.assertEqual({key.interpolation for key in held[0].keys}, {"step"})

    def test_a_blend_shapes_weights_are_their_own(self):
        """Bug, fixed 2026-12-29: the node state of a blend shape was a factor of its weights, so a weight with keys of
        its own, and a control that switches it, were told by a key on each frame, and nothing said so."""
        for name in ("shape_driven", "shape_held_driven", "shape_held_keys", "shape_held_slid", "shape_keys", "shape_one", "shape_still"):
            with self.subTest(name):
                nodes = self.read(name).nodes
                curves, ((at, _name, weight, _steps),) = nodes.curves(), nodes.shapes(next(uid for uid in nodes.nodes if nodes.shapes(uid)))
                own = curves.get(at, {}).get("weight")
                self.assertEqual(nodes.targets[at][1], "weight[0]")
                self.assertEqual([(key.time, key.value) for key in own[0].curve.keys] if own else round(weight, 6), 0.8 if name.startswith("shape_held") else [(1.0, 0.0), (24.0, 1.0)])
                self.assertEqual((nodes.shape_muted(at), nodes.shape_hidden(at)), (name == "shape_one", False))

    def test_a_target_hidden_by_itself_is_hidden_whatever_its_blend_shape_does(self):
        for name, off, unseen in (("shape_more_keys", False, [False, False, True]), ("shape_more_one", True, [False] * 3), ("shape_unseen", False, [True] * 3)):
            with self.subTest(name):
                nodes = self.read(name).nodes
                rows = nodes.shapes(next(uid for uid in nodes.nodes if nodes.shapes(uid)))
                hidden = [nodes.shape_hidden(at) for at, *_row in rows]
                self.assertEqual(hidden, unseen)
                self.assertEqual([nodes.shape_muted(at) for at, *_row in rows], [off or held for held in hidden])

    def test_a_state_that_turns_between_two_keys_is_told_frame_by_frame(self):
        """Bug, fixed 2026-12-29: two keys alike were taken for a state that stands still, whatever way it goes between."""
        for name in ("cluster_bulge_a", "cluster_bulge_b", "shape_bulge", "cluster_half"):
            with self.subTest(name):
                nodes = self.read(name).nodes
                (curve,) = [moves["weight"][0].curve for uid, moves in nodes.curves().items() if uid in nodes.targets and nodes.targets[uid][1] == "nodeState"]
                lifted = [np.abs(rows["mShape"][1::3]).max() > 1e-4 for rows in self.scenes[name]["truth"].values()]  # a plane at rest lies flat
                self.assertEqual(curve.values_at(range(1, 25)).round(6).tolist(), [float(held) for held in lifted])

    def test_one_that_is_driven_has_a_record_of_what_drives_it(self):
        """The number itself, what it makes of a deformer being the law of that; a blend shape's by its weight."""
        for name in (name for name in self.scenes if name.endswith(("_driven", "_still", "_off", "_slid"))):
            with self.subTest(name):
                records = [record for record in self.read(name).graph()["records"] if str(record["target"]).endswith(":nodeState")]
                weights = ("t", "v", "z") if name.startswith(("shape_more", "shape_wired", "shape_behind")) else ("t",)
                wanted = {f"/m.stated.blendShapeWeights:{weight}:nodeState" for weight in weights} if "shape" in name else {str(record["target"]) for record in records[:1]}
                self.assertEqual({str(record["target"]) for record in records}, wanted)
                self.assertRegex(records[0]["target"], r"^/\w+\.stated\.%s:nodeState$" % ("blendShapeWeights:t" if "shape" in name else r"deformers:\w+"))
                for record in records:
                    self.assertEqual((record["op"], [source["plug"] for source in record["sources"]]), ("curve" if name.endswith("slid") else "linear", ["/ctl.translate.x" if name.endswith("slid") else "/ctl.mode"]))


if __name__ == "__main__":
    unittest.main()

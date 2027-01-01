#!/usr/bin/python
# coding=utf-8
"""An IK handle bends a chain of any length, limited or not, as Maya does: chains of two to
four joints, joints held within limits, a twist, a pole that moves, a solve taken in part. The
scene was written by Maya (``fixtures/ma_folds``), with where it stands each node."""

import gzip
import json
import os
import tempfile
import unittest

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_folds")


class TestFolds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "folds.ma")
            with gzip.open(FIXTURE + ".ma.gz", "rb") as packed, open(path, "wb") as plain:
                plain.write(packed.read())
            cls.scene = ptk.MaText.load(path)
        with gzip.open(FIXTURE + ".json.gz", "rt", encoding="utf-8") as handle:
            cls.truth = json.load(handle)

    def test_each_stands_where_maya_stands_it(self):
        values, off = ptk.MaEval(self.scene), {}
        for frame, nodes in self.truth.items():
            values.go(float(frame))
            for name, said in nodes.items():
                far = ptk.RigVerify.worst(abs(a - b) for a, b in zip(values.world(self.scene.find(name)[0]), said))
                if far > 5e-3:
                    off[name] = max(off.get(name, 0.0), round(far, 4))
        self.assertEqual(off, {})

    def test_a_joint_says_the_limits_its_solve_keeps_to(self):
        """``rest.limits`` of the graph: a reader that solves the chain itself needs them."""
        graph = MaRigReading(MaTextScene(self.scene)).graph()
        said = {node["path"].rsplit("|", 1)[-1]: node["rest"]["limits"] for node in graph["nodes"] if "limits" in node.get("rest", {})}
        self.assertEqual(sorted(said), ["first2_j0", "last3_j2", "mid3_j1", "one2_j1"])
        self.assertEqual(said["mid3_j1"], [None, None, [-20.0, 20.0]])
        self.assertEqual(said["one2_j1"], [None, None, [-25.0, None]])


if __name__ == "__main__":
    unittest.main()

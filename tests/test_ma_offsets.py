#!/usr/bin/python
# coding=utf-8
"""A constraint's offset (Maya's *maintain offset*) stands its node where Maya does: aims by
each way up, with axes that are none of the node's own, and what holds a node or turns it, in
every rotate order. The scene was written by Maya (``fixtures/ma_offsets``), with where it
stands each node."""

import gzip
import json
import os
import tempfile
import unittest

import pythontk as ptk

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_offsets")


class TestOffsets(unittest.TestCase):
    def test_each_stands_where_maya_stands_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "offsets.ma")
            with gzip.open(FIXTURE + ".ma.gz", "rb") as packed, open(path, "wb") as plain:
                plain.write(packed.read())
            scene = ptk.MaText.load(path)
        with gzip.open(FIXTURE + ".json.gz", "rt", encoding="utf-8") as handle:
            truth = json.load(handle)
        values, off = ptk.MaEval(scene), {}
        for frame, nodes in truth.items():
            values.go(float(frame))
            for name, said in nodes.items():
                far = ptk.RigVerify.worst(abs(a - b) for a, b in zip(values.world(scene.find(name)[0]), said))
                if far > 1e-3:
                    off[name] = max(off.get(name, 0.0), round(far, 4))
        self.assertEqual(off, {})


if __name__ == "__main__":
    unittest.main()

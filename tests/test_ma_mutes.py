# !/usr/bin/python
# coding=utf-8
"""The channels Maya mutes, read of a ``.ma`` and written into one.

``ma_mutes`` in ``fixtures`` was made with Maya's own *Mute Channel*, over keys at frames 1, 12
and 24: a rotate, a scale, a visibility, a number and an angle of the node's own and a joint's
rotate, each where it stood at frame 12; and a translate whose mute was switched off again.
"""

import gzip
import os
import shutil
import tempfile
import unittest

from pythontk import CurveKey, KeyCurve, MaEval, MaMutes, MaReading, MaText

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_mutes.ma.gz")
MUTED = {"still.rotateX", "still.scaleX", "still.visibility", "still.gain", "still.lean", "bone.rotateZ"}


class TestMaMutes(unittest.TestCase):
    def setUp(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, True)
        self.path = os.path.join(folder, "muted.ma")
        with gzip.open(FIXTURE, "rb") as said, open(self.path, "wb") as plain:
            plain.write(said.read())
        self.text = MaText.load(self.path)
        self.values = MaEval(self.text)

    def node(self, name, text=None):
        return next(node for node in (text or self.text).nodes.values() if node.name == name)

    def still(self):
        """What the muted channels stand at, as Maya holds a number."""
        return {name: round(self.values.number(self.node(name.split(".")[0]), name.split(".")[1]), 4) for name in MUTED}

    # ------------------------------------------------------------------ read
    def test_a_muted_channel_holds_and_one_whose_mute_is_off_plays(self):
        held, moved = [], []
        for frame in (1, 24):
            self.values.go(frame)
            held.append(self.still())
            moved.append(self.values.number(self.node("still"), "translateX"))
        self.assertEqual(held[0], held[1])
        self.assertEqual(held[0], {"still.rotateX": 0.6981, "still.scaleX": 40.0, "still.visibility": 0.0, "still.gain": 40.0, "still.lean": 0.6981, "bone.rotateZ": 0.6981})
        self.assertNotAlmostEqual(moved[0], moved[1])

    def test_lifted_the_channels_stand_there_and_their_keys_are_told(self):
        stood = self.still()
        rows = MaMutes.lift(self.text, self.values)
        self.assertEqual({f"{row['node'].name}.{row['plug']}" for row in rows}, MUTED)
        self.assertFalse([node for node in self.text.nodes.values() if node.type == MaMutes.NODE])
        self.assertEqual({len(self.values.curve(row["curve"]).xs) for row in rows}, {3})
        self.assertEqual(self.still(), stood)
        self.assertEqual(self.values.source(self.node("still"), "translateX")[0].type, "animCurveTL")

    def test_a_reading_gives_the_muted_keys_as_a_take_that_plays_nothing(self):
        nodes = MaReading(self.path).nodes
        self.assertIn(nodes.MUTED, nodes.takes())
        self.assertEqual(len(nodes.muted), len(MUTED))
        self.assertNotIn(nodes.MUTED, MaReading(self.path, animation=False).nodes.takes())

    # ------------------------------------------------------------------ write
    def test_what_is_written_reads_back(self):
        MaMutes.lift(self.text, self.values)
        stood, node = self.still(), self.node("still")
        curve = KeyCurve([CurveKey(1.0, 0.0), CurveKey(12.0, 1.0), CurveKey(24.0, 3.0)])
        for plug in ("rotateX", "visibility", "gain"):
            self.assertTrue(MaMutes.write(self.text, self.values, node, plug, curve), plug)
        self.values.forget(wires=True)
        self.values.go(24)
        self.assertEqual(self.still(), stood)
        rows = MaMutes.lift(self.text, self.values)
        self.assertEqual({row["plug"]: [round(x * 24.0, 6) for x in self.values.curve(row["curve"]).xs] for row in rows}, {plug: [1.0, 12.0, 24.0] for plug in ("rotateX", "visibility", "gain")})

    def test_a_channel_something_plays_is_not_muted(self):
        curve = KeyCurve([CurveKey(1.0, 0.0), CurveKey(12.0, 1.0)])
        MaMutes.lift(self.text, self.values)
        count = len(self.text.nodes)
        self.assertFalse(MaMutes.write(self.text, self.values, self.node("still"), "translateX", curve))
        self.assertEqual(len(self.text.nodes), count)


if __name__ == "__main__":
    unittest.main()

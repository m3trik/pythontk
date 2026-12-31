# !/usr/bin/python
# coding=utf-8
"""Which image of a numbered sequence a map shows, and how a scene file plays one."""

import unittest

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_expression import MaExpression
from pythontk.file_utils.ma_file.ma_sequences import MaSequences


class TestImageSequence(unittest.TestCase):
    """The numbers are the ones each app drew, its frames rendered.
    Added: 2026-12-23"""

    FRAMES = (-3, 0, 1, 2, 3, 5, 6, 9)

    def shown(self, *sequence):
        return [ptk.ImageSequence(*sequence).shown(frame) for frame in self.FRAMES]

    def test_what_each_shows(self):
        self.assertEqual(self.shown(3), [3] * 8)
        self.assertEqual(self.shown(1, 1, 4), [0, 0, 1, 2, 3, 4, 4, 4])
        self.assertEqual(self.shown(1, 3, 4), [0, 0, 0, 0, 1, 3, 4, 4])
        self.assertEqual(self.shown(2, 3, 4, True), [4, 3, 4, 5, 2, 4, 5, 4])
        self.assertEqual(self.shown(1, 1), list(self.FRAMES))

    def test_only_what_it_does_is_stated(self):
        for sequence, stated in (((7,), {"image": 7}), ((0, 1), {"image": 0, "start": 1}), ((1, 0, 4, True), {"image": 1, "start": 0, "count": 4, "cyclic": True})):
            sequence = ptk.ImageSequence(*sequence)
            self.assertEqual(sequence.stated(), stated)
            self.assertEqual(ptk.ImageSequence.of(stated), sequence)
            self.assertEqual(ptk.MaterialReading.check({"name": "a", "family": "pbr", "maps": [{"channel": "baseColor", "file": "a.1.png", "sequence": stated}]}), [])
        self.assertIsNone(ptk.ImageSequence.of(None))

    def test_the_file_plays_each_as_it_is_said(self):
        """Its expression gives, at every frame, what the rule says, and reads back as it."""
        for start in (-5, -1, 0, 1, 2, 5):
            for count, cyclic in ((None, False), (1, False), (4, False), (4, True)):
                sequence = ptk.ImageSequence(1, start, count, cyclic)
                text = MaSequences.said(sequence)
                with self.subTest(text=text):
                    self.assertEqual(MaSequences.read(text), sequence)
                    made = MaExpression.read(text)
                    self.assertEqual([made.run({}, frame, 0.0)[0] for frame in range(-9, 20)], [sequence.shown(frame) for frame in range(-9, 20)])

    def test_any_other_expression_is_a_number_of_the_scenes(self):
        self.assertEqual(MaSequences.read(".O[0]=frame"), ptk.ImageSequence(1, 1))
        for text in (".O[0] = frame * 2;", ".O[0] = frame % 5;", ".O[0] = .I[0] + 1;", ".O[0] = frame + 0.5;", ".O[0] = 3;", "not one"):
            self.assertIsNone(MaSequences.read(text), text)


if __name__ == "__main__":
    unittest.main()

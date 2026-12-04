# !/usr/bin/python
# coding=utf-8
"""Tests for ``LodsRecord``: the ``lods`` record's payload, declared once."""

import unittest

from pythontk.file_utils.lod_record import LodsRecord


def _payload(levels, heights):
    return {"version": 1, "groups": [{"name": "chair", "levels": levels, "heights": heights}]}


class LodsRecordTest(unittest.TestCase):
    LEVELS = ["chair_LOD0", "chair_LOD1", "chair_LOD2"]

    def test_one_falling_height_per_level_is_valid(self):
        self.assertEqual(LodsRecord.validate(_payload(self.LEVELS, [0.5, 0.25, 0.0])).errors, [])

    def test_heights_that_miss_a_level_or_do_not_fall_within_the_screen_are_errors(self):
        """What the record states of its heights, held: one per level, each a
        fraction of the screen, falling level by level (2026-12-04 review:
        [0.1, 0.5, 2.0] on two levels validated clean)."""
        for levels, heights in (
            (self.LEVELS[:2], [0.1, 0.5, 2.0]),
            (self.LEVELS, [0.5, 0.0]),
            (self.LEVELS, [0.5, 0.25, 0.25]),
            (self.LEVELS, [1.5, 0.5, 0.0]),
        ):
            errors = LodsRecord.validate(_payload(levels, heights)).errors
            self.assertTrue(errors, heights)
            self.assertTrue(all(e.startswith("groups[0].") for e in errors), errors)


if __name__ == "__main__":
    unittest.main()

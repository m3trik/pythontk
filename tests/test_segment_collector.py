# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.core_utils.engines.shots.segment_collector``: what the
shot sequencer's panel draws, gathered from its shots' segments."""

import logging
import os
import sys
import unittest
from types import SimpleNamespace

_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from pythontk.core_utils.engines.shots.segment_collector import (  # noqa: E402
    SegmentCollector,
)

_LOG = logging.getLogger(__name__)


class TestCollectSegments(unittest.TestCase):
    def setUp(self):
        self.shots = [
            SimpleNamespace(
                shot_id=i, start=i * 50, end=i * 50 + 40, objects=["rig", "cam"]
            )
            for i in range(2)
        ]
        self.segments = {
            0: [{"obj": "rig", "start": 5.0, "end": 9.0}],
            1: [
                {"obj": "rig", "start": 60.0, "end": 70.0},
                {"obj": "hat", "start": 80.0},
            ],
        }
        self.asked = []
        self.sequencer = SimpleNamespace(
            store=SimpleNamespace(pinned_objects=set()),
            collect_object_segments=self.read,
        )

    def read(self, shot_id, ignore_holds):
        self.asked.append((shot_id, ignore_holds))
        return self.segments[shot_id]

    def collect(self, cache, moved_out=None):
        return SegmentCollector.collect_segments(
            self.sequencer, self.shots[1], self.shots, cache, moved_out or {}, _LOG
        )

    def test_only_the_active_shot_is_read_again(self):
        cache = {}
        by_shot, objects = self.collect(cache)
        self.assertEqual(by_shot, self.segments)
        self.assertEqual(objects, {"rig", "hat"})
        self.assertEqual(self.asked, [(0, True), (1, True)])
        self.collect(cache)
        self.assertEqual(self.asked[2:], [(1, True)])

    def test_a_pinned_member_has_a_row_with_no_segment(self):
        self.sequencer.store.pinned_objects = {"cam", "elsewhere"}
        self.assertEqual(self.collect({})[1], {"rig", "hat", "cam"})

    def test_a_key_moved_out_of_the_active_shot_is_not_drawn_in_it(self):
        moved_out = {"rig": {60.2, 5.0}}
        by_shot, _objects = self.collect({}, moved_out)
        self.assertEqual(by_shot[0], self.segments[0], "the other shot's stays")
        self.assertEqual([s["obj"] for s in by_shot[1]], ["hat"])
        self.assertEqual(
            SegmentCollector.active_object_set(self.shots[1], by_shot), {"hat"}
        )


class TestSummaryTimes(unittest.TestCase):
    def test_a_time_goes_only_when_every_curve_keyed_there_is_claimed(self):
        tx, ty = (0.0, 10.0, 20.0), (10.0,)
        segments = [{"curves": [tx, ty], "keyframes": [0.0, 10.0, 20.0]}]
        claims = {tx: [0.0, 10.0], ty: []}

        def summary():
            """A curve is the tuple of its key times."""
            return SegmentCollector.summary_times(
                segments, claims.get, lambda curve, t: t in curve
            )

        self.assertEqual(summary(), [10.0, 20.0])
        claims[ty] = [10.0]
        self.assertEqual(summary(), [20.0])


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""Tests for ``IssueRecord``: how often what a finder suggests was right, and what follows from it."""

import unittest

from pythontk import IssueMark
from pythontk.core_utils.review.issue_record import IssueRecord
from pythontk.core_utils.review.issue_review import IssueReview


def spot(number, row=0, kind="facing"):
    return IssueMark(kind=kind, box=[20 * number, row, 20 * number + 10, row + 10])


def judged(right=0, wrong=0, missed=0, finder="form", name="part"):
    review = IssueReview(name)
    for number, mark in enumerate(review.suggest([spot(i) for i in range(right + wrong)], finder, version="v1")):
        review.confirm(mark.id) if number < right else review.reject(mark.id, "right as it is")
    for number in range(missed):
        review.mark("facing", box=spot(number, 50).box, version="v1")
    return review


class TrustTest(unittest.TestCase):
    def test_it_counts_right_wrong_and_missed(self):
        trust = IssueRecord([judged(3, 1, missed=2)]).trust("form", "facing")
        self.assertEqual((trust.right, trust.renamed, trust.wrong, trust.missed), (3, 0, 1, 2))
        self.assertEqual((trust.judged, trust.share), (4, 0.75))

    def test_what_nobody_judged_counts_for_nothing(self):
        review = IssueReview("part")
        review.suggest([spot(0)], "form")
        trust = IssueRecord([review]).trust("form", "facing")
        self.assertEqual((trust.judged, trust.share), (0, None))

    def test_the_right_place_by_the_wrong_name_was_worth_the_look(self):
        review = IssueReview("part")
        (mark,) = review.suggest([spot(0)], "form")
        review.confirm(mark.id, kind="shape")
        record = IssueRecord([review])
        trust = record.trust("form", "facing")
        self.assertEqual((trust.right, trust.renamed, trust.wrong, trust.share), (0, 1, 0, 1.0))
        self.assertEqual(record.trust("form", "shape").missed, 0)

    def test_a_fault_is_missed_only_by_a_finder_that_looked_there(self):
        review = judged(1, 0, missed=1)
        review.mark("facing", box=spot(3, 50).box, version="v2")  # no finder ran on v2
        record = IssueRecord([review])
        self.assertEqual(record.trust("form", "facing").missed, 1)
        self.assertEqual(record.trust("other", "facing").missed, 0)

    def test_a_false_alarm_where_all_is_right_counts(self):
        review = IssueReview("part")
        review.right(box=(0, 0, 40, 40))
        review.suggest([spot(0)], "form")
        self.assertEqual(IssueRecord([review]).trust("form", "facing").wrong, 1)


    def test_the_order_of_judging_changes_no_count(self):
        counts = []
        for judged_first in (True, False):
            review = IssueReview("part")
            steps = [lambda: review.right(box=(0, 0, 400, 60)), lambda: review.suggest([spot(i) for i in range(8)], "form")]
            for step in steps if judged_first else reversed(steps):
                step()
            review.suggest([spot(i) for i in range(8)], "form", version="v2")  # the same again is no new case
            counts.append(IssueRecord([review]).trust("form", "facing").wrong)
        self.assertEqual(counts, [8, 8])

    def test_every_kind_said_of_one_place_counts(self):
        review = IssueReview("part")
        review.suggest([spot(0), spot(0, kind="moved")], "form")
        review.mark("shape", box=spot(0).box)
        record = IssueRecord([review])
        self.assertEqual([record.trust("form", kind).renamed for kind in ("facing", "moved")], [1, 1])


class HoldingTest(unittest.TestCase):
    def test_a_kind_that_proved_wrong_is_held(self):
        record = IssueRecord([judged(2, 5), judged(1, 5)])
        self.assertTrue(record.holds("form", "facing"))
        self.assertFalse(record.holds("form", "missing"))
        self.assertFalse(record.holds("other", "facing"))

    def test_too_few_cases_hold_nothing(self):
        self.assertFalse(IssueRecord([judged(0, 5)]).holds("form", "facing"))
        self.assertTrue(IssueRecord([judged(0, 5)], enough=5).holds("form", "facing"))

    def test_one_that_is_right_often_enough_is_not_held(self):
        self.assertFalse(IssueRecord([judged(6, 6)]).holds("form", "facing"))
        self.assertTrue(IssueRecord([judged(6, 6)], floor=0.6).holds("form", "facing"))


class ScoreTest(unittest.TestCase):
    """A finder that was changed is tried on everything that was judged before."""

    def setUp(self):
        self.record = IssueRecord([judged(2, 2, missed=1)])

    def test_a_better_one_and_a_worse_one(self):
        old = self.record.score(lambda subject, version: [spot(i) for i in range(4)])
        new = self.record.score(lambda subject, version: [spot(0), spot(0, 50, "shape")])
        self.assertEqual((old.faults, old.met, old.named, old.sound, old.alarms), (3, 2, 2, 2, 2))
        self.assertEqual((new.faults, new.met, new.named, new.sound, new.alarms), (3, 2, 1, 2, 0))
        self.assertTrue(new.better_than(old))
        self.assertFalse(old.better_than(new))
        self.assertFalse(new.better_than(new))

    def test_calling_everything_wrong_is_no_way_to_win(self):
        old = self.record.score(lambda subject, version: [spot(0)])
        everything = self.record.score(lambda subject, version: [IssueMark(kind="facing", box=[0, 0, 200, 200])])
        self.assertEqual((everything.met, everything.alarms), (3, 2))
        self.assertFalse(everything.better_than(old))

    def test_a_false_alarm_is_one_whatever_kind_it_is_told_as(self):
        old = self.record.score(lambda subject, version: [spot(0)])
        other = self.record.score(lambda subject, version: [IssueMark(kind="extra", box=[0, 0, 200, 200])])
        self.assertEqual((other.met, other.alarms), (3, 2))
        self.assertFalse(other.better_than(old))

    def test_a_place_with_a_fault_is_not_also_right(self):
        review = IssueReview("part")
        (mark,) = review.suggest([spot(0, kind="moved")], "form", version="v1")
        review.reject(mark.id, "it is not moved")
        review.mark("facing", box=spot(0).box, version="v1")
        score = IssueRecord([review]).score(lambda subject, version: [spot(0)])
        self.assertEqual((score.faults, score.met, score.sound, score.alarms), (1, 1, 0, 0))

    def test_it_is_asked_once_for_each_version(self):
        asked = []
        self.record.score(lambda subject, version: asked.append((subject, version)) or [])
        self.assertEqual(asked, [("part", "v1")])

    def test_what_it_cannot_read_is_told_and_two_such_are_not_compared(self):
        some = self.record.score(lambda subject, version: None)
        self.assertEqual((some.faults, some.unread), (0, ["part v1"]))
        with self.assertRaisesRegex(ValueError, "same cases"):
            some.better_than(self.record.score(lambda subject, version: []))


if __name__ == "__main__":
    unittest.main()

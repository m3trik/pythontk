# !/usr/bin/python
# coding=utf-8
"""Tests for ``IssueReview``: what an agent marks, what a check suggests, and what becomes of both."""

import os
import tempfile
import unittest

import numpy as np

import pythontk as ptk
from pythontk.core_utils.review.issue_review import IssueReview


def box(left, top=0, size=10):
    return (left, top, left + size, top + size)


class MarkingTest(unittest.TestCase):
    def setUp(self):
        self.review = IssueReview("alternator")

    def test_a_mark_is_open_and_says_what_and_where(self):
        mark = self.review.mark("swapped", "fins stand out", box=(326, 1002, 384, 1062), version="v3")
        self.assertEqual((mark.id, mark.state, mark.version), (1, "open", "v3"))
        (issue,) = self.review.issues
        self.assertIsInstance(issue, ptk.Issue)
        self.assertEqual((issue.code, issue.message), ("review.swapped", "fins stand out"))
        self.assertEqual(issue.location, "alternator (326, 1002, 384, 1062)")

    def test_a_typo_is_refused_with_the_nearest_kind(self):
        with self.assertRaisesRegex(ValueError, "did you mean 'missing'"):
            self.review.mark("mising")
        self.assertEqual(self.review.marks, [])

    def test_a_kind_of_ones_own(self):
        with self.assertRaisesRegex(ValueError, "add_kind"):
            self.review.mark("clipped")
        self.review.add_kind("clipped", "cut off by a part in front of it")
        self.review.mark("clipped", on="end cap")
        (issue,) = self.review.issues
        self.assertEqual((issue.message, issue.location), ("cut off by a part in front of it", "alternator end cap"))

    def test_a_common_kind_is_given_no_other_meaning(self):
        with self.assertRaisesRegex(ValueError, "common"):
            self.review.add_kind("missing", "something else")

    def test_a_box_of_numpy_numbers_is_a_box(self):
        for kind in (np.int64, np.float32):
            mark = self.review.mark("missing", box=np.array([0, 0, 10, 10], dtype=kind))
            self.assertEqual(mark.box, [0, 0, 10, 10])
        self.review.suggest([ptk.IssueMark(kind="missing", box=list(np.array([90, 90, 99, 99])))], "form")

    def test_a_version_is_a_name(self):
        for call in (lambda: self.review.suggest([], "form", version=3), lambda: self.review.mark("missing", version=3)):
            with self.assertRaisesRegex(ValueError, "version"):
                call()
        self.assertEqual((self.review.runs, self.review.marks), ([], []))
        self.review.mark("missing")
        with self.assertRaisesRegex(ValueError, "version"):
            self.review.close(1, 2)
        self.assertEqual(self.review.get(1).state, "open")

    def test_a_mark_made_by_mistake_is_taken_out(self):
        mark = self.review.right(box=box(0))
        self.review.remove(mark.id)
        self.assertEqual(self.review.marks, [])
        (mark,) = self.review.suggest([ptk.IssueMark(kind="shape", box=list(box(0)))], "form")
        with self.assertRaisesRegex(ValueError, "reject"):
            self.review.remove(mark.id)

    def test_what_each_version_took_is_kept(self):
        self.review.log_work("v1", minutes=12.54, tokens=48_000, note="first draft")
        self.review.log_work("v2", minutes=6, tokens=20_000)
        self.review.log_work("v2", minutes=1, tokens=500)
        self.assertEqual(self.review.took(), (19.5, 68_500))
        self.assertEqual(self.review.took("v2"), (7.0, 20_500))
        self.assertEqual(self.review.work[0], {"version": "v1", "minutes": 12.5, "tokens": 48_000, "note": "first draft"})
        for wrong in (dict(minutes=-1), dict(minutes=1, tokens=-5), dict(minutes=float("nan"))):
            with self.assertRaises(ValueError):
                self.review.log_work("v3", **wrong)
        self.assertTrue(IssueReview.validate(self.review.to_dict()).ok)

    def test_a_part_to_build_again_comes_before_a_size_to_change(self):
        self.review.mark("moved", box=box(0))
        self.review.mark("form", "two pads where one bar runs along the case", box=box(40))
        self.assertEqual([issue.code for issue in self.review.issues], ["review.form", "review.moved"])
        self.assertEqual([mark.id for mark in self.review.rebuild], [2])
        self.review.close(2, "v4")
        self.assertEqual(self.review.rebuild, [])

    def test_a_number_no_mark_has_is_refused(self):
        with self.assertRaisesRegex(KeyError, "No mark 7"):
            self.review.confirm(7)

    def test_a_box_that_is_none_is_refused(self):
        for wrong in ((1, 2, 3), (5, 5, 5, 9), (9, 0, 1, 4), (0, 0, float("nan"), 4)):
            with self.subTest(box=wrong), self.assertRaisesRegex(ValueError, "box"):
                self.review.mark("missing", box=wrong)
        self.assertEqual(self.review.marks, [])

    def test_a_box_in_space_is_a_place_too(self):
        self.review.mark("shape", box=(0, 0, 0, 1, 1, 1))
        found = [ptk.IssueMark(kind="facing", box=[0.5, 0, 0, 1, 1, 1]), ptk.IssueMark(kind="facing", box=[0, 0, 1, 1])]
        self.assertEqual([len(m.box) for m in self.review.suggest(found, "form")], [4])


class SuggestingTest(unittest.TestCase):
    def setUp(self):
        self.review = IssueReview("alternator")
        self.found = [ptk.IssueMark(kind="facing", box=list(box(0)), note="by 38 degrees")]

    def test_a_suggestion_is_no_issue_until_it_is_confirmed(self):
        (mark,) = self.review.suggest(self.found, "form", version="v1")
        self.assertEqual((mark.state, mark.found, mark.version), ("suggested", {"form": ["facing"]}, "v1"))
        self.assertEqual(self.review.issues, [])
        self.review.confirm(mark.id, kind="shape", note="a melted dome")
        self.assertEqual([(i.code, i.message) for i in self.review.issues], [("review.shape", "a melted dome")])
        self.assertEqual(mark.found, {"form": ["facing"]})

    def test_a_rejected_place_is_not_suggested_again(self):
        (mark,) = self.review.suggest(self.found, "form")
        self.review.reject(mark.id, "only a shadow")
        self.assertEqual(self.review.suggest([ptk.IssueMark(kind="facing", box=list(box(1)))], "form"), [])
        self.assertEqual((mark.state, mark.why, self.review.issues), ("rejected", "only a shadow", []))
        news = [ptk.IssueMark(kind="missing", box=list(box(1))), ptk.IssueMark(kind="facing", box=list(box(50)))]
        self.assertEqual(len(self.review.suggest(news, "form")), 2)

    def test_a_place_already_marked_is_not_suggested_and_counts_as_found(self):
        mark = self.review.mark("shape", box=box(0, size=12))
        self.assertEqual(self.review.suggest(self.found, "form"), [])
        self.assertEqual(mark.found, {"form": ["facing"]})

    def test_marking_a_place_answers_what_was_suggested_there(self):
        self.review.suggest(self.found, "form")
        mark = self.review.mark("shape", box=box(0, size=12))
        self.assertEqual((self.review.marks, mark.id, mark.found), ([mark], 2, {"form": ["facing"]}))

    def test_a_place_that_is_right_answers_every_suggestion_in_it(self):
        found = self.found + [ptk.IssueMark(kind="shape", box=list(box(20)))]
        first, second = self.review.suggest(found, "form")
        self.review.right("the guard's face", box=(0, 0, 40, 40))
        self.assertEqual((first.state, second.state), ("rejected", "rejected"))
        self.assertEqual(self.review.suggest([ptk.IssueMark(kind="missing", box=list(box(8)))], "form"), [])
        self.assertEqual(self.review.issues, [])

    def test_a_fixed_place_that_is_suggested_again_is_news(self):
        mark = self.review.mark("facing", box=box(0))
        self.review.close(mark.id, "v2")
        self.assertEqual(len(self.review.suggest(self.found, "form", version="v3")), 1)

    def test_what_our_checks_report_is_taken_as_it_is(self):
        issue = ptk.Issue(code="shape.turned", message="3 faces are turned over.", location="pCube1")
        (mark,) = self.review.suggest([issue], "ShapeCheck")
        self.assertEqual((mark.kind, mark.on, mark.note), ("shape.turned", "pCube1", "3 faces are turned over."))
        self.assertEqual(self.review.suggest([issue], "ShapeCheck"), [])
        self.review.confirm(mark.id)
        self.assertEqual(self.review.issues[0].code, "shape.turned")

    def test_what_is_said_of_the_whole_holds_for_that_version_alone(self):
        few, many = (ptk.Issue(code="mesh.open", message=f"{count} edges are open.") for count in (4, 4000))
        (mark,) = self.review.suggest([few], "MeshCheck", version="v1")
        self.review.reject(mark.id, "the bottom is left off on purpose")
        self.assertEqual(self.review.suggest([few], "MeshCheck", version="v1"), [])
        self.assertEqual([m.note for m in self.review.suggest([many], "MeshCheck", version="v2")], ["4000 edges are open."])

    def test_a_check_says_how_bad_it_is(self):
        (mark,) = self.review.suggest([ptk.Issue(code="mesh.dense", message="many", severity="info")], "MeshCheck")
        self.review.confirm(mark.id)
        self.assertEqual([issue.severity for issue in self.review.issues], ["info"])

    def test_a_mark_on_a_whole_object_hides_no_other_kind_there(self):
        self.review.mark("proportion", on="pCube1")
        issue = ptk.Issue(code="shape.turned", message="3 faces are turned over.", location="pCube1")
        self.assertEqual(len(self.review.suggest([issue], "ShapeCheck")), 1)

    def test_the_same_box_in_another_picture_is_another_place(self):
        self.review.mark("shape", box=box(0), on="front")
        found = [ptk.IssueMark(kind="shape", box=list(box(0)), on=view) for view in ("front", "left")]
        self.assertEqual([m.on for m in self.review.suggest(found, "form")], ["left"])

    def test_a_kind_nobody_declared_is_refused_whole(self):
        with self.assertRaisesRegex(ValueError, "mising"):
            self.review.suggest(self.found + [ptk.IssueMark(kind="mising")], "form")
        self.assertEqual(self.review.marks, [])

    def test_what_is_judged_is_not_confirmed_twice(self):
        mark = self.review.mark("missing")
        with self.assertRaisesRegex(ValueError, "is open"):
            self.review.confirm(mark.id)
        self.review.reject(mark.id, "I misread the photo")  # an agent takes its own mark back
        self.assertEqual(self.review.issues, [])
        self.review.confirm(mark.id)
        self.assertEqual((mark.state, mark.why), ("open", ""))


class NewVersionTest(unittest.TestCase):
    def setUp(self):
        self.review = IssueReview("alternator")
        self.a = self.review.mark("missing", box=box(0))
        self.b = self.review.mark("shape", box=box(20))

    def test_looking_again_closes_nothing(self):
        looked = self.review.recheck("v2", lambda mark: mark.kind == "shape")
        self.assertEqual([(m.id, there) for m, there in looked], [(1, False), (2, True)])
        self.assertEqual([m.state for m in self.review.marks], ["open", "open"])
        self.assertEqual(self.a.seen, [{"version": "v2", "there": False}])

    def test_a_fixed_mark_that_is_there_again_comes_back(self):
        self.review.close(self.a.id, "v2")
        self.assertEqual([i.location for i in self.review.issues], ["alternator (20, 0, 30, 10)"])
        self.review.recheck("v3", lambda mark: True)
        self.assertEqual((self.a.state, len(self.review.issues)), ("back", 2))

    def test_a_place_that_cannot_be_judged_is_left_alone(self):
        self.review.close(self.a.id, "v2")
        looked = self.review.recheck("v3", lambda mark: None)
        self.assertEqual((self.a.state, len(self.a.seen), looked[0][1]), ("fixed", 1, None))

    def test_a_mark_closed_too_soon_is_opened_again(self):
        self.review.close(self.a.id, "v2")
        self.review.reopen(self.a.id, "v2")
        self.assertEqual(self.a.state, "back")


class KeepingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.path = os.path.join(self.folder, "alternator.review.json")

    def test_a_review_is_kept_whole(self):
        review = IssueReview.open(self.path)
        self.assertEqual((review.subject, os.path.exists(self.path)), ("alternator", False))
        review.add_kind("clipped", "cut off by a part in front of it")
        review.mark("clipped", box=box(0))
        review.suggest([ptk.IssueMark(kind="facing", box=list(box(30)))], "form", version="v1")
        review.save()
        again = IssueReview.open(self.path)
        self.assertEqual(again.to_dict(), review.to_dict())
        self.assertEqual(again.mark("clipped").id, 3)

    def test_a_file_that_is_no_review_is_refused_by_name(self):
        cases = {
            "not json": "{",
            "a state there is none of": '{"format": 1, "subject": "a", "marks": [{"id": 1, "kind": "missing", "state": "gone"}]}',
            "a kind nobody declared": '{"format": 1, "subject": "a", "marks": [{"id": 1, "kind": "mising", "state": "open"}]}',
            "a newer format": '{"format": 99, "subject": "a"}',
        }
        for name, text in cases.items():
            with open(self.path, "w", encoding="utf-8") as out:
                out.write(text)
            with self.subTest(name), self.assertRaisesRegex(ValueError, "alternator.review.json"):
                IssueReview.open(self.path)

    def test_it_is_saved_only_where_it_is_found_again(self):
        with self.assertRaisesRegex(ValueError, "review.json"):
            IssueReview("part").save(os.path.join(self.folder, "part.json"))
        self.assertEqual(os.listdir(self.folder), [])

    @unittest.skipUnless(os.path.normcase("A") == "a", "file names tell capitals apart here")
    def test_its_own_file_is_no_other_review(self):
        IssueReview("part").save(os.path.join(self.folder, "part.review.json"))
        self.assertEqual(IssueReview.open(os.path.join(self.folder, "Part.review.json")).others, [])

    def test_one_that_was_never_given_a_file_asks_for_it(self):
        with self.assertRaisesRegex(ValueError, "path"):
            IssueReview("alternator").save()

    def test_every_review_in_the_folder_teaches_the_next(self):
        """Judged in one review, held back in the next: nobody has to carry the results over."""
        first = IssueReview.open(self.path)
        found = [ptk.IssueMark(kind="facing", box=list(box(20 * i))) for i in range(12)]
        for mark in first.suggest(found, "form"):
            first.reject(mark.id, "right as it is")
        first.save()
        second = IssueReview.open(os.path.join(self.folder, "cooler.review.json"))
        told = second.suggest([found[0], ptk.IssueMark(kind="missing", box=list(box(40)))], "form")
        self.assertEqual([m.kind for m in told], ["missing"])
        (held,) = [m for m in second.marks if m.state == "held"]
        second.confirm(held.id)  # it was right this time, and that counts too
        self.assertEqual((second.record.trust("form", "facing").right, second.record.trust("form", "facing").wrong), (1, 12))


class PictureTest(unittest.TestCase):
    def test_the_same_number_stands_at_the_same_place_in_both(self):
        review = IssueReview("part")
        review.mark("missing", "a tab", box=(10, 10, 40, 40), on="front")
        review.mark("shape", "elsewhere", box=(50, 10, 70, 40), on="left")
        gray = np.full((60, 80, 3), 90, np.uint8)
        drawn = np.asarray(review.picture(gray, gray, on="front"))
        left, right = drawn[:60, :80], drawn[:60, -80:]
        self.assertTrue((left[10:40, 10:40] != 90).any())
        self.assertTrue((left[:, 48:] == 90).all())
        np.testing.assert_array_equal(left, right)
        self.assertGreater(drawn.shape[0], 60)  # what each number says, under them

    def test_a_part_of_it_larger(self):
        review = IssueReview("part")
        review.mark("missing", box=(30, 30, 50, 50))
        gray = np.full((60, 80, 3), 90, np.uint8)
        drawn = np.asarray(review.picture(gray, gray, crop=(20, 20, 60, 60), scale=3))
        self.assertTrue((drawn[30:90, 30:90] != 90).any())
        self.assertTrue((drawn[:25, :25] == 90).all())

    def test_a_mark_that_begins_outside_the_part_shown_keeps_its_number(self):
        gray = np.full((200, 200, 3), 90, dtype=np.uint8)
        review = IssueReview("part")
        review.mark("missing", box=(60, 90, 120, 120))
        shown = np.asarray(review.picture(gray, gray, crop=(80, 80, 180, 180)))
        self.assertTrue((shown[10:26, 0:14] == 0).all(axis=2).any())

    def test_a_long_note_is_shown_whole(self):
        gray = np.full((60, 60, 3), 0.4)  # floats from 0 to 1 are a picture too
        review = IssueReview("part")
        review.mark("missing", "a note\nof several lines, " + "and long " * 30, box=(5, 5, 20, 20))
        short = IssueReview("part")
        short.mark("missing", "a note", box=(5, 5, 20, 20))
        whole, one = review.picture(gray, gray), short.picture(gray, gray)
        self.assertGreater(whole.height, one.height + 60)
        self.assertEqual(whole.width, one.width)

    def test_two_sizes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "size"):
            IssueReview("part").picture(np.zeros((9, 9, 3), np.uint8), np.zeros((9, 8, 3), np.uint8))


if __name__ == "__main__":
    unittest.main()

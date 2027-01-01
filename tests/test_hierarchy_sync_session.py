#!/usr/bin/python
# coding=utf-8
"""The Hierarchy Sync session, over a host of plain paths.

A host library's session is this class bound to its scene; what that host brings
in, compares and edits is its own suite's. Added: 2026-12-23
"""

import os
import tempfile
import unittest
from unittest import mock

from pythontk import OperationCancelled
from pythontk.core_utils.hierarchy_utils.hierarchy_analyzer import HierarchyAnalyzer
from pythontk.core_utils.hierarchy_utils.hierarchy_sync_session import (
    HierarchySyncHost,
    HierarchySyncSessionBase,
    PureHierarchySyncHost,
)

from conftest import BaseTestCase


class _Engine:
    """An engine that notes each repair it is asked for, in order."""

    def __init__(self, fuzzy_matching, dry_run, stubs=True):
        self.fuzzy_matching = fuzzy_matching
        self.dry_run = dry_run
        self.asked = []
        self.stubs = stubs

    def _did(self, repair, items, **options):
        self.asked.append((repair, list(items), self.dry_run, options))
        return list(items)

    def fix_fuzzy_renames(self, items, skip_animated=True):
        return self._did("rename", items, skip_animated=skip_animated)

    def create_stubs(self, paths):
        self._did("stub", paths)
        return list(paths) if self.stubs else []

    def fix_reparented(self, items, skip_animated=True):
        return self._did("reparent", items, skip_animated=skip_animated)

    def quarantine_extras(self, group, paths, skip_animated=True):
        return self._did("quarantine", paths, group=group, skip_animated=skip_animated)


class _PathHost(PureHierarchySyncHost):
    """A scene of plain paths; a reference file lists its own, one a line."""

    def __init__(self, scene=()):
        self.scene = list(scene)
        self.loads = 0
        self.released = []
        self.undone = []
        self.pulls = []

    def load_reference(self, path, progress=None):
        self.loads += 1
        if progress and progress(self.loads, 9, "reading") is False:
            raise OperationCancelled("canceled")
        with open(path, encoding="utf-8") as fh:
            paths = fh.read().split()
        return {"paths": paths} if paths else None

    def reference_nodes(self, reference):
        return reference["paths"]

    def release_reference(self, reference):
        self.released.append(reference)

    def scene_nodes(self, reference):
        return self.scene

    def compare(self, reference, fuzzy_matching, dry_run, **filters):
        self.filters = filters
        ours, theirs = set(self.scene), set(reference["paths"])
        return _Engine(fuzzy_matching, dry_run), HierarchyAnalyzer.pair_differences(
            sorted(theirs - ours), sorted(ours - theirs), fuzzy=fuzzy_matching
        )

    def one_undo(self, name, edit):
        answer = edit()
        self.undone.append((name, bool(answer)))
        return answer

    def pull(self, reference, targets, path, **options):
        self.pulls.append((reference, targets, path, options))
        there = reference["paths"]
        return (
            [target for target in targets if target in there],
            {target: "not in the reference" for target in targets if target not in there},
        )


class _SessionCase(BaseTestCase):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.file = self.reference("master.txt", "A", "A|B", "A|C")
        self.host = _PathHost(["A", "A|B", "X"])

        class Session(HierarchySyncSessionBase):
            HOST = self.host

        self.session = Session()
        self.session.logger.setLevel("CRITICAL")

    def reference(self, name, *paths):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(paths))
        return path


class TestTheHeldReference(_SessionCase):
    def test_nothing_is_held_at_first(self):
        self.assertFalse(self.session.is_loaded(self.file))
        self.assertFalse(self.session.is_loaded(""))
        self.assertIsNone(self.session.diff_result)
        self.assertFalse(self.session.fuzzy_matching)

    def test_one_load_serves_every_ask_of_an_unchanged_file(self):
        first = self.session.load_reference(self.file)
        self.assertEqual(first, ["A", "A|B", "A|C"])
        self.assertTrue(self.session.is_loaded(self.file))
        respelled = os.path.join(self.folder, ".", "master.txt")
        self.assertTrue(self.session.is_loaded(respelled))
        self.assertEqual(self.session.load_reference(respelled), first)
        self.assertEqual(self.host.loads, 1)

    def test_a_file_changed_on_disk_is_loaded_again(self):
        self.session.load_reference(self.file)
        held = self.host.released[-1:]
        self.reference("master.txt", "A")
        os.utime(self.file, (1, 1))
        self.assertEqual(self.session.load_reference(self.file), ["A"])
        self.assertEqual(self.host.loads, 2)
        self.assertEqual(held, [None])  # the first load found nothing to release
        self.assertEqual(self.host.released[-1], {"paths": ["A", "A|B", "A|C"]})

    def test_a_file_saved_while_it_loads_is_loaded_again(self):
        """Bug: its time was read after the load, so what was held passed for
        the file as saved since. Fixed: 2026-12-23"""
        load = self.host.load_reference

        def saved_meanwhile(path, progress=None):
            reference = load(path)
            self.reference("master.txt", "A", "NEW")
            os.utime(path, (5, 5))
            return reference

        self.host.load_reference = saved_meanwhile
        self.assertEqual(self.session.load_reference(self.file), ["A", "A|B", "A|C"])
        self.host.load_reference = load
        self.assertEqual(self.session.load_reference(self.file), ["A", "NEW"])

    def test_a_reference_whose_nodes_are_gone_is_loaded_again(self):
        self.session.load_reference(self.file).clear()
        self.assertEqual(len(self.session.load_reference(self.file)), 3)
        self.assertEqual(self.host.loads, 2)

    def test_another_file_replaces_the_held_one(self):
        self.session.load_reference(self.file)
        other = self.reference("other.txt", "Z")
        self.assertEqual(self.session.load_reference(other), ["Z"])
        self.assertFalse(self.session.is_loaded(self.file))
        self.assertTrue(self.session.is_loaded(other))

    def test_a_file_that_does_not_load_holds_nothing(self):
        empty = self.reference("empty.txt")
        self.assertIsNone(self.session.load_reference(empty))
        self.assertFalse(self.session.is_loaded(empty))

    def test_a_load_tells_how_far_it_is_and_one_that_is_held_has_nothing_to_tell(self):
        told = []

        def progress(*said):
            told.append(said)

        self.session.load_reference(self.file, progress=progress)
        self.session.load_reference(self.file, progress=progress)
        self.assertEqual(told, [(1, 9, "reading")])

    def test_a_load_that_is_canceled_holds_nothing(self):
        self.session.load_reference(self.file)
        other = self.reference("other.txt", "Z")
        with self.assertRaises(OperationCancelled):
            self.session.load_reference(other, progress=lambda *_said: False)
        self.assertFalse(self.session.is_loaded(self.file))
        self.assertFalse(self.session.is_loaded(other))
        self.assertEqual(self.session.load_reference(other), ["Z"])

    def test_release_asks_the_host_even_when_nothing_is_held(self):
        """What an earlier session left in the scene may go then too."""
        self.session.release_reference()
        self.assertEqual(self.host.released, [None])


class TestAnalyze(_SessionCase):
    def test_the_scene_is_compared_with_the_reference(self):
        self.assertTrue(self.session.analyze(self.file, filter_lights=True))
        self.assertEqual(self.session.diff_result["missing"], ["A|C"])
        self.assertEqual(self.session.diff_result["extra"], ["X"])
        self.assertTrue(self.session.fuzzy_matching)
        self.assertEqual(
            self.host.filters,
            {"filter_meshes": False, "filter_cameras": False, "filter_lights": True},
        )

    def test_no_reference_a_missing_one_or_an_empty_one_is_refused(self):
        gone = os.path.join(self.folder, "gone.txt")
        for path in ("", gone, self.reference("empty.txt")):
            with self.subTest(path=path):
                self.assertFalse(self.session.analyze(path))
                self.assertIsNone(self.session.diff_result)

    def test_a_failed_analysis_leaves_no_earlier_one(self):
        """Bug: a reference that no longer loaded left the last diff, which a
        repair then ran from. Fixed: 2026-12-23"""
        gone = os.path.join(self.folder, "gone.txt")
        for path in ("", gone, self.reference("empty.txt")):
            with self.subTest(path=path):
                self.assertTrue(self.session.analyze(self.file))
                self.assertFalse(self.session.analyze(path))
                self.assertIsNone(self.session.diff_result)
                self.assertIsNone(self.session.hierarchy_sync)
                self.assertFalse(self.session.repair())

    def test_an_error_leaves_no_result(self):
        self.session.analyze(self.file)
        self.host.compare = None  # raises when it is called
        self.assertFalse(self.session.analyze(self.file))
        self.assertIsNone(self.session.diff_result)

    def test_clear_drops_the_analysis_and_the_reference(self):
        self.session.analyze(self.file)
        self.session.clear_analysis()
        self.assertIsNone(self.session.hierarchy_sync)
        self.assertIsNone(self.session.diff_result)
        self.assertFalse(self.session.is_loaded(self.file))


class TestRepair(_SessionCase):
    DIFFERENCES = {
        "missing": ["Ref|Kid", "Gone"],
        "extra": ["Cur|Kid", "Spare"],
        "reparented": [{"leaf": "L", "reference_path": "A|L", "current_path": "L"}],
        "fuzzy_matches": [{"target_name": "Ref", "current_name": "Cur", "score": 1.0}],
    }

    def _repair(self, *args, **options):
        engine = self.session.hierarchy_sync = _Engine(True, True)
        self.session.diff_result = self.DIFFERENCES
        return engine, self.session.repair(*args, **options)

    def test_it_needs_an_analysis(self):
        self.assertFalse(self.session.repair())

    def test_renames_go_first_then_stubs_then_moves_then_the_quarantine(self):
        """What a renamed parent settled is no longer missing or extra."""
        engine, answer = self._repair(quarantine_group="_Q", skip_animated=False)
        self.assertTrue(answer)
        self.assertEqual(
            [(repair, items) for repair, items, _dry, _options in engine.asked],
            [
                ("rename", self.DIFFERENCES["fuzzy_matches"]),
                ("stub", ["Gone"]),
                ("reparent", self.DIFFERENCES["reparented"]),
                ("quarantine", ["Spare"]),
            ],
        )
        self.assertEqual(engine.asked[-1][-1], {"group": "_Q", "skip_animated": False})
        self.assertEqual(self.DIFFERENCES["extra"], ["Cur|Kid", "Spare"])  # untouched

    def test_only_what_it_is_given_and_asked_for_is_repaired(self):
        engine, answer = self._repair(
            {"missing": ["Gone"], "extra": ["Spare"]}, quarantine_extras=False
        )
        self.assertTrue(answer)
        self.assertEqual([row[:2] for row in engine.asked], [("stub", ["Gone"])])

    def test_a_dry_run_takes_no_undo_step_and_keeps_the_analysis(self):
        engine, answer = self._repair(dry_run=True)
        self.assertTrue(answer and all(dry for _r, _i, dry, _o in engine.asked))
        self.assertEqual(self.host.undone, [])
        self.assertIs(self.session.hierarchy_sync, engine)

    def test_a_live_run_keeps_the_reference(self):
        """Bug: it was released, and the panel's refresh loaded it again, which
        emptied the host's undo queue: the repair could not be undone.
        Fixed: 2026-12-23"""
        self.session.analyze(self.file)
        self.assertTrue(self.session.repair(dry_run=False))
        self.assertIsNone(self.session.diff_result)
        self.assertEqual(self.session.load_reference(self.file), ["A", "A|B", "A|C"])
        self.assertEqual(self.host.loads, 1)

    def test_a_live_run_is_one_undo_step_and_drops_the_analysis(self):
        engine, answer = self._repair(dry_run=False)
        self.assertTrue(answer and not any(dry for _r, _i, dry, _o in engine.asked))
        self.assertEqual(
            self.host.undone, [("Hierarchy Sync: Repair Hierarchies", True)]
        )
        self.assertTrue(engine.dry_run)  # as the analysis set it
        self.assertIsNone(self.session.hierarchy_sync)

    def test_a_repair_that_did_nothing_says_so(self):
        """The host is told too (a falsy answer), and the analysis stays."""
        self.session.hierarchy_sync = _Engine(True, True, stubs=False)
        self.session.diff_result = {"missing": ["Gone"]}
        self.assertFalse(self.session.repair(dry_run=False))
        self.assertFalse(self.host.undone[0][1])
        self.assertEqual(self.session.diff_result, {"missing": ["Gone"]})


class TestPull(_SessionCase):
    def test_the_host_pulls_and_is_handed_the_held_reference(self):
        self.assertTrue(
            self.session.pull(["A|C", ""], self.file, dry_run=True, pull_children=True)
        )
        reference, targets, path, options = self.host.pulls[0]
        self.assertEqual((targets, path), (["A|C"], self.file))
        self.assertEqual(reference, {"paths": ["A", "A|B", "A|C"]})
        self.assertEqual(
            options,
            {
                "fuzzy_matching": True,
                "dry_run": True,
                "pull_children": True,
                "pull_mode": "Add to Scene",
            },
        )
        self.assertTrue(self.session.is_loaded(self.file))

    def test_a_live_pull_drops_the_analysis_and_holds_the_reference(self):
        """What asks for the reference next must not load it: a load can empty
        a host's undo queue, the pull's step with it."""
        self.session.analyze(self.file)
        self.assertTrue(self.session.pull(["A|C"], self.file, dry_run=False))
        self.assertIsNone(self.session.diff_result)
        self.assertTrue(self.session.is_loaded(self.file))
        self.assertEqual(self.host.released, [None])  # before the first load

    def test_it_answers_what_was_pulled_and_why_the_rest_was_not(self):
        """Bug: the answer was a yes or no, so a panel could only count what it
        had asked for. Fixed: 2026-12-24"""
        self.session.logger.setLevel("INFO")
        for dry_run, pulled, left in (
            (True, "[DRY-RUN] Would pull (1)", "[DRY-RUN] Would leave out (1)"),
            (False, "Pulled (1)", "Left out (1)"),
        ):
            with self.subTest(dry_run=dry_run):
                with mock.patch.object(self.session, "log_group") as said:
                    report = self.session.pull(["A|C", "A|Z"], self.file, dry_run=dry_run)
                self.assertTrue(report)
                self.assertEqual(report.pulled, ["A|C"])
                self.assertEqual(report.left, {"A|Z": "not in the reference"})
                self.assertEqual(
                    [call.args[:2] for call in said.call_args_list],
                    [(pulled, ["A|C"]), (left, ["A|Z: not in the reference"])],
                )

    def test_a_target_given_twice_is_asked_for_once(self):
        report = self.session.pull(["A|C", "", "A|C"], self.file, dry_run=False)
        self.assertEqual(self.host.pulls[0][1], ["A|C"])
        self.assertEqual(report.pulled, ["A|C"])

    def test_a_pull_that_brings_nothing_is_a_no_and_keeps_the_analysis(self):
        self.session.analyze(self.file)
        report = self.session.pull(["A|Z"], self.file, dry_run=False)
        self.assertFalse(report)
        self.assertEqual((report.pulled, list(report.left)), ([], ["A|Z"]))
        self.assertIsNotNone(self.session.diff_result)

    def _refused(self, targets, path):
        """What a pull of *targets* that came to nothing says of each."""
        report = self.session.pull(targets, path, dry_run=False)
        self.assertFalse(report)
        self.assertEqual(report.pulled, [])
        self.assertTrue(all(report.left.values()))
        return list(report.left)

    def test_a_reference_that_does_not_load_is_a_failed_pull(self):
        empty = self.reference("empty.txt")
        self.assertEqual(self._refused(["A"], empty), ["A"])
        self.assertEqual(self.host.pulls, [])

    def test_nothing_to_pull_or_no_file_is_refused(self):
        self.assertEqual(self._refused([""], self.file), [])
        self.assertEqual(self._refused(["A"], ""), ["A"])
        self.assertEqual(self._refused(["A"], self.file + ".gone"), ["A"])
        self.assertEqual(self.host.pulls, [])

    def test_an_error_is_a_failed_pull(self):
        self.session.analyze(self.file)
        self.host.pull = None  # raises when it is called
        self.assertEqual(self._refused(["A|C"], self.file), ["A|C"])
        self.assertIsNotNone(self.session.diff_result)


class TestTheHostSeam(BaseTestCase):
    def test_the_pure_host_satisfies_the_seam(self):
        self.assertIsInstance(PureHierarchySyncHost(), HierarchySyncHost)

    def test_a_session_with_no_host_holds_and_changes_nothing(self):
        session = HierarchySyncSessionBase()
        session.logger.setLevel("CRITICAL")
        self.assertEqual(session.current_scene_nodes(), [])
        self.assertIsNone(session.load_reference(__file__))
        self.assertFalse(session.analyze(__file__))
        self.assertFalse(session.pull(["A"], __file__, dry_run=False))
        self.assertEqual(session.loggers(), [HierarchySyncSessionBase.logger])


if __name__ == "__main__":
    unittest.main()

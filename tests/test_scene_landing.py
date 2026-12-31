# !/usr/bin/python
# coding=utf-8
"""Tests for the landing every importer shares (``core_utils/handoff/scene_landing.py``):
its rows, its gates, its order, the stop rule and the one wording of a step that failed.

No host and no file: a part is a function that notes it ran.
"""

import logging
from unittest import mock
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pythontk as ptk
from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.core_utils.handoff.scene_landing import LandingStep, SceneLanding


def _document(**sections):
    return {"version": HandoffManifest.VERSION, **sections}


class _Case(unittest.TestCase):
    def setUp(self):
        self.ran = []

    def part(self, name, fails=False):
        def run(landing):
            self.ran.append(name)
            if fails:
                raise RuntimeError(f"{name} broke")

        return run

    def parts(self, *names):
        return {name: self.part(name) for name in names}


class TestTheRows(_Case):
    def test_every_step_stands_in_a_stage_of_the_landing_order(self):
        for step in SceneLanding.STEPS:
            with self.subTest(step=step.name):
                self.assertIsInstance(step, LandingStep)
                self.assertIn(step.stage, HandoffManifest.LANDING)

    def test_each_name_is_one_step(self):
        names = [step.name for step in SceneLanding.STEPS]
        self.assertEqual(len(names), len(set(names)))

    def test_a_section_a_step_names_is_one_the_document_holds(self):
        sections = set(HandoffManifest.SECTIONS)
        for step in SceneLanding.STEPS:
            if step.section is not None:
                with self.subTest(step=step.name):
                    self.assertIn(step.section, sections)

    def test_only_the_scene_step_costs_the_import(self):
        self.assertEqual([step.name for step in SceneLanding.STEPS if not step.best_effort], [SceneLanding.SCENE])

    def test_it_is_registered_at_the_root(self):
        self.assertIs(ptk.SceneLanding, SceneLanding)
        self.assertIs(ptk.LandingStep, LandingStep)


class TestWhatRuns(_Case):
    def test_a_step_with_no_part_does_not_run(self):
        landing = SceneLanding(_document(lights=[{}], materials=[{}]), parts=self.parts("scene", "lights"))
        landing.run()
        self.assertEqual(self.ran, ["scene", "lights"])

    def test_a_part_under_no_steps_name_is_refused(self):
        with self.assertRaises(ValueError) as said:
            SceneLanding(parts=self.parts("scene", "lihgts"))
        self.assertIn("'lihgts'", str(said.exception))
        with self.assertRaises(ValueError):
            SceneLanding(parts=self.parts("scene"), labels={"scenes": "x"})

    def test_a_section_admits_its_step_only_where_it_holds_something(self):
        for document, want in ((None, ["scene"]), (_document(lights=[]), ["scene"]), (_document(lights=[{}]), ["scene", "lights"])):
            with self.subTest(document=document):
                self.ran = []
                SceneLanding(document, parts=self.parts("scene", "lights")).run()
                self.assertEqual(self.ran, want)

    def test_an_option_admits_its_step_only_where_it_is_asked_for(self):
        for options, want in (({}, ["scene"]), ({"reduce_keys": ""}, ["scene"]), ({"reduce_keys": "extremes", "adopt_clock": True}, ["scene", "clock", "keys"])):
            with self.subTest(options=options):
                self.ran = []
                SceneLanding(parts=self.parts("scene", "keys", "clock"), options=options).run()
                self.assertEqual(self.ran, want)

    def test_the_records_land_where_scene_data_is_asked_for_and_either_section_is_carried(self):
        parts = ("scene", "records")
        shots = {"version": 2, "shots": [{"name": "a"}]}
        for document, options, want in (
            (_document(shots=shots), {"scene_data": True}, ["scene", "records"]),
            (_document(shots=shots), {"scene_data": False}, ["scene"]),
            (_document(records={"emissive": {}}), {"scene_data": True}, ["scene", "records"]),
            (_document(lights=[{}]), {"scene_data": True}, ["scene"]),
        ):
            with self.subTest(document=sorted(document), options=options):
                self.ran = []
                SceneLanding(document, parts=self.parts(*parts), options=options).run()
                self.assertEqual(self.ran, want)

    def test_the_records_land_before_their_carriers_are_settled(self):
        """A carrier settled first would be gone, or merged, before the records it
        holds were read off it."""
        document = _document(shots={"shots": [{}]})
        SceneLanding(document, parts=self.parts("settle", "records", "scene"), options={"scene_data": True}).run()
        self.assertEqual(self.ran, ["scene", "records", "settle"])

    def test_steps_run_in_the_landing_order_however_they_were_registered(self):
        document = _document(lights=[{}], materials=[{}])
        names = ["media", "settle", "keys", "machinery", "rig", "lights", "clock", "materials", "scene"]
        # The file states its rig: the importer says whether it read one to build and to strip.
        options = {"adopt_clock": True, "reduce_keys": "extremes", "media_home": "somewhere", "rig": True, "machinery": True}
        SceneLanding(document, parts=self.parts(*names), options=options).run()
        self.assertEqual(self.ran, names[::-1])

    def test_a_part_reads_and_replaces_what_the_landing_holds(self):
        def scene(landing):
            landing.objects = ["a", "b"]
            landing.kept["made"] = 2

        def keys(landing):
            landing.objects = landing.objects[: landing.kept["made"] - 1]

        made = SceneLanding(parts={"scene": scene, "keys": keys}, options={"reduce_keys": "extremes"}).run()
        self.assertEqual(made, ["a"])


class TestProgressAndStopping(_Case):
    def test_progress_counts_the_steps_that_run_and_ends_with_the_done_label(self):
        seen = []
        landing = SceneLanding(_document(lights=[{}]), parts=self.parts("scene", "lights", "keys"), labels={"scene": "Importing the FBX"})
        landing.run(lambda done, total, text: seen.append((done, total, text)))
        self.assertEqual(seen, [(0, 2, "Importing the FBX"), (1, 2, "Building the lights"), (2, 2, "Imported")])
        self.assertEqual(len(landing.plan()), 2)

    def test_a_stop_before_the_scene_lands_imports_nothing(self):
        landing = SceneLanding(parts=self.parts("scene", "settle"))
        with self.assertRaises(ptk.OperationCancelled) as said:
            landing.run(lambda done, total, text: False)
        self.assertEqual(str(said.exception), "Import stopped before: Importing the scene")
        self.assertEqual(self.ran, [])
        self.assertFalse(landing.landed)

    def test_a_stop_after_the_scene_landed_is_said_once_and_the_landing_finishes(self):
        landing = SceneLanding(parts=self.parts("scene", "settle", "media"), options={"media_home": "x"})
        with self.assertLogs(landing.logger, level=logging.WARNING) as caught:
            landing.run(lambda done, total, text: done == 0)
        self.assertEqual(self.ran, ["scene", "settle", "media"])
        self.assertEqual(len(caught.output), 1)
        self.assertIn("finishing the import", caught.output[0])

    def test_a_step_reports_from_inside_at_its_place_on_the_bar(self):
        seen = []
        parts = {"scene": self.part("scene"), "settle": lambda landing: landing.tell("Working: 3 of 9")}
        SceneLanding(parts=parts, labels={"settle": "Settling"}).run(lambda done, total, text: seen.append((done, total, text)))
        self.assertEqual(seen[1:], [(1, 2, "Settling"), (1, 2, "Working: 3 of 9"), (2, 2, "Imported")])
        SceneLanding(parts=parts).run()  # with none to hear it
        SceneLanding(parts=parts).tell("before it runs")

    def test_a_stop_asked_for_inside_a_step_goes_by_the_same_rule(self):
        """Bug, fixed 2026-12-28: a part that reported to the caller itself obeyed a stop after
        the scene had landed, and half of it was left."""
        for name, stops in ("scene", True), ("settle", False):
            with self.subTest(name):
                parts = self.parts("scene", "settle", "media")
                parts[name] = lambda landing, name=name: (landing.tell("Working"), self.ran.append(name))
                self.ran, landing = [], SceneLanding(parts=parts, options={"media_home": "x"})
                with mock.patch.object(landing.logger, "warning") as said:
                    if stops:
                        with self.assertRaises(ptk.OperationCancelled):
                            landing.run(lambda done, total, text: text != "Working")
                    else:
                        landing.run(lambda done, total, text: text != "Working")
                self.assertEqual((self.ran, landing.landed, said.call_count), ([], False, 0) if stops else (["scene", "settle", "media"], True, 1))

    def test_a_stop_at_the_last_report_is_not_said(self):
        """The last report has nothing left to stop: a stop answered there is no
        request the landing went against, and nothing is said of it."""
        landing = SceneLanding(parts=self.parts("scene", "settle"))
        with mock.patch.object(landing.logger, "warning") as said:
            landing.run(lambda done, total, text: done < total)
        self.assertEqual(self.ran, ["scene", "settle"])
        said.assert_not_called()


class TestTheClockIsAdopted(unittest.TestCase):
    """The one statement of when the open scene takes the clock of what lands: every
    importer asks it, before the import."""

    def test_asked_for_it_is_taken_and_refused_it_is_kept(self):
        def unasked():
            raise AssertionError("the scene is asked only where the answer depends on it")

        self.assertTrue(SceneLanding.adopts(True, unasked))
        for refused in (False, None, "", "never"):
            self.assertFalse(SceneLanding.adopts(refused, unasked), refused)

    def test_auto_takes_it_only_into_a_scene_holding_nothing_a_person_made(self):
        self.assertTrue(SceneLanding.adopts("auto", lambda: False))
        self.assertFalse(SceneLanding.adopts("auto", lambda: True))


class TestAStepThatFails(_Case):
    def test_it_is_said_in_one_wording_and_the_rest_runs(self):
        parts = {"scene": self.part("scene"), "settle": self.part("settle", fails=True), "media": self.part("media")}
        landing = SceneLanding(parts=parts, options={"media_home": "x"})
        with self.assertLogs(landing.logger, level=logging.WARNING) as caught:
            landing.run()
        self.assertEqual(self.ran, ["scene", "settle", "media"])
        self.assertEqual([line.split(":", 2)[2] for line in caught.output], ["Settling the records carriers failed (settle broke); skipped."])

    def test_the_scene_steps_failure_is_the_imports(self):
        landing = SceneLanding(parts={"scene": self.part("scene", fails=True), "settle": self.part("settle")})
        with self.assertRaises(RuntimeError):
            landing.run()
        self.assertEqual(self.ran, ["scene"])

    def test_a_piece_of_a_part_fails_in_the_same_wording(self):
        landing = SceneLanding(parts=self.parts("scene"))
        with self.assertLogs(landing.logger, level=logging.WARNING) as caught:
            self.assertIsNone(landing.attempt("Taking its records", lambda: 1 / 0))
            self.assertEqual(landing.attempt("Taking its records", lambda: 3), 3)
        self.assertEqual(len(caught.output), 1)
        self.assertIn("Taking its records failed (division by zero); skipped.", caught.output[0])


if __name__ == "__main__":
    unittest.main()

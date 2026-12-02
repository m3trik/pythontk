# !/usr/bin/python
# coding=utf-8
"""Tests for ``ManifestEdits`` (``core_utils/engines/shots/manifest/manifest_edits.py``):
a user's edits, recorded against the sheet's own identities and composed over
freshly parsed steps -- never written into them.
"""

import os
import sys
import unittest

_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from pythontk.core_utils.engines.shots.manifest.manifest_edits import ManifestEdits
from pythontk.core_utils.engines.shots.manifest.manifest_engine import ShotManifest
from pythontk.core_utils.engines.shots.manifest.manifest_model import (
    BuilderObject,
    BuilderStep,
)
from pythontk.core_utils.engines.shots.shot_model import ShotStore


def _sheet():
    """Three steps, as a parse gives them."""
    return [
        BuilderStep(
            "A01",
            "A",
            "Access",
            "Open the door",
            [
                BuilderObject("door", behaviors=["show"]),
                BuilderObject("bolt01"),
            ],
        ),
        BuilderStep("A02", "A", "Access", "Unhook", [BuilderObject("latch")]),
        BuilderStep("B01", "B", "Repair", "Swap", [BuilderObject("solenoid")]),
    ]


def _names(steps):
    return {s.step_id: [o.name for o in s.objects] for s in steps}


class TestApply(unittest.TestCase):
    def test_no_edits_is_the_sheet_as_is_and_never_the_same_objects(self):
        sheet = _sheet()
        out = ManifestEdits().apply(sheet)
        self.assertEqual(out, sheet)
        self.assertIsNot(out[0], sheet[0])

    def test_the_sheet_is_never_changed(self):
        sheet = _sheet()
        edits = ManifestEdits()
        edits.set_step("A01", "name", "Door_Open")
        edits.set_object("A01", "bolt01", "name", "bolt_01")
        edits.set_object("A01", "door", "step", "A02")
        edits.apply(sheet)
        self.assertEqual(sheet, _sheet())

    def test_step_rename_and_description_keep_the_id(self):
        edits = ManifestEdits()
        edits.set_step("A01", "name", "Door_Open")
        edits.set_step("A01", "description", "Open it", sheet="Open the door")
        step = edits.apply(_sheet())[0]
        self.assertEqual((step.step_id, step.shot_name), ("A01", "Door_Open"))
        self.assertEqual(step.description, "Open it")
        self.assertEqual(step.sheet, {"name": "A01", "description": "Open the door"})

    def test_object_rename_points_the_step_at_another_name(self):
        edits = ManifestEdits()
        edits.set_object("A01", "bolt01", "name", "bolt_01")
        step = edits.apply(_sheet())[0]
        self.assertEqual([o.name for o in step.objects], ["door", "bolt_01"])
        self.assertEqual(step.objects[1].sheet, {"name": "bolt01"})

    def test_a_rename_onto_another_objects_sheet_name_keeps_both_edits(self):
        edits = ManifestEdits()
        edits.set_object("A01", "door", "name", "bolt01")
        edits.set_object("A01", "bolt01", "name", "door")
        step = edits.apply(_sheet())[0]
        self.assertEqual([o.name for o in step.objects], ["bolt01", "door"])
        self.assertEqual(step.objects[0].behaviors, ["show"])

    def test_hide_and_move_objects(self):
        edits = ManifestEdits()
        edits.set_object("A01", "bolt01", "hidden", True)
        edits.set_object("A01", "door", "step", "B01")
        out = edits.apply(_sheet())
        self.assertEqual(
            _names(out), {"A01": [], "A02": ["latch"], "B01": ["solenoid", "door"]}
        )
        moved = out[2].objects[1]
        self.assertEqual(moved.sheet, {"step": "A01"})
        self.assertEqual(moved.behaviors, ["show"])  # moves whole
        self.assertEqual(ManifestEdits.anchor(out[2], moved), ("A01", "door"))
        self.assertEqual(edits.hidden_objects("A01"), [("A01", "bolt01")])

    def test_a_hidden_object_lists_where_it_was_moved(self):
        edits = ManifestEdits()
        edits.set_object("A01", "door", "step", "B01")
        edits.set_object("A01", "door", "hidden", True)
        self.assertEqual(edits.hidden_objects("A01"), [])
        self.assertEqual(edits.hidden_objects("B01"), [("A01", "door")])
        self.assertEqual(_names(edits.apply(_sheet()))["B01"], ["solenoid"])

    def test_every_hidden_object_wherever_it_sits(self):
        """The panel's Show > Hidden Objects shows them all at once."""
        edits = ManifestEdits()
        edits.set_object("A01", "door", "step", "B01")
        edits.set_object("A01", "door", "hidden", True)
        edits.set_object("A02", "latch", "hidden", True)
        self.assertEqual(
            sorted(edits.hidden_objects()), [("A01", "door"), ("A02", "latch")]
        )

    def test_behaviors_edit_records_the_sheets(self):
        edits = ManifestEdits()
        edits.set_object("A01", "door", "behaviors", ["hide"], sheet=["show"])
        obj = edits.apply(_sheet())[0].objects[0]
        self.assertEqual(obj.behaviors, ["hide"])
        self.assertEqual(obj.sheet, {"behaviors": ["show"]})

    def test_a_behaviors_settings_edit_is_its_look_over_the_sheets(self):
        """Revision 5: a child added by hand (``show`` at once) is its block with settings, so a
        Local Edit keeps them with the behavior: over the sheet's own, for that behavior alone,
        and dropped where they equal the sheet's."""
        sheet = _sheet()
        sheet[0].look_settings = {("door", "show"): {"fade": "2", "until": "B01"}}
        edits = ManifestEdits()
        edits.set_object("A01", "door", "settings", {"show": {"fade": "0"}}, sheet={"show": {"fade": "2"}})
        out = edits.apply(sheet)
        self.assertEqual(out[0].look_settings[("door", "show")], {"fade": "0", "until": "B01"})
        self.assertEqual(out[0].objects[0].sheet, {"settings": {"show": {"fade": "2", "until": "B01"}}})
        self.assertEqual(sheet[0].look_settings[("door", "show")]["fade"], "2", "the sheet is never changed")
        edits.set_object("A01", "door", "settings", {"show": {"fade": "2"}}, sheet={"show": {"fade": "2"}})
        self.assertEqual(edits.objects, {}, "the sheet's own: no edit")

    def test_settings_for_a_behavior_the_object_lacks_are_left_aside(self):
        edits = ManifestEdits()
        edits.set_object("A01", "door", "settings", {"hide": {"fade": "0"}}, sheet={})
        self.assertNotIn(("door", "hide"), edits.apply(_sheet())[0].look_settings)

    def test_a_saved_settings_edit_reads_back_and_a_malformed_one_is_dropped(self):
        data = {"objects": {"A01": {"door": {"settings": {"show": {"fade": "0"}, "hide": "loud"}}}}}
        edits = ManifestEdits.from_dict(data)
        self.assertEqual(edits.objects["A01"]["door"]["settings"], {"show": {"fade": "0"}})
        self.assertEqual(ManifestEdits.from_dict(edits.to_dict()).objects, edits.objects)
        old = ManifestEdits.from_dict({"objects": {"A01": {"door": {"settings": {"fade_in": {"fade": "0"}}}}}})
        self.assertEqual(old.objects["A01"]["door"]["settings"], {"show": {"fade": "0"}}, "a renamed behavior")

    def test_a_renamed_object_keeps_the_look_its_rows_gave_it(self):
        """Bug: a rename by Local Edit left the sheet's look settings and takes on the sheet's
        name, so the renamed object was keyed as the recipe has it, its row's fade and take
        lost (found 2026-11-29). Fixed: they follow it to its new name."""
        sheet = _sheet()
        sheet[0].look_settings = {("door", "show"): {"fade": "2"}}
        sheet[0].look_takes = {("door", "show"): "A01_2"}
        edits = ManifestEdits()
        edits.set_object("A01", "door", "name", "door_LOC")
        out = edits.apply(sheet)
        self.assertEqual(out[0].look_settings, {("door_LOC", "show"): {"fade": "2"}})
        self.assertEqual(out[0].look_takes, {("door_LOC", "show"): "A01_2"})
        moved = ManifestEdits()
        moved.set_object("A01", "door", "step", "A02")
        out = moved.apply(sheet)
        self.assertEqual((out[0].look_settings, out[1].look_settings), ({}, {("door", "show"): {"fade": "2"}}),
                         "a moved object takes its look to its new step")

    def test_a_steps_title_is_an_edit_over_its_sheets_step_name(self):
        """Both manifests' Name cell (2026-12-01): a step's title, its sheet's Step Name, edited here."""
        sheet = _sheet()
        sheet[0]._pass_through["step_name"] = "Open"
        edits = ManifestEdits()
        edits.set_step("A01", "title", "Open the door", sheet="Open")
        step = edits.apply(sheet)[0]
        self.assertEqual((step.pass_through["step_name"], step.sheet["title"]), ("Open the door", "Open"))
        edits.set_step("A01", "title", "Open", sheet="Open")
        self.assertEqual(edits.steps, {}, "the sheet's again: no edit")
        with self.assertRaises(ValueError):
            edits.set_step("A01", "title", " ", sheet="Open")
        # The review: a sheet with no Step Name: an empty title is its own (Sheet's), so the edit goes.
        edits.set_step("A02", "title", "Unhook it", sheet="")
        edits.set_step("A02", "title", "", sheet="")
        self.assertEqual(edits.steps, {})
        edits.set_step("A01", "title", "Open the door", sheet="Open")
        self.assertEqual(ManifestEdits.from_dict(edits.to_dict()).steps, edits.steps, "kept with the scene")
        self.assertEqual(ManifestEdits.from_dict({"steps": {"A01": {"title": "  "}}}).steps, {}, "a blank title saved: not kept")

    def test_an_added_object_joins_its_step_its_behaviors_each_added(self):
        """The Shot Manifest's Add Object (2026-12-01): an object the sheet does not list, given to a step here."""
        edits = ManifestEdits()
        edits.add_object("A02", "lever", ["highlight"])
        steps = edits.apply(_sheet())
        lever = steps[1].objects[-1]
        self.assertEqual((lever.name, lever.behaviors, lever.sheet), ("lever", ["highlight"], {"added": True, "behaviors": []}))
        self.assertEqual(edits.stale(_sheet()), [], "nothing stale: the sheet need not list it")
        again = ManifestEdits.from_dict(edits.to_dict())
        self.assertEqual(again.objects, edits.objects, "kept with the scene")
        self.assertTrue(edits.revert_object("A02", "lever"))
        self.assertEqual([o.name for o in edits.apply(_sheet())[1].objects], ["latch"], "reverted: gone")
        with self.assertRaises(ValueError):
            edits.add_object("A02", "lever", [])
        # The review: an object the sheet lists with an edit of its own is never overwritten.
        edits.set_object("A02", "latch", "hidden", True)
        with self.assertRaises(ValueError):
            edits.add_object("A02", "latch", ["show"])
        self.assertEqual(edits.object_record("A02", "latch"), {"hidden": True})
        # One in a step added here is no stale edit; one left with no behavior goes.
        sid = edits.add_step("A01")
        edits.add_object(sid, "lever", ["highlight"])
        self.assertEqual(edits.stale(_sheet()), [])
        edits.set_object(sid, "lever", "behaviors", [], sheet=[])
        self.assertNotIn(sid, edits.objects, "nothing to do: gone")

    def test_hidden_steps_are_left_out(self):
        edits = ManifestEdits()
        edits.set_step("A02", "hidden", True)
        self.assertEqual([s.step_id for s in edits.apply(_sheet())], ["A01", "B01"])
        self.assertEqual(edits.hidden_steps(), ["A02"])

    def test_added_steps_go_after_their_anchor_and_take_its_section(self):
        edits = ManifestEdits()
        new = edits.add_step("A02", taken=["A01", "A02", "B01"])
        top = edits.add_step("", taken=["A01", "A02", "B01"])
        self.assertEqual((new, top), ("NEW_STEP", "NEW_STEP_2"))
        edits.set_object("A01", "door", "step", new)
        out = edits.apply(_sheet())
        self.assertEqual(
            [s.step_id for s in out], ["NEW_STEP_2", "A01", "A02", "NEW_STEP", "B01"]
        )
        self.assertEqual((out[3].section, out[3].section_title), ("A", "Access"))
        self.assertEqual([o.name for o in out[3].objects], ["door"])
        self.assertTrue(edits.is_added(new))
        self.assertFalse(edits.is_added("A01"))

    def test_add_step_numbers_past_names_already_used(self):
        edits = ManifestEdits()
        self.assertEqual(edits.add_step("A01", taken=["new_step"]), "NEW_STEP_2")

    def test_an_added_step_can_take_the_id_it_is_given(self):
        """A shot added to the manifest keeps its name as its step's ID;
        numbered past the steps and names already used, as NEW_STEP is."""
        edits = ManifestEdits()
        self.assertEqual(edits.add_step("A01", step_id="A01_2"), "A01_2")
        self.assertEqual(
            edits.add_step("A01", taken=["a01_3"], step_id="A01_3"), "A01_3_2"
        )
        self.assertEqual(edits.add_step("A01", step_id="A01_2"), "A01_2_2")
        self.assertEqual(edits.add_step("A01", step_id="  "), "NEW_STEP")

    def test_removing_an_added_step_puts_its_objects_home(self):
        edits = ManifestEdits()
        new = edits.add_step("A01")
        later = edits.add_step(new)
        edits.set_step(new, "name", "Prep")
        edits.set_object("A01", "door", "step", new)
        self.assertTrue(edits.remove_step(new))
        self.assertFalse(edits.remove_step("A01"))  # a sheet step: not removable
        self.assertEqual(edits.steps, {})
        self.assertEqual(edits.objects, {})
        # The step added after it takes its place, not the top.
        self.assertEqual(edits.added, [{"step_id": later, "after": "A01"}])
        self.assertEqual(_names(edits.apply(_sheet()))["A01"], ["door", "bolt01"])

    def test_a_move_into_a_step_that_lists_the_name_stays_home(self):
        """The sheet later lists the moved object in its target step: no
        duplicate there -- the object stays where the sheet has it."""
        sheet = _sheet()
        sheet[1].objects.append(BuilderObject("door"))
        edits = ManifestEdits()
        edits.set_object("A01", "door", "step", "A02")
        out = edits.apply(sheet)
        self.assertEqual(_names(out)["A01"], ["bolt01", "door"])
        self.assertEqual(_names(out)["A02"], ["latch", "door"])
        self.assertEqual(out[0].objects[1].sheet, {})
        self.assertEqual(edits.stale(sheet), ["A01 / door: A02 lists it already"])

    def test_stale_edits_are_skipped_and_described(self):
        edits = ManifestEdits()
        edits.set_step("Z99", "name", "Gone")
        edits.set_object("A01", "ghost", "name", "x")
        edits.set_object("A01", "door", "step", "Z99")
        self.assertEqual(edits.apply(_sheet()), _sheet())
        self.assertEqual(
            edits.stale(_sheet()),
            [
                "Z99: no such step",
                "A01 / ghost: no such object",
                "A01 / door: no step Z99 to move to",
            ],
        )


class TestEditing(unittest.TestCase):
    def test_setting_the_sheets_value_drops_the_edit(self):
        edits = ManifestEdits()
        edits.set_step("A01", "name", "X")
        edits.set_step("A01", "name", "A01")
        edits.set_object("A01", "door", "step", "B01")
        edits.set_object("A01", "door", "step", "A01")
        edits.set_object("A01", "door", "behaviors", ["a"], sheet=("a",))
        self.assertFalse(edits.has_edits)
        self.assertEqual(edits.count(), 0)

    def test_values_are_validated(self):
        edits = ManifestEdits()
        with self.assertRaises(ValueError):
            edits.set_step("A01", "name", "  ")
        with self.assertRaises(ValueError):
            edits.set_step("A01", "section", "x")
        with self.assertRaises(ValueError):
            edits.set_step("A01", "description", "x")  # sheet value required
        with self.assertRaises(ValueError):
            edits.set_object("A01", "door", "behaviors", ["x"])

    def test_revert_one_field_or_all(self):
        edits = ManifestEdits()
        edits.set_step("A01", "name", "X")
        edits.set_step("A01", "hidden", True)
        self.assertTrue(edits.revert_step("A01", "hidden"))
        self.assertEqual(edits.step_record("A01"), {"name": "X"})
        edits.set_object("A01", "door", "name", "d")
        edits.set_object("A01", "door", "hidden", True)
        self.assertTrue(edits.revert_object("A01", "door"))
        self.assertFalse(edits.revert_object("A01", "door"))
        self.assertEqual(edits.count(), 1)

    def test_rename_all_renames_each_occurrence_in_its_own_step(self):
        sheet = _sheet()
        sheet[2].objects.append(BuilderObject("door"))
        edits = ManifestEdits()
        edits.set_object("A01", "door", "step", "A02")
        n = edits.rename_all(edits.apply(sheet), "door", "red_door")
        self.assertEqual(n, 2)
        self.assertEqual(edits.object_record("A01", "door")["name"], "red_door")
        self.assertEqual(edits.object_record("B01", "door"), {"name": "red_door"})
        self.assertEqual(
            _names(edits.apply(sheet)),
            {
                "A01": ["bolt01"],
                "A02": ["latch", "red_door"],
                "B01": ["solenoid", "red_door"],
            },
        )

    def test_name_taken_ignores_case_and_the_step_itself(self):
        steps = _sheet()
        steps[1].name = "Unhook"
        self.assertEqual(ManifestEdits.name_taken(steps, "unhook"), "A02")
        self.assertIsNone(ManifestEdits.name_taken(steps, "unhook", step_id="A02"))
        self.assertIsNone(ManifestEdits.name_taken(steps, "A02"))  # renamed away

    def test_round_trip_and_tolerant_read(self):
        edits = ManifestEdits()
        edits.set_step("A01", "name", "X")
        edits.set_object("A01", "door", "hidden", True)
        edits.add_step("A01")
        again = ManifestEdits.from_dict(edits.to_dict())
        self.assertEqual(again.to_dict(), edits.to_dict())
        junk = {
            "steps": {"A01": {"name": "X", "colour": "red"}, "A02": "bad"},
            "objects": {"A01": {"door": {"bogus": 1}}, "A02": []},
            "added": [{"after": "A01"}, "bad"],
        }
        junk["steps"]["A03"] = {"name": " ", "hidden": "yes", "description": 7}
        junk["objects"]["B01"] = {"x": {"behaviors": "show", "step": ""}}
        read = ManifestEdits.from_dict(junk)  # wrong types are left out too
        self.assertEqual(read.steps, {"A01": {"name": "X"}})
        self.assertEqual((read.objects, read.added), ({}, []))
        self.assertFalse(ManifestEdits.from_dict(None).has_edits)

    def test_a_section_of_the_wrong_shape_is_left_out_not_raised_on(self):
        """Bug: the tolerant reader raised on a saved section of the wrong
        shape (``steps`` a list, ``added`` a number) instead of dropping it.
        Fixed: 2026-10-10"""
        read = ManifestEdits.from_dict(
            {"steps": ["A01"], "objects": ["door"], "added": 3}
        )
        self.assertFalse(read.has_edits)
        read = ManifestEdits.from_dict(
            {"steps": {"A01": {"name": "X"}}, "objects": "door", "added": "A02"}
        )
        self.assertEqual(
            (read.steps, read.objects, read.added), ({"A01": {"name": "X"}}, {}, [])
        )


class TestTheScenesLayers(unittest.TestCase):
    """Bug: a sheet's edit layer was found by its exact path, so a sheet
    moved, renamed in its folder's spelling or opened through another mount
    found no layer and its edits silently stopped applying (a production scene
    keeps the 5 renames that fix its sheet's object names under a personal
    Dropbox folder's path).
    Fixed: 2026-10-11 -- the path first, else the ONE layer of that file
    name, re-keyed to the new path on save (maintainer 2026-10-11)."""

    OLD = "O:/Dropbox/someone/docs/x.csv"
    NEW = "C:/mount/elsewhere/x.csv"

    def setUp(self):
        self.store = ShotStore()
        edits = ManifestEdits()
        edits.set_object("A01", "door", "name", "door_geo")
        self.store.manifest_edits[self.OLD] = edits.to_dict()
        self.store.manifest_tags[self.OLD] = {"A01": "tag3"}

    def test_a_moved_sheet_finds_its_layer_by_file_name(self):
        self.assertEqual(ManifestEdits.layer_key(self.store, self.NEW), self.OLD)
        steps = ManifestEdits.read(self.store, self.NEW).apply(_sheet())
        self.assertEqual(_names(steps)["A01"], ["door_geo", "bolt01"])

    def test_the_exact_path_wins_in_either_spelling(self):
        self.store.manifest_edits[self.NEW] = ManifestEdits().to_dict()
        self.assertEqual(ManifestEdits.layer_key(self.store, self.NEW), self.NEW)
        backslashed = self.OLD.replace("/", "\\")
        self.assertEqual(ManifestEdits.layer_key(self.store, backslashed), self.OLD)

    def test_two_same_named_sheets_never_share_edits(self):
        other = ManifestEdits()
        other.set_step("A01", "name", "Other")
        self.store.manifest_edits["D:/b/x.csv"] = other.to_dict()
        # Each sheet still finds its own by its path ...
        self.assertEqual(ManifestEdits.layer_key(self.store, self.OLD), self.OLD)
        read = ManifestEdits.read(self.store, "D:/b/x.csv")
        self.assertEqual(read.step_record("A01"), {"name": "Other"})
        # ... and a third of that name takes neither.
        self.assertIsNone(ManifestEdits.layer_key(self.store, self.NEW))
        self.assertFalse(ManifestEdits.read(self.store, self.NEW).has_edits)

    def test_another_file_name_and_the_scene_layer_match_only_themselves(self):
        self.assertIsNone(ManifestEdits.layer_key(self.store, "O:/docs/y.csv"))
        self.assertIsNone(ManifestEdits.layer_key(self.store, ""))
        self.assertIsNone(ManifestEdits.layer_key(None, self.OLD))
        self.store.manifest_edits[""] = ManifestEdits().to_dict()
        self.assertEqual(ManifestEdits.layer_key(self.store, ""), "")

    def test_the_behavior_modes_are_the_scenes_and_survive_a_change_of_options(self):
        """Maintainer 2026-11-23: which behavior types a build keys or marks is
        kept with the scene (whoever builds it builds the same); a sheet the
        scene keeps none for has ``None`` (the user's choices seed it)."""
        self.assertIsNone(ManifestEdits.behavior_modes(self.store, self.OLD))
        self.assertTrue(ManifestEdits.set_behavior_modes(self.store, self.OLD, ["highlight"], ["show", "highlight"]))
        self.assertFalse(ManifestEdits.set_behavior_modes(self.store, self.OLD, ["highlight"], ["show"]), "unchanged")
        modes = {"key": ["highlight"], "marker": ["show"]}
        self.assertEqual(ManifestEdits.behavior_modes(self.store, self.OLD), modes, "a type in both is keyed")
        self.assertIsNone(
            ManifestEdits.sheet_options(self.store, self.OLD),
            "modes alone keep no options: the user's own template still seeds the sheet",
        )
        ManifestEdits.set_sheet_options(self.store, self.OLD, "default", {"object_case": "upper"})
        self.assertEqual(ManifestEdits.behavior_modes(self.store, self.NEW), modes, "kept beside the options, and moved with the sheet")

    def test_the_sheets_options_live_beside_its_edits_and_move_with_them(self):
        """Maintainer 2026-10-12: a sheet's mapping template and options are
        the scene's, per sheet, found and re-keyed as its edits are; a sheet
        the scene keeps none for has ``None`` (the user's options seed it)."""
        self.assertIsNone(ManifestEdits.sheet_options(self.store, self.OLD))
        upper = {"object_case": "upper"}
        self.assertTrue(
            ManifestEdits.set_sheet_options(self.store, self.OLD, "default", upper)
        )
        self.assertFalse(
            ManifestEdits.set_sheet_options(self.store, self.OLD, "default", upper),
            "unchanged: nothing written",
        )
        self.assertEqual(
            ManifestEdits.sheet_options(self.store, self.NEW),
            {"template": "default", "values": upper},
            "a moved sheet keeps them",
        )
        edits = ManifestEdits.read(self.store, self.NEW)
        edits.set_step("A02", "hidden", True)
        edits.write(self.store, self.NEW)
        self.assertEqual(list(self.store.manifest_options), [self.NEW])
        self.assertIsNone(ManifestEdits.sheet_options(self.store, "O:/docs/y.csv"))

    def test_a_sheet_read_from_a_url_matches_only_its_own_url(self):
        """Two shared sheets' export links end alike: no file-name match."""
        one = "https://docs.google.com/spreadsheets/d/AAA/export?format=csv"
        two = "https://docs.google.com/spreadsheets/d/BBB/export?format=csv"
        self.store.manifest_edits[one] = ManifestEdits().to_dict()
        self.assertEqual(ManifestEdits.layer_key(self.store, one), one)
        self.assertIsNone(ManifestEdits.layer_key(self.store, two))
        self.assertIsNone(ManifestEdits.layer_key(self.store, "C:/x/export?format=csv"))

    def test_a_save_re_keys_the_layer_and_its_tags_to_the_new_path(self):
        edits = ManifestEdits.read(self.store, self.NEW)
        edits.set_step("A02", "hidden", True)
        self.assertTrue(edits.write(self.store, self.NEW))
        self.assertEqual(list(self.store.manifest_edits), [self.NEW])
        self.assertEqual(self.store.manifest_tags, {self.NEW: {"A01": "tag3"}})
        self.assertEqual(
            ManifestEdits.read(self.store, self.NEW).to_dict(), edits.to_dict()
        )

    def test_an_unchanged_save_writes_nothing_and_an_emptied_layer_drops(self):
        edits = ManifestEdits.read(self.store, self.OLD)
        self.assertFalse(edits.write(self.store, self.OLD))
        edits.clear()
        self.assertTrue(edits.write(self.store, self.OLD))
        self.assertNotIn(self.OLD, self.store.manifest_edits)
        self.assertFalse(ManifestEdits().write(self.store, "O:/docs/y.csv"))


class TestDefaultModes(unittest.TestCase):
    """Bug: the modes a scene that keeps none starts with were the panel's
    alone (header_menu reading the reader's rows), so a build from code keyed
    every behavior a sentence implied while the panel kept them Off, and the
    two built one scene apart.
    Fixed: 2026-11-26 -- ``ManifestEdits.default_modes`` / ``modes_in_force``,
    the one rule every builder reads (maintainer 2026-11-25)."""

    TYPES = ("show", "hide", "highlight", "set_clip")

    @staticmethod
    def _celled(sid, *rows, objects=()):
        step = BuilderStep(sid, "A", "t", "", list(objects))
        step.rows = [dict(row) for row in rows]
        step.celled = True
        return step

    def test_a_cell_rows_word_starts_at_key_with_its_family(self):
        steps = [self._celled("A01", {"cells": True, "word": "show"}, {"cells": True, "word": "use"})]
        self.assertEqual(
            ManifestEdits.default_modes(steps, self.TYPES),
            {"key": ["hide", "show"], "marker": []},
            "show asks for its family; a word no behavior is (use) asks for nothing",
        )

    def test_a_celled_steps_audio_asks_for_its_behaviors_and_a_sentence_for_none(self):
        voice = BuilderObject("A01_Hello", behaviors=["set_clip"], kind="audio")
        sentence = BuilderStep("B01", "B", "t", "Highlight the door", [BuilderObject("door", behaviors=["highlight"])])
        sentence.rows = [{"text": "Highlight the door", "assets": ["door"]}]
        loose = BuilderStep("C01", "C", "t", "", [BuilderObject("C01_Hi", behaviors=["set_clip"], kind="audio")])
        modes = ManifestEdits.default_modes([self._celled("A01", objects=[voice]), sentence], self.TYPES)
        self.assertEqual(modes, {"key": ["set_clip"], "marker": []}, "a sentence's highlight stays Off")
        self.assertEqual(ManifestEdits.default_modes([loose, sentence], self.TYPES)["key"], [], "an uncelled step asks nothing")

    def test_the_users_own_marker_wins_and_their_own_key_is_kept(self):
        steps = [self._celled("A01", {"cells": True, "word": "highlight"}, {"cells": True, "word": "hide"})]
        modes = ManifestEdits.default_modes(steps, self.TYPES, keyed=["set_clip"], marked=["highlight"])
        self.assertEqual(modes, {"key": ["hide", "set_clip", "show"], "marker": ["highlight"]})

    def test_the_scenes_modes_are_in_force_and_none_kept_starts_the_default(self):
        store = ShotStore()
        steps = [self._celled("A01", {"cells": True, "word": "highlight"})]
        default = {"key": ["highlight"], "marker": []}
        self.assertEqual(ManifestEdits.modes_in_force(store, "C:/s/x.csv", steps, self.TYPES), default)
        self.assertEqual(ManifestEdits.modes_in_force(None, "C:/s/x.csv", steps, self.TYPES), default, "no store")
        ManifestEdits.set_behavior_modes(store, "C:/s/x.csv", ["show"], ["set_clip"])
        self.assertEqual(
            ManifestEdits.modes_in_force(store, "C:/s/x.csv", steps, self.TYPES, keyed=["highlight"]),
            {"key": ["show"], "marker": ["set_clip"]},
            "the scene's own, whatever the user's",
        )
        self.assertEqual(ManifestEdits.modes_in_force(store, "", steps, self.TYPES), default, "no sheet: no scene modes")
        self.assertIsNone(ManifestEdits.behavior_modes(ShotStore(), "C:/s/x.csv"), "the default is never stored by itself")


class TestRebuildThroughEdits(unittest.TestCase):
    """What a build does with edited steps: the shot follows the edits, and
    turning them off (the sheet as-is) puts it back."""

    def test_rename_hide_and_move_reach_the_shots(self):
        store = ShotStore()
        mani = ShotManifest(store)
        mani.update(_sheet(), initial_shot_length=50)
        edits = ManifestEdits()
        edits.set_step("A01", "name", "Door_Open")
        edits.set_object("A01", "bolt01", "hidden", True)
        edits.set_object("A01", "door", "step", "A02")
        mani.update(edits.apply(_sheet()), remove_missing=False)
        self.assertEqual(
            [s.name for s in store.sorted_shots()], ["Door_Open", "A02", "B01"]
        )
        self.assertEqual(store.shot_by_name("Door_Open").objects, [])
        self.assertEqual(sorted(store.shot_by_name("A02").objects), ["door", "latch"])
        # The sheet as-is: the same shots, back the way the sheet has them.
        mani.update(_sheet(), remove_missing=False)
        self.assertEqual([s.name for s in store.sorted_shots()], ["A01", "A02", "B01"])
        self.assertEqual(sorted(store.shot_by_name("A01").objects), ["bolt01", "door"])
        self.assertEqual(store.shot_by_name("A02").objects, ["latch"])
        self.assertEqual(len(store.shots), 3)

    def test_an_added_step_builds_its_own_shot(self):
        store = ShotStore()
        mani = ShotManifest(store)
        mani.update(_sheet(), initial_shot_length=50)
        edits = ManifestEdits()
        new = edits.add_step("A02")
        edits.set_step(new, "name", "Inspect")
        edits.set_object("B01", "solenoid", "step", new)
        actions = mani.update(edits.apply(_sheet()), remove_missing=False)
        self.assertEqual(actions[new], "created")
        shot = store.shot_by_name("Inspect")
        self.assertEqual(shot.metadata["step"], new)
        self.assertEqual(shot.objects, ["solenoid"])
        self.assertEqual(store.shot_by_name("B01").objects, [])


class TestSwaps(unittest.TestCase):
    """A swap: the object a placing row happens at, chosen here over the sheet's
    ``where``, kept against what the sheet had then."""

    @staticmethod
    def _steps(where_b=""):
        rows = [
            {"word": "pip", "places": "view", "assets": ["LATCH"], "settings": {}},
            {"word": "travel", "places": "stand", "assets": ["DOOR"], "settings": {"where": where_b} if where_b else {}},
        ]
        return [BuilderStep("A01", "A", "Access", "Open", rows=rows)]

    def test_a_swap_names_the_rows_object_and_the_sheet_is_left_as_it_was(self):
        sheet = self._steps()
        edits = ManifestEdits()
        edits.set_swap("A01", sheet[0].rows[0], "LOC_LATCH")
        out = edits.apply(sheet)
        self.assertEqual(out[0].rows[0]["settings"]["where"], "LOC_LATCH")
        self.assertEqual(out[0].rows[0]["sheet"], {"where": ""}, "what the sheet has, beside it: its own helper")
        self.assertNotIn("where", sheet[0].rows[0]["settings"], "the sheet's rows are never changed")
        self.assertEqual(edits.swap_of("A01", out[0].rows[0]), "LOC_LATCH", "found again from the row it was applied to")
        self.assertEqual((edits.count(), edits.has_edits), (1, True))

        again = ManifestEdits.from_dict(edits.to_dict())
        self.assertEqual(again.swaps, edits.swaps, "kept with the scene")
        self.assertEqual(ManifestEdits.from_dict({"swaps": {"A01": [{"word": "pip"}, "x"]}}).swaps, {}, "a malformed record is dropped")

        with self.assertRaises(ValueError):
            edits.set_swap("A01", out[0].rows[0], " ")
        edits.set_swap("A01", out[0].rows[0], "LOC_OTHER")
        self.assertEqual([r["where"] for r in edits.swaps["A01"]], ["LOC_OTHER"], "a second swap replaces the first")
        self.assertTrue(edits.revert_swap("A01", out[0].rows[0]))
        self.assertEqual((edits.swaps, edits.has_edits), ({}, False))
        self.assertFalse(edits.revert_swap("A01", out[0].rows[0]))

    def test_a_swap_to_the_sheets_own_object_is_no_edit(self):
        sheet = self._steps(where_b="VIEW_SHEET")
        edits = ManifestEdits()
        edits.set_swap("A01", sheet[0].rows[1], "VIEW_SHEET")
        self.assertEqual(edits.swaps, {})

    def test_a_sheet_that_names_another_object_is_followed_and_the_swap_listed(self):
        edits = ManifestEdits()
        edits.set_swap("A01", self._steps()[0].rows[1], "LOC_DOOR")
        self.assertEqual(edits.stale(self._steps()), [])
        later = self._steps(where_b="VIEW_NEW")
        self.assertEqual(edits.apply(later)[0].rows[1]["settings"]["where"], "VIEW_NEW", "the sheet's new object")
        self.assertEqual(edits.stale(later), ["A01 / travel DOOR: the sheet's row now names 'VIEW_NEW', so its swap to 'LOC_DOOR' is not used"])
        gone = [BuilderStep("A01", "A", "Access", "Open", rows=[])]
        self.assertEqual(edits.stale(gone), ["A01 / travel DOOR: no such row"])
        edits.clear()
        self.assertEqual(edits.swaps, {})


if __name__ == "__main__":
    unittest.main()

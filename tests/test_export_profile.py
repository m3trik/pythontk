# !/usr/bin/python
# coding=utf-8
"""ExportProfile -- the Scene Exporter panels' export-button contract, once."""

import contextlib
import logging
import os
import tempfile
import unittest

from pythontk.core_utils.engines.scene_export.export_profile import (
    ExportProfile,
    ExportRun,
)
from pythontk.str_utils._str_utils import StrUtils


TASKS = {
    "export_visible_objects": {
        "widget_type": "ComboBox",
        "add": {"All": "all", "Visible": "visible", "Selected": "selected"},
    },
    "export_data_node": {"widget_type": "QCheckBox", "setChecked": True},
    "convert_textures": {
        "widget_type": "ComboBox",
        "object_name": "texture_output",
        "add": {"OFF": None, "Engine": "engine", "glTF": "gltf"},
    },
    "optimize_textures": {
        "widget_type": "ComboBox",
        "object_name": "texture_optimize",
        "add": {"OFF": None, "Native": True, "2048": 2048, "1024": 1024},
    },
    "ignore_groups": {
        "widget_type": "QLineEdit",
        "value_method": "text",
        "setText": "",
    },
    "smart_bake": {"widget_type": "QCheckBox"},
}
CHECKS = {
    "check_default_materials": {"widget_type": "QCheckBox", "setChecked": True},
    "check_path_length": {
        "widget_type": "SpinBox",
        "value_method": "value",
        "setValue": 240,
    },
    "check-with dash": {"widget_type": "QCheckBox"},
}


class TestNaming(unittest.TestCase):
    def test_widget_key_is_the_object_name_or_the_legal_name(self):
        self.assertEqual(ExportProfile.widget_key("a-b c", {}), "a_b_c")
        self.assertEqual(
            ExportProfile.widget_key("convert_textures", TASKS["convert_textures"]),
            "texture_output",
        )

    def test_the_widget_reads_are_the_panels(self):
        """pythontk knows no Qt: the panel reads its rows (tentacle's
        SceneExporterSlots, through uitk) and hands ``{objectName: value}`` in.
        The reading rule and its widget vocabulary left with it (2026-10-29)."""
        for name in ("read_values", "value_method", "CHECKBOX"):
            self.assertFalse(hasattr(ExportProfile, name), name)


class TestLegacyRegexFold(unittest.TestCase):
    """The retired RegEx field folds into the token system's modifier grammar,
    so ONE regex implementation serves the field and the inline form."""

    def test_an_explicit_delimiter_passes_through(self):
        for spec in ("_bar.*->", "a=>b", "(foo|bar)->baz"):
            with self.subTest(spec=spec):
                self.assertEqual(ExportProfile.fold_legacy_regex(spec), spec)

    def test_the_legacy_pipe_shorthand_becomes_an_arrow(self):
        """`A|B` meant "replace A with B" in the retired field. It cannot stay a
        delimiter -- that is regex alternation -- so it folds."""
        self.assertEqual(ExportProfile.fold_legacy_regex("scene|asset"), "scene->asset")

    def test_a_bare_pattern_deletes_its_match(self):
        self.assertEqual(ExportProfile.fold_legacy_regex("_bar.*"), "_bar.*->")

    def test_blank_is_no_modifier(self):
        for value in (None, "", "   "):
            with self.subTest(value=value):
                self.assertIsNone(ExportProfile.fold_legacy_regex(value))

    def test_the_fold_round_trips_through_the_shared_primitive(self):
        """What the old field did, the new primitive must still do."""
        for regex, expected in (
            ("test_->prod_", "prod_scene"),
            ("scene|asset", "test_asset"),
            ("_scene.*", "test"),
        ):
            with self.subTest(regex=regex):
                spec = ExportProfile.fold_legacy_regex(regex)
                got, error = StrUtils.apply_regex_modifier("test_scene", spec)
                self.assertIsNone(error)
                self.assertEqual(got, expected)


class TestLegacyRegexFoldsIntoThePattern(unittest.TestCase):
    """Retiring the RegEx field must not drop the rule it held: it folds onto
    the name token so the pattern states the whole thing."""

    def test_the_wildcard_carries_the_folded_regex(self):
        self.assertEqual(
            ExportProfile.fold_legacy_naming("WIP_*", name_regex="test_->prod_"),
            "WIP_{scene:test_->prod_}",
        )

    def test_a_retired_token_spelling_still_gets_it(self):
        """A saved `{name}_x` has always had the RegEx applied; the alias is
        deprecated, not broken."""
        self.assertEqual(
            ExportProfile.fold_legacy_naming("{name}_x", name_regex="test_->prod_"),
            "{name:test_->prod_}_x",
        )

    def test_no_regex_leaves_the_pattern_untouched(self):
        for value in (None, "", "   "):
            with self.subTest(value=value):
                self.assertEqual(
                    ExportProfile.fold_legacy_naming("WIP_*", name_regex=value), "WIP_*"
                )

    def test_the_folded_pattern_resolves_to_what_the_field_produced(self):
        """The whole point: same file, whether the rule came from the retired
        field or from an inline modifier."""
        ctx = {"scene": "test_scene", "name": "test_scene"}
        # A saved RegEx field folds first, as both exporters do at their entry.
        from_field = ExportProfile.resolve_output_path(
            ExportProfile.fold_legacy_naming("WIP_*", name_regex="test_->prod_"), ctx
        )
        inline = ExportProfile.resolve_output_path("WIP_{scene:test_->prod_}", ctx)
        self.assertEqual(from_field["stem"], "WIP_prod_scene")
        self.assertEqual(from_field["stem"], inline["stem"])


class TestRunConfig(unittest.TestCase):
    def _values(self, **overrides):
        """An untouched panel's widget values, as ``read_values`` would return them."""
        values = {
            "export_visible_objects": "all",
            "export_data_node": True,
            "texture_output": None,
            "texture_optimize": None,
            "ignore_groups": "",
            "smart_bake": False,
            "check_default_materials": True,
            "check_path_length": 240,
            "check_with_dash": False,
        }
        values.update(overrides)
        return values

    def test_off_entries_are_dropped_and_the_scope_is_lifted_out(self):
        config = ExportProfile.run_config(
            self._values(export_visible_objects="selected"), TASKS, CHECKS
        )
        self.assertEqual(config["export_mode"], "selected")
        self.assertFalse(config["export_visible"])
        self.assertNotIn("export_visible_objects", config["tasks"])
        self.assertNotIn("smart_bake", config["tasks"])
        self.assertTrue(config["tasks"]["export_data_node"])
        self.assertTrue(config["tasks"]["check_default_materials"])
        self.assertEqual(config["tasks"]["check_path_length"], 240)

    def test_the_data_node_row_off_is_said(self):
        """Off is a choice there, not an absence: with the key dropped, as an
        off row's is, a scene with shots (or an All export) shipped the node
        the row leaves out. 2026-12-07"""
        tasks = ExportProfile.run_config(self._values(export_data_node=False), TASKS, CHECKS)["tasks"]
        self.assertIs(tasks["export_data_node"], False)

    def test_an_optimize_choice_sets_the_cap_and_arms_its_check(self):
        config = ExportProfile.run_config(
            self._values(texture_optimize=1024, texture_output="gltf"), TASKS, CHECKS
        )
        tasks = config["tasks"]
        self.assertEqual(tasks["texture_max_size"], 1024)
        self.assertEqual(tasks["optimize_textures"], "gltf")
        self.assertEqual(tasks["check_texture_optimization"], "gltf")
        self.assertEqual(tasks["check_material_compatibility"], "gltf")

    def test_a_native_optimize_choice_arms_the_check_without_a_cap(self):
        tasks = ExportProfile.run_config(
            self._values(texture_optimize=True), TASKS, CHECKS
        )["tasks"]
        self.assertNotIn("texture_max_size", tasks)
        self.assertIs(tasks["optimize_textures"], True)
        self.assertIs(tasks["check_texture_optimization"], True)

    def test_override_drops_every_check_but_the_preconditions(self):
        config = ExportProfile.run_config(
            self._values(texture_optimize=True), TASKS, CHECKS, override_checks=True
        )
        self.assertNotIn("check_default_materials", config["tasks"])
        self.assertNotIn("check_path_length", config["tasks"])
        self.assertNotIn("check_texture_optimization", config["tasks"])
        self.assertTrue(config["tasks"]["export_data_node"])
        for check in ExportProfile.ALWAYS_CHECKS:
            self.assertIs(config["tasks"][check], True)

    def test_the_writability_check_runs_with_no_row(self):
        """A destination held open fails the write whatever the panel says, and
        finding out first costs milliseconds, so no row asks."""
        self.assertIn("check_output_writable", ExportProfile.ALWAYS_CHECKS)
        tasks = ExportProfile.run_config(self._values(), TASKS, CHECKS)["tasks"]
        self.assertIs(tasks["check_output_writable"], True)

    # The fix rows the DCC panels offer, each standing in for its check.
    FIXES = {
        "conform_shape_names": {"widget_type": "QCheckBox"},
        "reassign_duplicate_materials": {"widget_type": "QCheckBox"},
        "flatten_sheared_chains": {"widget_type": "QCheckBox"},
        "snap_keys_to_frame": {"widget_type": "QCheckBox"},
        "tie_all_keyframes": {"widget_type": "QCheckBox"},
    }

    def test_a_fix_arms_the_check_that_verifies_it(self):
        """What the fix could not repair still stops the export."""
        values = dict.fromkeys(self.FIXES, True)
        tasks = ExportProfile.run_config(values, self.FIXES, {})["tasks"]
        for fix in self.FIXES:
            with self.subTest(fix=fix):
                self.assertIs(tasks[ExportProfile.VERIFYING_CHECKS[fix]], True)

    def test_a_fix_left_off_takes_its_concern_with_it(self):
        values = dict.fromkeys(self.FIXES, False)
        tasks = ExportProfile.run_config(values, self.FIXES, {})["tasks"]
        for fix in self.FIXES:
            with self.subTest(fix=fix):
                self.assertNotIn(ExportProfile.VERIFYING_CHECKS[fix], tasks)

    def test_a_panel_still_offering_the_check_keeps_its_say(self):
        """An older DCC package builds the check row too; its unticked box wins."""
        checks = {"check_untied_keyframes": {"widget_type": "QCheckBox"}}
        values = {"tie_all_keyframes": True, "check_untied_keyframes": False}
        tasks = ExportProfile.run_config(values, self.FIXES, checks)["tasks"]
        self.assertTrue(tasks["tie_all_keyframes"])
        self.assertNotIn("check_untied_keyframes", tasks)

    def test_every_verifying_check_is_scheduled_after_its_fix(self):
        for fix, check in ExportProfile.VERIFYING_CHECKS.items():
            with self.subTest(fix=fix):
                self.assertIn(fix, ExportProfile.CHECK_DEPENDENCIES[check])

    def test_ignore_groups_is_wrapped_with_its_match_mode(self):
        tasks = ExportProfile.run_config(
            self._values(ignore_groups="temp*"),
            TASKS,
            CHECKS,
            ignore_groups_case_sensitive=True,
        )["tasks"]
        self.assertEqual(
            tasks["ignore_groups"], {"names": "temp*", "case_sensitive": True}
        )

    def test_a_panels_values_become_the_run(self):
        """What the panel read off its rows -- every row, by objectName -- is
        the run (the reading itself is the panel's)."""
        values = {
            "export_visible_objects": "visible",
            "export_data_node": True,
            "texture_output": None,
            "texture_optimize": 2048,
            "ignore_groups": "temp*",
            "smart_bake": False,
            "check_default_materials": True,
            "check_path_length": 260,
            "check_with_dash": False,
        }
        config = ExportProfile.run_config(values, TASKS, CHECKS)
        self.assertEqual(config["export_mode"], "visible")
        self.assertEqual(config["tasks"]["texture_max_size"], 2048)
        self.assertNotIn("smart_bake", config["tasks"])


class TestOutputPath(unittest.TestCase):
    """The Output Filename rule both Scene Exporter panels resolve through."""

    CONTEXT = {
        "name": "hero",
        "scene": "hero",
        "date": "2026-09-13",
        "time": "10-00-00",
        "user": "u",
    }

    def setUp(self):
        import shutil
        import tempfile

        self.tmp = tempfile.mkdtemp(prefix="export_profile_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def touch(self, name):
        open(os.path.join(self.tmp, name), "w").close()

    def resolve(self, pattern, output_format="fbx", **kwargs):
        return ExportProfile.resolve_output_path(
            pattern, self.CONTEXT, self.tmp, output_format=output_format, **kwargs
        )

    def test_a_counter_takes_the_next_version_among_the_files_the_format_ships(self):
        """A GLB-only export leaves no .fbx behind; FBX + GLB versions as one."""
        self.touch("hero_v002.glb")
        self.touch("hero_v005.fbx")
        glb = self.resolve("*_v{n:03d}", "glb")
        self.assertEqual([os.path.basename(p) for p in glb["paths"]], ["hero_v003.glb"])
        # The export path stays .fbx: a GLB-only run names its temp FBX after it.
        self.assertTrue(glb["path"].endswith("hero_v003.fbx"))
        pair = self.resolve("*_v{n:03d}", "fbx_glb")
        self.assertEqual(
            [os.path.basename(p) for p in pair["paths"]],
            ["hero_v006.fbx", "hero_v006.glb"],
        )
        self.assertEqual(pair["n"], 6)

    def test_a_usd_counter_counts_the_layers_delivered_before_the_package(self):
        """A USD delivery was a bare layer before it was a package: the series
        goes on from the layers a folder still holds."""
        self.touch("hero_v003.usd")
        self.touch("hero_v001.usdz")
        resolved = self.resolve("*_v{n:03d}", "usd")
        self.assertEqual([os.path.basename(p) for p in resolved["paths"]], ["hero_v004.usdz"])

    def test_a_series_holds_what_its_format_ships_then_what_it_shipped_before(self):
        """The files a version series holds, the primary first: what the counter
        finds taken and what a picker naming an export after a file lists."""
        self.assertEqual(ExportProfile.series_extensions("fbx_glb"), (".fbx", ".glb"))
        self.assertEqual(
            ExportProfile.series_extensions("usd"), (".usdz", ".usd", ".usda", ".usdc")
        )
        self.assertEqual(ExportProfile.series_extensions("unknown"), (".fbx",))
        every = ExportProfile.series_extensions()
        for token in ExportProfile.OUTPUT_EXTENSIONS:
            self.assertTrue(set(ExportProfile.series_extensions(token)) <= set(every))
        self.assertEqual(len(every), len(set(every)))

    def test_without_a_counter_nothing_is_scanned_and_the_extension_is_the_format_s(
        self,
    ):
        resolved = self.resolve("asset.fbx", "usd")
        self.assertIsNone(resolved["n"])
        # A USD delivery is one package (``ptk.UsdDelivery``).
        self.assertEqual(os.path.basename(resolved["path"]), "asset.usdz")
        self.assertEqual([os.path.basename(p) for p in resolved["paths"]], ["asset.usdz"])

    def test_a_counter_spec_an_int_cannot_take_numbers_plainly(self):
        resolved = self.resolve("*_v{n:s}")
        self.assertEqual(resolved["stem"], "hero_v1")
        self.assertTrue(resolved["counter_error"])
        levels = [level for level, _ in ExportProfile.naming_report(resolved, {})]
        self.assertIn("error", levels)

    def test_the_removed_version_and_timestamp_inputs_no_longer_fold(self):
        """The Version pattern and Timestamp flag went in 0.19.0: the fold takes
        the RegEx field alone, keyword-only, so a caller still passing either
        is refused by name rather than having it read as a regex."""
        with self.assertRaises(TypeError):
            ExportProfile.fold_legacy_naming("WIP_*", "{stem}_v{n:03d}")
        for retired in ("version_format", "timestamp"):
            with self.subTest(keyword=retired), self.assertRaises(TypeError):
                ExportProfile.fold_legacy_naming("WIP_*", **{retired: True})
        self.assertEqual(ExportProfile.fold_legacy_naming("WIP_*"), "WIP_*")

    def test_the_report_words_each_diagnostic_at_its_level(self):
        resolved = self.resolve("{nope}_a?b_{n}")
        report = ExportProfile.naming_report(resolved, {"name": "", "n": ""})
        self.assertEqual([level for level, _ in report], ["warning"] * 2)
        text = " ".join(message for _, message in report)
        for fragment in ("{nope}", "?"):
            self.assertIn(fragment, text)

    def test_the_version_suffix_strips_what_the_counter_wrote_and_nothing_else(self):
        self.touch("hero_v002.fbx")
        stem = self.resolve("*_v{n:03d}")["stem"]
        strip = ExportProfile.VERSION_SUFFIX_RE.sub
        self.assertEqual((stem, strip("", stem)), ("hero_v003", "hero"))
        self.assertEqual(strip("", "hero_V12"), "hero")
        for kept in ("hero_v003_final", "hero_v", "herov003"):
            with self.subTest(name=kept):
                self.assertEqual(strip("", kept), kept)


class TestCheckRows(unittest.TestCase):
    """Check-row values both exporters read the same way."""

    def test_the_max_texture_size_row_is_megabytes_or_off(self):
        for off in (None, 0, 0.0, "", "OFF", " off ", "abc", -4, float("inf")):
            with self.subTest(value=off):
                self.assertIsNone(ExportProfile.texture_size_limit_bytes(off))
        mib = 1024 * 1024
        self.assertEqual(ExportProfile.texture_size_limit_bytes(16), 16 * mib)
        self.assertEqual(ExportProfile.texture_size_limit_bytes("0.5"), mib // 2)


class TestExportRun(unittest.TestCase):
    """``ExportRun.from_tasks`` -- the per-run modes popped out of the export
    button's dict, once for both DCC exporters. Added: 2026-09-13
    """

    def test_a_version_pattern_is_refused_by_name(self):
        """Removed in 0.19.0 (retired 2026-09-23): a ``tasks["version"]`` is an
        error note -- the run must not proceed -- that names the key and the
        counter replacing it, never a quiet unversioned write; nothing carries
        it any more. A blank one is no request and says nothing."""
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run, remaining, notes = ExportRun.from_tasks(
                {"version": "{stem}_v{n:03d}"}
            )
        self.assertEqual([w for w in caught if w.category is DeprecationWarning], [])
        errors = [message for level, message in notes if level == "error"]
        self.assertEqual(len(errors), 1, notes)
        self.assertIn("tasks['version']", errors[0])
        self.assertIn("*_v{n:03d}", errors[0])
        self.assertNotIn("version", remaining)
        self.assertFalse(hasattr(run, "version_format"))
        self.assertEqual(ExportRun.from_tasks({"version": ""})[2], [])

    def test_the_self_contained_flag_is_removed(self):
        """Retired 2026-10-05 (every FBX embeds its media, so nothing read it)
        and removed once its window closed: a caller still setting it is refused
        by name, and a run that never names it is quiet."""
        import warnings

        with self.assertRaisesRegex(TypeError, "fbx_media_selfcontained"):
            ExportRun(fbx_media_selfcontained=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ExportRun()
        self.assertEqual([w for w in caught if w.category is DeprecationWarning], [])

    #: The tasks every FBX run is armed with, whatever the caller names.
    ARMED = {"apply_declared_takes", "prepare_lods", "name_textures_apart"}

    def test_the_maps_are_named_apart_on_every_run_before_they_are_read(self):
        """A delivered file knows a map by its file name, so two different maps
        of one name need two: in every format, after the last task that writes
        a map, and before the checks that read the paths. Added: 2026-12-07"""
        for fmt in ("fbx", "glb", "fbx_glb", "usd"):
            _run, remaining, _notes = ExportRun.from_tasks({"output_format": fmt})
            self.assertIs(remaining.get("name_textures_apart"), True, fmt)
        order = ExportProfile.TASK_ORDER
        self.assertEqual(order.index("name_textures_apart"), order.index("optimize_textures") + 1)
        self.assertIn("name_textures_apart", ExportProfile.CHECK_DEPENDENCIES["check_valid_paths"])

    def test_every_mode_key_is_popped_and_no_task_is(self):
        tasks = {key: True for key in ExportRun.MODE_KEYS}
        tasks.update({"smart_bake": True, "check_framerate": "ntsc"})
        run, remaining, _notes = ExportRun.from_tasks(tasks)  # "version": refused
        # The tasks a run adds: the take split every FBX write arms, the LOD
        # read and the maps' own names every export makes.
        self.assertEqual(
            set(remaining), {"smart_bake", "check_framerate", *self.ARMED}
        )
        self.assertEqual(remaining["check_framerate"], "ntsc")
        self.assertTrue(run.texture_write_back)
        self.assertTrue(run.animation_write_back)
        self.assertTrue(run.verify_deliverables)
        self.assertTrue(run.drop_rig_apparatus)
        self.assertTrue(run.exclude_audio)

    def test_the_audio_row_is_a_mode_that_excludes_the_audio_record(self):
        """Exclude Audio leaves the ``audio`` record out of every deliverable,
        and so the sounds the FBX's dependency pass embeds from its cues: a
        mode, popped, off for a caller that never names it, its exclusion
        stated once for the publish (``excluded_records``, the snapshot's
        ``ExportContext.excluded``) on every format, and said by no note -- a
        mode that is on says nothing. Added: 2026-11-25"""
        from pythontk.core_utils.engines.scene_export.scene_records import (
            SceneRecords,
        )

        run, _tasks, notes = ExportRun.from_tasks({})
        self.assertFalse(run.exclude_audio)
        self.assertEqual(run.excluded_records, frozenset())
        for output_format in ExportRun.OUTPUT_FORMATS:
            with self.subTest(output_format=output_format):
                run, remaining, notes = ExportRun.from_tasks(
                    {"exclude_audio": True, "output_format": output_format}
                )
                self.assertTrue(run.exclude_audio)
                self.assertEqual(
                    run.excluded_records, frozenset({SceneRecords.AUDIO.key})
                )
                self.assertNotIn("exclude_audio", remaining)
                self.assertEqual(notes, [])

    def test_the_data_node_row_off_is_a_plain_run_that_still_publishes(self):
        """Export Scene Data Node off: no deliverable holds the records, yet
        each is published, since what they state reaches the file's own terms
        (its materials, its takes, its sounds). The lightmaps alone are never
        made: a material whose occlusion the bake holds keeps its map, the
        file carrying no bake. A run that never names the row is as it was.
        2026-12-07"""
        from pythontk.core_utils.engines.scene_export.scene_records import (
            SceneRecords,
        )

        for tasks in ({}, {"export_data_node": True}):
            run, remaining, _notes = ExportRun.from_tasks(tasks)
            self.assertFalse(run.plain)
            self.assertEqual(run.excluded_records, frozenset())
            self.assertEqual("export_data_node" in remaining, bool(tasks))
        for output_format in ExportRun.OUTPUT_FORMATS:
            with self.subTest(output_format=output_format):
                run, remaining, _notes = ExportRun.from_tasks(
                    {"export_data_node": False, "output_format": output_format}
                )
                self.assertTrue(run.plain)
                self.assertIs(remaining["export_data_node"], True)
                self.assertEqual(run.excluded_records, frozenset({SceneRecords.LIGHTMAPS.key}))

    def test_the_rig_helper_row_is_a_mode_of_every_format(self):
        """Exclude Rig Helpers edits the written file, so it is a mode like
        Verify The Written File: popped, and off for a caller that never names
        it (``tasks=`` is exact). Added: 2026-09-19. A USD run holds it too:
        it was inert there, so the USD shipped a rig's controls the same
        scene's FBX does not. 2026-12-06"""
        self.assertFalse(ExportRun.from_tasks({})[0].drop_rig_apparatus)
        run, remaining, notes = ExportRun.from_tasks(
            {"drop_rig_apparatus": True, "output_format": "fbx_glb"}
        )
        self.assertTrue(run.drop_rig_apparatus)
        self.assertEqual(
            (remaining, notes),
            (
                {
                    "apply_declared_takes": True,
                    "prepare_lods": "authored",
                    "name_textures_apart": True,
                },
                [],
            ),
        )
        run, _t, notes = ExportRun.from_tasks(
            {"drop_rig_apparatus": True, "output_format": "usd"}
        )
        self.assertTrue(run.drop_rig_apparatus)
        self.assertEqual(notes, [])

    def test_the_lods_row_is_a_mode_that_arms_prepare_lods(self):
        """The LODs row (As Authored / Most Detailed Only) is a mode: popped,
        As Authored for a caller that never names it, and handed to the one
        task that reads the scene's LOD groups on every export, as the take
        split is armed on every FBX write. Added: 2026-11-10"""
        run, remaining, notes = ExportRun.from_tasks({})
        self.assertEqual(run.lods, "authored")
        self.assertEqual(remaining.get("prepare_lods"), "authored")
        self.assertEqual(notes, [])
        run, remaining, notes = ExportRun.from_tasks({"lods": "lod0"})
        self.assertEqual(run.lods, "lod0")
        self.assertEqual(remaining.get("prepare_lods"), "lod0")
        self.assertNotIn("lods", remaining)
        self.assertEqual(notes, [])
        run, remaining, notes = ExportRun.from_tasks({"lods": "bogus"})
        self.assertEqual((run.lods, remaining.get("prepare_lods")), ("authored", "authored"))
        self.assertEqual([level for level, _ in notes], ["warning"])
        self.assertIn("LODs", notes[0][1])

    def test_the_lods_table_names_each_mode(self):
        """Append-only, persisted by index: As Authored first (the default)."""
        self.assertEqual(
            ExportProfile.LOD_OPTIONS,
            {"As Authored": "authored", "Most Detailed Only": "lod0", "Generate Missing": "generate"},
        )
        self.assertEqual(ExportRun.LOD_MODES, ("authored", "lod0", "generate"))
        self.assertEqual(tuple(ExportProfile.LOD_OPTIONS.values()), ExportRun.LOD_MODES, "the row labels every mode, in order")
        self.assertEqual(
            ExportProfile.LOD_OUTPUT_OPTIONS,
            {"Export Copies (Scene Untouched)": False, "Scene (In Place)": True},
        )

    def test_generate_missing_arms_the_generation_and_its_output_mode(self):
        """Generate Missing (2026-11-10): the LOD read and the generation, which
        runs after the name hygiene; LOD Output says whether the generated
        levels stay in the scene. Scene Untouched for a caller that never says."""
        run, remaining, notes = ExportRun.from_tasks({"lods": "generate"})
        self.assertEqual((run.lods, run.lod_write_back), ("generate", False))
        self.assertEqual(remaining.get("prepare_lods"), "generate")
        self.assertIs(remaining.get("generate_lods"), True)
        run, remaining, _ = ExportRun.from_tasks({"lods": "generate", "lod_write_back": True})
        self.assertTrue(run.lod_write_back)
        self.assertNotIn("lod_write_back", remaining)
        _run, remaining, _ = ExportRun.from_tasks({"lods": "lod0", "generate_lods": True})
        self.assertNotIn("generate_lods", remaining, "only Generate Missing generates")
        order = ExportProfile.TASK_ORDER
        self.assertGreater(order.index("generate_lods"), order.index("conform_shape_names"))
        self.assertIn("generate_lods", ExportProfile.CHECK_DEPENDENCIES["check_duplicate_names"])

    def test_prepare_lods_filters_the_export_set_before_any_check_reads_it(self):
        order = ExportProfile.TASK_ORDER
        # After the name hygiene (its plan holds paths a rename would leave
        # stale), before the generation that reads it. Between them only the
        # orig-shape repair, which renames nothing.
        self.assertEqual(
            order[order.index("conform_shape_names") + 1 : order.index("prepare_lods")],
            ["repair_orig_shapes"],
        )
        self.assertLess(order.index("prepare_lods"), order.index("generate_lods"))
        self.assertIn("prepare_lods", ExportProfile.OBJECT_SET_TASKS)
        self.assertNotIn("check_geometry_lod_suffix", ExportProfile.CHECK_DEPENDENCIES)
        for check in ("check_duplicate_names", "check_hidden_geometry"):
            self.assertIn("prepare_lods", ExportProfile.CHECK_DEPENDENCIES[check])

    def test_the_output_format_and_its_legacy_flag(self):
        self.assertEqual(ExportRun.from_tasks({})[0].output_format, "fbx")
        legacy = ExportRun.from_tasks({"create_glb": True})[0]
        self.assertEqual(legacy.output_format, "fbx_glb")
        self.assertTrue(legacy.create_glb)
        self.assertFalse(legacy.glb_only)
        wins = ExportRun.from_tasks({"create_glb": True, "output_format": "GLB"})[0]
        self.assertTrue(wins.glb_only and wins.create_glb)
        self.assertTrue(ExportRun.from_tasks({"output_format": "usd"})[0].usd)
        run, _tasks, notes = ExportRun.from_tasks({"output_format": "obj"})
        self.assertEqual(run.output_format, "fbx")
        self.assertEqual([level for level, _ in notes], ["warning"])

    def test_the_glb_optimisation_dials(self):
        """Secondary map size, UASTC RDO and the key-reduction bound are modes:
        popped, coerced, None when off -- and every table's OFF is index 0 and
        falsy, so the run config drops it. Added: 2026-09-13"""
        run, remaining, _notes = ExportRun.from_tasks(
            {
                "secondary_max_size": 2048,
                "uastc_rdo": "1.0",
                "glb_key_tolerance": 1e-4,
                "optimize_keys": "extremes",  # the bound rides it (2026-09-14)
                "smart_bake": True,
            }
        )
        self.assertEqual(
            (run.secondary_max_size, run.uastc_rdo, run.glb_key_tolerance),
            (2048, 1.0, 1e-4),
        )
        self.assertEqual(
            set(remaining),
            {"smart_bake", "optimize_keys", *self.ARMED},
        )
        off = ExportRun.from_tasks(
            {"secondary_max_size": 0, "uastc_rdo": None, "glb_key_tolerance": "x"}
        )[0]
        self.assertEqual(
            (off.secondary_max_size, off.uastc_rdo, off.glb_key_tolerance),
            (None, None, None),
        )
        self.assertIsNone(ExportRun().uastc_rdo)
        for name in (
            "SECONDARY_MAX_SIZE_OPTIONS",
            "UASTC_RDO_OPTIONS",
            "GLB_KEY_REDUCTION_OPTIONS",
        ):
            table = getattr(ExportProfile, name)
            self.assertFalse(list(table.values())[0], f"{name}: OFF is index 0, falsy")

    def test_the_key_reduction_rides_optimize_keys(self):
        """Reduce GLB Keys is folded into Optimize Keys (2026-09-14): FBX2glTF
        resamples every frame, so the Maya-side optimization never reaches
        the GLB and the tolerance row is the GLB half of ONE choice. With
        Optimize Keys off the bound is inert and says so."""
        run, _t, notes = ExportRun.from_tasks(
            {"optimize_keys": "extremes", "glb_key_tolerance": 1e-4}
        )
        self.assertEqual(run.glb_key_tolerance, 1e-4)
        self.assertEqual(notes, [])
        for tasks in (
            {"glb_key_tolerance": 1e-4},
            {"optimize_keys": None, "glb_key_tolerance": 1e-4},
        ):
            run, _t, notes = ExportRun.from_tasks(tasks)
            self.assertIsNone(run.glb_key_tolerance, tasks)
            self.assertEqual([lvl for lvl, _ in notes], ["info"], tasks)
            self.assertIn("Optimize Keys", notes[0][1])
        first = list(ExportProfile.GLB_KEY_REDUCTION_OPTIONS)[0]
        self.assertEqual(first, "Keep Every Key")
        self.assertEqual(
            list(ExportProfile.SECONDARY_MAX_SIZE_OPTIONS)[0], "Same As Other Maps"
        )

    def test_a_glb_only_run_skips_the_fbx_key_hygiene(self):
        """With no FBX deliverable the FBX is a temp intermediate the converter
        resamples per frame: Optimize Keys, snap, tie and the two key checks
        change nothing the GLB can see and cost minutes, so they are dropped
        with a note -- Optimize Keys still reaches the GLB as its reduction."""
        hygiene = {
            "optimize_keys": "extremes",
            "snap_keys_to_frame": True,
            "tie_all_keyframes": True,
            "check_floating_point_keys": True,
            "check_untied_keyframes": True,
        }
        run, remaining, notes = ExportRun.from_tasks(
            {
                "output_format": "glb",
                "glb_key_tolerance": 1e-4,
                "smart_bake": True,
                **hygiene,
            }
        )
        self.assertEqual(set(remaining), {"smart_bake", *self.ARMED})
        self.assertEqual(run.glb_key_tolerance, 1e-4, "read before the pop")
        self.assertFalse(run.optimize_keys_level, "SmartBake's own pass rides it")
        self.assertEqual([lvl for lvl, _ in notes], ["info"])
        for key in hygiene:
            self.assertIn(key, notes[0][1])
        self.assertEqual(ExportRun.FBX_KEY_HYGIENE, tuple(hygiene))
        run, remaining, notes = ExportRun.from_tasks(
            {"output_format": "fbx_glb", "glb_key_tolerance": 1e-4, **hygiene}
        )
        self.assertEqual(
            set(remaining),
            set(hygiene) | self.ARMED,
            "the FBX ships: all kept",
        )
        self.assertEqual(run.optimize_keys_level, "extremes")
        self.assertEqual(notes, [])
        _run, remaining, notes = ExportRun.from_tasks(
            {"output_format": "glb", "smart_bake": True}
        )
        self.assertEqual(
            (set(remaining), notes),
            ({"smart_bake", *self.ARMED}, []),
            "nothing to skip, nothing said",
        )

    def test_the_texture_file_type_dial(self):
        known = ExportProfile.texture_file_type_options().values()
        run, _t, notes = ExportRun.from_tasks(
            {"glb_texture_format": ".PNG", "output_format": "glb"}, known
        )
        self.assertEqual(run.texture_file_type, "png")
        self.assertEqual([level for level, _ in notes], ["debug"])
        run = ExportRun.from_tasks(
            {"texture_file_type": "jpg", "glb_texture_format": "png"}, known
        )[0]
        self.assertEqual(run.texture_file_type, "jpg", "the new key wins")
        _run, _t, notes = ExportRun.from_tasks({"texture_file_type": "xyz"}, known)
        self.assertEqual([level for level, _ in notes], ["error"])
        self.assertIn("xyz", notes[0][1])
        ungated = ExportRun.from_tasks({"texture_file_type": "xyz"})[0]
        self.assertEqual(ungated.texture_file_type, "xyz", "no dial, no gate")

    def test_ktx2_needs_a_glb_to_ride_in(self):
        both = ExportRun.from_tasks(
            {
                "texture_file_type": ExportRun.KTX2_WITH_FALLBACK,
                "output_format": "fbx_glb",
            }
        )[0]
        self.assertEqual((both.texture_file_type, both.ktx2_fallback), ("ktx2", True))
        alone = ExportRun.from_tasks(
            {"texture_file_type": "KTX2", "output_format": "glb"}
        )[0]
        self.assertEqual(
            (alone.texture_file_type, alone.ktx2_fallback), ("ktx2", False)
        )
        run, _t, notes = ExportRun.from_tasks(
            {"texture_file_type": ExportRun.KTX2_WITH_FALLBACK, "output_format": "fbx"}
        )
        self.assertIsNone(run.texture_file_type)
        self.assertFalse(run.ktx2_fallback)
        self.assertEqual([level for level, _ in notes], ["info"])

    def test_the_write_back_flags_and_their_legacy_spelling(self):
        self.assertTrue(
            ExportRun.from_tasks({"optimize_textures_write_back": 1})[
                0
            ].texture_write_back
        )
        run, remaining, _n = ExportRun.from_tasks(
            {"texture_write_back": 0, "optimize_textures_write_back": 1}
        )
        self.assertFalse(run.texture_write_back, "the new key wins")
        self.assertNotIn("optimize_textures_write_back", remaining)
        self.assertFalse(ExportRun.from_tasks({})[0].animation_write_back)

    def test_the_texture_pass_modes_read_the_real_tasks(self):
        run, remaining, _n = ExportRun.from_tasks(
            {"optimize_textures": True, "texture_max_size": 2048}
        )
        self.assertTrue(run.optimize_textures)
        self.assertEqual(run.texture_max_size, 2048)
        self.assertIsNone(run.texture_template)
        self.assertIn("optimize_textures", remaining, "a real task is read, not popped")
        self.assertNotIn("texture_max_size", remaining)
        run = ExportRun.from_tasks({"optimize_textures": "glTF 2.0"})[0]
        self.assertEqual(run.texture_template, "glTF 2.0")
        run = ExportRun.from_tasks(
            {"convert_textures": "Engine", "optimize_textures": "glTF 2.0"}
        )[0]
        self.assertEqual(
            run.texture_template, "Engine", "the conversion's template wins"
        )

    def test_the_task_derived_modes_and_a_resumed_subset(self):
        full = {"optimize_keys": "extremes", "convert_to_relative_paths": True}
        run = ExportRun.from_tasks(full)[0]
        self.assertEqual(run.optimize_keys_level, "extremes")
        self.assertTrue(run.relative_paths)
        # A run built from the full dict keeps its modes; only with_tasks
        # re-derives, and an override's resume never calls it.
        self.assertEqual(
            run.with_tasks({"smart_bake": True}).optimize_keys_level, False
        )
        self.assertEqual(run.optimize_keys_level, "extremes")

    def test_every_fbx_write_splits_one_take_per_shot(self):
        """One form (2026-11-05): every run that writes an FBX arms the take
        split -- a caller that names no task included -- and a USD run, which
        writes no take, arms none."""
        for output_format in ("fbx", "fbx_glb", "glb"):
            with self.subTest(output_format):
                run, tasks, notes = ExportRun.from_tasks(
                    {"output_format": output_format}
                )
                self.assertIs(tasks.get("apply_declared_takes"), True)
                self.assertTrue(run.splits_takes)
                self.assertEqual(notes, [])
        run, tasks, notes = ExportRun.from_tasks(
            {"output_format": "usd", "apply_declared_takes": True}
        )
        self.assertNotIn("apply_declared_takes", tasks)
        self.assertFalse(run.splits_takes)
        self.assertFalse(ExportRun().with_tasks({}).splits_takes)

    def test_a_retired_animation_clips_mode_is_ignored_and_said(self):
        """A preset or headless caller still naming a mode (full / shots /
        both, or the boolean a pre-combo preset stored) gets one take per
        shot whatever it names, said once; the retired names answer through
        the moved-names table."""
        import pythontk

        for value in ("full", "shots", "both", False, "everything"):
            with self.subTest(value=value):
                run, tasks, notes = ExportRun.from_tasks(
                    {"apply_declared_takes": value}
                )
                self.assertIs(tasks["apply_declared_takes"], True)
                self.assertTrue(run.splits_takes)
                ((level, message),) = notes
                self.assertEqual(level, "info")
                self.assertIn("the takes the shots hold", message)
        for name in (
            "ExportProfile.ANIMATION_CLIPS_OPTIONS",
            "ExportRun.clip_mode",
            "ExportRun.animation_clips_mode",
            "ExportContext.clip_mode",
            "ExportContext.clip_span",
        ):
            self.assertIn(name, pythontk.MOVED_NAMES)
        self.assertFalse(hasattr(ExportProfile, "ANIMATION_CLIPS_OPTIONS"))
        self.assertFalse(hasattr(ExportRun, "clip_mode"))

    def test_the_run_is_a_frozen_value_object(self):
        run = ExportRun.from_tasks({"output_format": "glb"})[0]
        with self.assertRaises(Exception):
            run.output_format = "fbx"  # type: ignore[misc]
        resolved = run.replace(export_path="C:/out/asset.fbx", versioned=True)
        self.assertEqual(resolved.export_path, "C:/out/asset.fbx")
        self.assertTrue(resolved.versioned and resolved.glb_only)
        self.assertEqual(run.export_path, "", "the original is untouched")


class TestGlbTextureParams(unittest.TestCase):
    """The Scene Exporter's texture rows, resolved to a GLB's texture pass ONCE.

    Both DCC exporters carried a private copy of this resolution, and the WebXR
    preview carried none: it downsized every push to the web ceiling whatever
    the export was set to. One method on the run is what both exporters and the
    preview now call, so the same rows make the same texture pass. Added: 2026-09-21
    """

    KNOWN = ExportProfile.texture_file_type_options().values()

    def _run(self, **tasks):
        return ExportRun.from_tasks({"output_format": "glb", **tasks}, self.KNOWN)[0]

    def test_untouched_rows_keep_every_image_as_it_is(self):
        """Optimize Textures OFF and Texture File Type Original are where the
        rows start, and each means what it says: nothing is resampled, and each
        image keeps the container it has -- a scene's GLB holds PNG and JPEG,
        glTF's own, which every reader opens. Until 2026-09-21 an OFF row took
        the web ceiling (2048 px), and until 2026-12-08 Original re-encoded
        every image to the web container, which an importer without WebP
        cannot read: a resize and a re-encode under rows reading "none"."""
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        self.assertEqual(
            self._run().glb_texture_params(),
            MeshConvert.web_delivery_texture_params(
                image_format=MeshConvert.ORIGINAL_IMAGE_FORMAT, max_size=0
            ),
        )

    def test_each_row_overrides_only_its_own_half(self):
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        typed = self._run(texture_file_type="jpg").glb_texture_params()
        self.assertEqual(typed["image_format"], "JPEG", "an extension, as Pillow's id")
        self.assertEqual(typed["max_size"], 0, "Optimize Textures is still OFF")
        capped = self._run(
            optimize_textures=True, texture_max_size=4096
        ).glb_texture_params()
        self.assertEqual(capped["max_size"], 4096)
        self.assertEqual(
            capped["image_format"],
            MeshConvert.ORIGINAL_IMAGE_FORMAT,
            "a ceiling names no container",
        )
        dials = self._run(secondary_max_size=1024, uastc_rdo=1.0).glb_texture_params()
        self.assertEqual((dials["secondary_max_size"], dials["uastc_rdo"]), (1024, 1.0))

    def test_a_ceiling_only_counts_while_the_pass_is_on(self):
        """OFF keeps every pixel, whatever size the dial last held. With the pass
        on, a row naming no ceiling (a plain Optimize) takes the web policy's,
        and Optimize + Max N caps at N."""
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        for run, expected in (
            (self._run(), 0),
            (self._run(texture_max_size=4096), 0),  # a size with the pass off: inert
            (self._run(optimize_textures=True), MeshConvert.WEB_DELIVERY_MAX_SIZE),
            (self._run(optimize_textures=True, texture_max_size=4096), 4096),
        ):
            with self.subTest(run=run):
                self.assertEqual(run.glb_texture_params()["max_size"], expected)
        # The dial's own ceiling is still readable (the size check's remedy
        # names it); only the texture pass gates it on the pass being on.
        self.assertEqual(self._run(texture_max_size=4096).glb_max_size(), 4096)
        self.assertEqual(self._run(optimize_textures=True).glb_max_size(), 0)

    def test_the_template_budget_reads_the_templates_own_ceiling(self):
        from pythontk.core_utils.engines.textures.map_optimizer import MapOptimizer
        from pythontk.core_utils.engines.textures.output_template import (
            OutputTemplates,
        )

        budgeted = next(
            name
            for name, _description in OutputTemplates.profile_choices()
            if OutputTemplates.budget(name).max_size
        )
        run = self._run(
            optimize_textures=budgeted,
            texture_max_size=MapOptimizer.SIZE_CLAMP_TEMPLATE,
        )
        self.assertEqual(run.glb_max_size(), OutputTemplates.budget(budgeted).max_size)
        self.assertEqual(
            run.glb_texture_params()["max_size"],
            OutputTemplates.budget(budgeted).max_size,
        )

    def test_a_container_a_glb_cannot_carry_leaves_each_image_its_own_and_says_so(self):
        """A scene-side type (TGA, EXR) is the scene's maps', never a GLB's:
        the GLB's images stay as Original leaves them, and the log says so."""
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        log = logging.getLogger("test_glb_texture_params")
        with self.assertLogs(log, level="INFO") as logged:
            params = self._run(texture_file_type="tga").glb_texture_params(logger=log)
        self.assertEqual(params["image_format"], MeshConvert.ORIGINAL_IMAGE_FORMAT)
        self.assertTrue(any("TGA" in line for line in logged.output), logged.output)

    def test_ktx2_with_a_core_readable_twin(self):
        params = self._run(
            texture_file_type=ExportRun.KTX2_WITH_FALLBACK
        ).glb_texture_params()
        self.assertEqual(
            (params["image_format"], params["ktx2_fallback"]), ("KTX2", True)
        )
        alone = self._run(texture_file_type="ktx2").glb_texture_params()
        self.assertEqual(
            (alone["image_format"], alone["ktx2_fallback"]), ("KTX2", False)
        )


class TestGlbOnlyProducer(unittest.TestCase):
    """A producer that makes the GLB and nothing else -- the WebXR preview --
    offers the Scene Exporter's GLB rows (the texture pass) and resolves them
    identically. Added: 2026-09-21
    """

    #: The Scene Exporter panel's GLB rows, as a task table.
    ROWS = {
        "texture_file_type": {
            "widget_type": "ComboBox",
            "add": ExportProfile.texture_file_type_options(),
        },
        "optimize_textures": {
            "widget_type": "ComboBox",
            "object_name": "texture_optimize",
            "add": ExportProfile.optimize_textures_options(),
        },
        "secondary_max_size": {
            "widget_type": "ComboBox",
            "add": ExportProfile.SECONDARY_MAX_SIZE_OPTIONS,
        },
        "uastc_rdo": {
            "widget_type": "ComboBox",
            "add": ExportProfile.UASTC_RDO_OPTIONS,
        },
    }

    def _exported(self, values):
        """What the Scene Exporter's GLB gets from *values*: the export
        button's read (``run_config``), the run's parse, the run's resolution."""
        widget_values = {
            ExportProfile.widget_key(name, spec): values[name]
            for name, spec in self.ROWS.items()
            if name in values
        }
        tasks = ExportProfile.run_config(widget_values, self.ROWS, {})["tasks"]
        tasks["output_format"] = "glb"
        run = ExportRun.from_tasks(
            tasks, ExportProfile.texture_file_type_options().values()
        )[0]
        return run.glb_texture_params(), run.rendering

    def _previewed(self, values):
        run, notes = ExportRun.for_glb(values)
        self.assertNotIn("error", [level for level, _ in notes], notes)
        return run.glb_texture_params(), run.rendering

    def test_every_offered_setting_resolves_as_the_export_does(self):
        """The whole point: the same rows make the same texture pass and publish
        the same lighting recipe (the recipe's own, from both). Every entry the
        preview offers, row by row, against the exporter's own chain. The
        container is named in both: a row left out is each producer's own
        start (:meth:`test_a_glb_made_alone_starts_in_the_web_container`)."""
        options = ExportProfile.glb_options()
        for row, table in options.items():
            for label, value in table.items():
                named = {"texture_file_type": "", row: value}
                with self.subTest(row=row, choice=label):
                    self.assertEqual(self._previewed(named), self._exported(named))
        combined = {
            "texture_file_type": ExportRun.KTX2_WITH_FALLBACK,
            "optimize_textures": 4096,
            "secondary_max_size": 1024,
            "uastc_rdo": 1.0,
        }
        self.assertEqual(self._previewed(combined), self._exported(combined))

    def test_the_rows_are_the_exporters_own_tables(self):
        """Same labels and values, from the same tables, minus what a GLB-only
        producer cannot honor: a container glTF cannot embed (it would only
        ever mean the web default), and the Template Budget entry (its budget
        comes from the export's Texture Template, whose material conversion a
        GLB-only producer does not run)."""
        from pythontk.core_utils.engines.textures.map_optimizer import MapOptimizer
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        options = ExportProfile.glb_options()
        self.assertEqual(list(options), list(ExportProfile.GLB_ROWS))
        types = options["texture_file_type"]
        self.assertEqual(list(types.items())[0], ("Original", ""))
        self.assertIn(ExportRun.KTX2_WITH_FALLBACK, types.values())
        for label, value in types.items():
            if value and value != ExportRun.KTX2_WITH_FALLBACK:
                self.assertIn(value, MeshConvert.GLB_IMAGE_FORMATS, label)
        self.assertNotIn("tga", types.values())
        full = ExportProfile.optimize_textures_options()
        self.assertEqual(
            options["optimize_textures"],
            {k: v for k, v in full.items() if v != MapOptimizer.SIZE_CLAMP_TEMPLATE},
        )
        self.assertEqual(
            options["secondary_max_size"], ExportProfile.SECONDARY_MAX_SIZE_OPTIONS
        )
        self.assertEqual(options["uastc_rdo"], ExportProfile.UASTC_RDO_OPTIONS)
        for row in ExportProfile.GLB_TEXTURE_ROWS:
            self.assertFalse(
                list(options[row].values())[0], f"{row}: index 0 is the off state"
            )

    def test_the_optimize_combo_is_taken_apart_in_one_place(self):
        self.assertEqual(ExportProfile.optimize_textures_tasks(0), {})
        self.assertEqual(ExportProfile.optimize_textures_tasks(None), {})
        self.assertEqual(
            ExportProfile.optimize_textures_tasks(True), {"optimize_textures": True}
        )
        self.assertEqual(
            ExportProfile.optimize_textures_tasks(4096),
            {"optimize_textures": True, "texture_max_size": 4096},
        )
        self.assertEqual(
            ExportProfile.optimize_textures_tasks(1024, "glTF 2.0"),
            {"optimize_textures": "glTF 2.0", "texture_max_size": 1024},
        )

    def test_a_glb_made_alone_starts_in_the_web_container(self):
        """Where a mirroring panel starts each row, and what a row left out
        is: the Scene Exporter's off state, but the container. A GLB made
        alone is a push to a browser, so it starts in the web's container
        (small on the wire); Original, chosen, keeps each image its own, as an
        export's does."""
        from pythontk.core_utils.engines.scene_export.handoff_record import (
            HandoffRecord,
        )
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        web = MeshConvert.WEB_DELIVERY_FORMAT
        defaults = ExportProfile.glb_defaults()
        self.assertEqual(list(defaults), list(ExportProfile.GLB_ROWS))
        self.assertEqual(defaults["texture_file_type"], web.lower())
        self.assertIn(web.lower(), ExportProfile.glb_options()["texture_file_type"].values())
        self.assertFalse(
            any(v for row, v in defaults.items() if row != "texture_file_type"),
            "every other row starts at its off state",
        )
        (untouched, chosen), (absent, none) = (
            self._previewed(defaults),
            self._previewed({}),
        )
        self.assertEqual(untouched, absent)
        self.assertEqual(absent["image_format"], web)
        self.assertEqual(
            HandoffRecord.rendering_policy(chosen),
            HandoffRecord.rendering_policy(none),
        )
        original = self._previewed({"texture_file_type": ""})[0]
        self.assertEqual(original["image_format"], MeshConvert.ORIGINAL_IMAGE_FORMAT)
        self.assertEqual(original, self._exported({})[0])

    def test_an_unknown_row_is_said_rather_than_dropped(self):
        """A misspelt key would otherwise leave the images at the policy with
        nothing saying why the setting did nothing."""
        _run, notes = ExportRun.for_glb({"max_size": 4096})
        self.assertEqual([level for level, _ in notes], ["warning"])
        self.assertIn("max_size", notes[0][1])

    def test_an_unknown_container_is_refused(self):
        _run, notes = ExportRun.for_glb({"texture_file_type": "xyz"})
        self.assertIn("error", [level for level, _ in notes])


class TestBakedReflections(unittest.TestCase):
    """The Baked Reflections row, retired 2026-10-19; its public aliases went
    on 2026-11-26.

    It set how strongly a lightmapped material reflects the viewer's studio.
    Its default, the lighting recipe's own level, was already the right answer
    (each texel's reflection is scaled by its own bake, and a deliverable that
    carries its reflection probe reflects that whole), so no panel offers it:
    the deliverable publishes the recipe unchanged. A saved preset outlives
    the row, so its value is still read. Added: 2026-09-21
    """

    def test_no_row_decides_the_lighting_any_more(self):
        self.assertEqual(ExportProfile.GLB_LIGHTING_ROWS, {})
        self.assertNotIn("baked_reflections", ExportProfile.GLB_ROWS)
        self.assertNotIn("baked_reflections", ExportProfile.glb_options())
        self.assertNotIn("baked_reflections", ExportProfile.glb_defaults())

    def test_a_saved_preset_still_carrying_the_row_loads_into_the_recipe(self):
        """Saved data is published: a preset (or a template) saved while the
        row lived still loads after its aliases went (the maintainer's call,
        2026-11-26). Each value it may hold -- the label the row persisted, or
        the token -- reads as the level it published, said where that differs
        from the recipe's; the run publishes the recipe, and the key never
        reaches the dispatcher. Added: 2026-11-26"""
        from pythontk.core_utils.engines.scene_export.handoff_record import (
            HandoffRecord,
        )

        recipe = HandoffRecord.RENDERING_POLICY["lightmappedMaterials"]
        for stored, level in (
            ("Off (Pure Bake)", 0.0),
            ("Quarter", 0.25),
            ("half", 0.5),
            ("Full", 1.0),
            (0.4, None),  # a hand-edited number: no level the row had
        ):
            with self.subTest(stored=stored):
                notes = ExportProfile.retired_row_notes(
                    {"baked_reflections": stored}, {}, {}
                )
                self.assertEqual(bool(notes), level != recipe["envMapIntensity"])
                run, tasks, parsed = ExportRun.from_tasks({"baked_reflections": stored})
                self.assertEqual(run.rendering, {})
                self.assertEqual(
                    HandoffRecord.rendering_policy(run.rendering),
                    HandoffRecord.RENDERING_POLICY,
                )
                self.assertNotIn("baked_reflections", tasks)
                self.assertEqual([lvl for lvl, _ in parsed], ["info"])
                self.assertIn("Baked Reflections", parsed[0][1])
        _run, _tasks, parsed = ExportRun.from_tasks({})
        self.assertEqual(parsed, [])

    def test_the_rules_that_still_read_the_tables_do_not_warn(self):
        """The retired-row note reads the row's levels for an older preset; a
        notice the caller cannot act on is noise."""
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            notes = ExportProfile.retired_row_notes(
                {"baked_reflections": "Quarter"}, {}, {}
            )
        self.assertEqual([str(w.message) for w in caught], [])
        self.assertIn("Quarter", notes[0][1])


class TestRetiredPresetRows(unittest.TestCase):
    """A preset a released panel saved still names the rows retired
    2026-10-19, and a load skips a key no widget takes -- so a preset that
    asked for one of them would stop getting it with nothing said.
    REGRESSION (2026-10-19): the released default (Snap Keys To Frame off,
    Check For Floating Point Keys on) loaded with the check silently gone, and
    a user preset's Baked Reflections "Quarter" silently shipped Full.
    """

    #: The fix rows a panel offers, as their definitions spell them.
    FIXES = {
        "conform_shape_names": {"widget_type": "QCheckBox", "setText": "Fix Names"},
        "snap_keys_to_frame": {"widget_type": "QCheckBox", "setText": "Snap Keys"},
        "tie_all_keyframes": {"widget_type": "QCheckBox", "setText": "Tie Keys"},
    }

    def notes(self, stored, tasks=None, checks=None):
        return ExportProfile.retired_row_notes(
            stored, self.FIXES if tasks is None else tasks, checks or {}
        )

    def test_a_check_its_fix_leaves_off_is_said_lost(self):
        notes = self.notes(
            {"snap_keys_to_frame": False, "check_floating_point_keys": True}
        )
        self.assertEqual([level for level, _ in notes], ["warning"])
        self.assertIn("Floating Point Keys", notes[0][1])
        self.assertIn("Snap Keys", notes[0][1])

    def test_a_pair_that_agrees_says_nothing(self):
        for on in (True, False):
            with self.subTest(on=on):
                stored = {"tie_all_keyframes": on, "check_untied_keyframes": on}
                self.assertEqual(self.notes(stored), [])

    def test_a_fix_whose_check_was_off_is_now_checked(self):
        notes = self.notes({"tie_all_keyframes": True, "check_untied_keyframes": False})
        self.assertEqual([level for level, _ in notes], ["info"])
        self.assertIn("Untied Keyframes", notes[0][1])

    def test_a_row_the_panel_still_offers_or_never_had_is_not_retired(self):
        stored = {"tie_all_keyframes": False, "check_untied_keyframes": True}
        offered = {"check_untied_keyframes": {"widget_type": "QCheckBox"}}
        self.assertEqual(self.notes(stored, checks=offered), [])
        # blendertk has no Fix Mangled Names: its check was never armed there.
        stored = {"conform_shape_names": False, "check_mangled_names": True}
        self.assertEqual(self.notes(stored, tasks={}), [])

    def test_a_baked_reflections_level_other_than_the_recipes_is_said_dropped(self):
        notes = self.notes({"baked_reflections": "Quarter"})
        self.assertEqual([level for level, _ in notes], ["info"])
        self.assertIn("Quarter", notes[0][1])
        # The recipe's own level (Full) is what ships anyway: nothing to say.
        self.assertEqual(self.notes({"baked_reflections": "Full"}), [])
        self.assertEqual(self.notes({"baked_reflections": "full"}), [])

    def test_a_writability_check_turned_off_is_said_to_run(self):
        notes = self.notes({"check_output_writable": False})
        self.assertEqual([level for level, _ in notes], ["info"])
        self.assertEqual(self.notes({"check_output_writable": True}), [])

    def test_a_current_preset_says_nothing(self):
        self.assertEqual(self.notes({}), [])
        self.assertEqual(self.notes({"tie_all_keyframes": True}), [])

    def test_the_retired_keys_are_the_rows_the_notes_speak_for(self):
        """What a panel's saved state drops once said (2026-10-19): a check
        whose fix the panel offers and whose own row it does not, the Baked
        Reflections row, the Animation Clips row (2026-11-05) and the
        writability check -- each only while the panel does not build it."""
        self.assertEqual(
            ExportProfile.retired_row_keys(self.FIXES, {}),
            (
                "check_mangled_names",
                "check_floating_point_keys",
                "check_untied_keyframes",
                "baked_reflections",
                "animation_clips",
                "check_geometry_lod_suffix",
                "set_linear_unit",
                "check_output_writable",
            ),
        )
        offered = {
            "check_untied_keyframes": {},
            "check_output_writable": {},
            "check_geometry_lod_suffix": {},
        }
        self.assertEqual(
            ExportProfile.retired_row_keys(
                {
                    **self.FIXES,
                    "baked_reflections": {},
                    "apply_declared_takes": {},
                    "set_linear_unit": {},
                },
                offered,
            ),
            ("check_mangled_names", "check_floating_point_keys"),
        )

    def test_a_saved_units_row_is_said_once_where_the_panel_has_none(self):
        """A host's Units row that changed nothing delivered is retired there
        (2026-12-09: the delivery is the same size in any working unit). A
        preset that chose a unit is told the export now runs in the scene's
        own; one at OFF asked for that already; a panel that still builds the
        row, literal there, says nothing. Its key is dropped either way."""
        ((level, message),) = ExportProfile.retired_row_notes(
            {"set_linear_unit": 3}, self.FIXES, {}
        )
        self.assertEqual(level, "info")
        self.assertIn("Units", message)
        for off in (0, None, "", "OFF", False):
            with self.subTest(off=off):
                self.assertEqual(
                    ExportProfile.retired_row_notes(
                        {"set_linear_unit": off}, self.FIXES, {}
                    ),
                    [],
                )
        offered = {**self.FIXES, "set_linear_unit": {"widget_type": "ComboBox"}}
        self.assertEqual(
            ExportProfile.retired_row_notes({"set_linear_unit": 3}, offered, {}), []
        )
        self.assertIn("set_linear_unit", ExportProfile.retired_row_keys(self.FIXES, {}))
        self.assertNotIn("set_linear_unit", ExportProfile.retired_row_keys(offered, {}))

    def test_a_saved_lod_suffix_check_turned_off_is_said_once(self):
        """The Check Geometry LOD Suffix row retired 2026-11-10: every export
        reads the LOD groups now (``prepare_lods``), so a preset turning the
        row off is told it no longer can; one leaving it on asks for what
        every export does, and nothing is said."""
        ((level, message),) = ExportProfile.retired_row_notes(
            {"check_geometry_lod_suffix": False}, self.FIXES, {}
        )
        self.assertEqual(level, "info")
        self.assertIn("Check Geometry LOD Suffix", message)
        self.assertIn("LODs row", message)
        self.assertEqual(
            ExportProfile.retired_row_notes({"check_geometry_lod_suffix": True}, self.FIXES, {}),
            [],
        )
        self.assertEqual(
            ExportProfile.retired_row_notes(
                {"check_geometry_lod_suffix": False},
                self.FIXES,
                {"check_geometry_lod_suffix": {}},
            ),
            [],
            "a panel still building the row says nothing",
        )

    def test_a_saved_animation_clips_mode_is_said_once_and_ignored(self):
        """A preset or panel state an earlier panel saved carries the retired
        Animation Clips row: it loads with the key ignored, and the load says
        what it no longer does -- nothing while the panel still builds it."""
        notes = ExportProfile.retired_row_notes(
            {"animation_clips": "Shots + Full Sequence"}, self.FIXES, {}
        )
        ((level, message),) = notes
        self.assertEqual(level, "info")
        self.assertIn("Animation Clips to Shots + Full Sequence", message)
        self.assertIn("the takes the shots hold", message)
        self.assertEqual(
            ExportProfile.retired_row_notes(
                {"animation_clips": "Shots Only"},
                {**self.FIXES, "apply_declared_takes": {}},
                {},
            ),
            [],
        )


class TestRunTables(unittest.TestCase):
    """The shared task order / check map, scoped to what a manager implements.
    Added: 2026-09-13
    """

    class _Partial:
        """A manager missing three tasks and two checks of the canonical set."""

        def set_linear_unit(self):
            pass

        def ignore_groups(self):
            pass

        def smart_bake(self):
            pass

        def optimize_keys(self):
            pass

        def check_framerate(self):
            pass

        def check_root_default_transforms(self):
            pass

        def check_untied_keyframes(self):
            pass

        check_definitions = {}  # a property in the real managers: not a check

    def test_scoped_tables_keep_the_canonical_order_minus_the_absent(self):
        manager = ExportProfile.scoped_tables(type("M", (self._Partial,), {}))
        self.assertEqual(
            manager.TASK_ORDER,
            ["set_linear_unit", "ignore_groups", "smart_bake", "optimize_keys"],
        )
        self.assertEqual(
            manager.CHECK_DEPENDENCIES,
            {
                "check_framerate": ("ignore_groups", "smart_bake"),
                "check_root_default_transforms": ("set_linear_unit", "ignore_groups"),
                "check_untied_keyframes": (
                    "ignore_groups",
                    "smart_bake",
                    "optimize_keys",
                ),
            },
        )

    def test_unimplemented_names_the_gap_in_table_order(self):
        gaps = ExportProfile.unimplemented(self._Partial)
        self.assertEqual(
            gaps["tasks"][:5],
            [
                "set_workspace",
                "exclude_hdr",
                "conform_shape_names",
                "repair_orig_shapes",
                "prepare_lods",
            ],
        )
        self.assertNotIn("smart_bake", gaps["tasks"])
        self.assertIn("check_output_writable", gaps["checks"])
        self.assertNotIn("check_framerate", gaps["checks"])

    def test_every_dependency_names_a_task_in_the_order(self):
        known = set(ExportProfile.TASK_ORDER)
        for check, tasks in ExportProfile.CHECK_DEPENDENCIES.items():
            self.assertTrue(check.startswith("check_"), check)
            self.assertFalse(set(tasks) - known, (check, set(tasks) - known))

    def test_the_combo_tables_keep_their_index_contracts(self):
        optimize = list(ExportProfile.optimize_textures_options().items())
        self.assertEqual(optimize[0], ("OFF", 0))
        self.assertEqual(optimize[-1][0], "Optimize + Template Budget")
        types = list(ExportProfile.texture_file_type_options().items())
        self.assertEqual(types[0][0], "Original")
        self.assertFalse(types[0][1])
        self.assertEqual(types[-1][1], ExportRun.KTX2_WITH_FALLBACK)
        rates = list(ExportProfile.frame_rate_options().items())
        self.assertEqual(rates[0], ("OFF", None))
        self.assertTrue(all("fps" in label for label, _ in rates[1:]), rates)
        self.assertEqual(list(ExportProfile.BAKE_RANGE_OPTIONS.values())[0], None)


class TestExportScenesWrite(unittest.TestCase):
    """Export Scene's write, the same in both hosts."""

    class _Host:
        SCENE_WRITERS = {"fbx": "_fbx", "obj": "_obj"}

        def __init__(self):
            self.done, self.resting = [], False

        @contextlib.contextmanager
        def at_rest(self):
            self.resting = True
            try:
                yield
            finally:
                self.resting = False

        def _fbx(self, path, options, progress):
            progress(text="writing")
            self.done.append(("fbx", os.path.isdir(os.path.dirname(path)), self.resting))

        def _obj(self, path, options, progress):
            self.done.append(("obj", os.path.isdir(os.path.dirname(path)), self.resting))

    def _write(self, host, file_format, animated=True):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "new", f"a.{file_format}")
            options = {"include_animation": animated}
            self.assertEqual(
                ExportProfile.write_scene(host, path, file_format, options, at_rest=host.at_rest), path
            )

    def test_a_format_that_carries_animation_is_written_at_rest(self):
        host = self._Host()
        self._write(host, "fbx")
        self._write(host, "fbx", animated=False)
        self._write(host, "obj")
        self.assertEqual(host.done, [("fbx", True, True), ("fbx", True, False), ("obj", True, False)])
        self.assertFalse(host.resting)

    def test_a_format_the_host_does_not_write_is_refused_before_a_folder_is_made(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "new", "a.stl")
            with self.assertRaisesRegex(ValueError, "Unknown export format 'stl'.*fbx.*obj"):
                ExportProfile.write_scene(self._Host(), path, "stl", {}, at_rest=contextlib.nullcontext)
            self.assertEqual(os.listdir(root), [])


if __name__ == "__main__":
    unittest.main()

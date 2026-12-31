# !/usr/bin/python
# coding=utf-8
"""ExportRows -- the Scene Exporter panels' rows, declared once for every host."""

import unittest
from unittest import mock

import pythontk as ptk


class _Case(unittest.TestCase):
    TABLES = {"_task_rows": ptk.ExportRows.tasks, "_check_rows": ptk.ExportRows.checks}

    @staticmethod
    def _part(shared, own=None):
        """A host's part that fits: words for each row of *shared* that has none, and its *own* rows."""
        rows = getattr(ptk.ExportRows, shared)()
        return {
            name: f"{name}: this host"
            for name, spec in rows.items()
            if not spec["setToolTip"]
        }, own or {}

    def _table(self, shared, own=None):
        return self.TABLES[shared](*self._part(shared, own))


class TheTable(_Case):
    """What every host's panel shows alike, and what a person's saved settings read back."""

    #: What decides how a saved value is read: a panel's state and a preset store each row under its
    #: objectName, a combo by the index of its choice or (``restore_by``) by its text, any other by
    #: what ``value_method`` reads. ``{row: (objectName, widget, those fields and its default)}``.
    #: What changes here changes what a saved export does.
    SAVED = {
        "export_visible_objects": (
            "export_visible_objects",
            "ComboBox",
            {"value_method": "currentData"},
        ),
        "export_data_node": ("export_data_node", "QCheckBox", {"setChecked": True}),
        "exclude_hdr": ("exclude_hdr", "QCheckBox", {"setChecked": True}),
        "drop_rig_apparatus": ("drop_rig_apparatus", "QCheckBox", {"setChecked": True}),
        "exclude_audio": ("exclude_audio", "QCheckBox", {"setChecked": False}),
        "lods": ("lods", "ComboBox", {}),
        "lod_write_back": ("lod_write_back", "ComboBox", {}),
        "reassign_duplicate_materials": (
            "reassign_duplicate_materials",
            "QCheckBox",
            {"setChecked": True},
        ),
        "convert_to_relative_paths": (
            "convert_to_relative_paths",
            "QCheckBox",
            {"setChecked": True},
        ),
        "resolve_invalid_texture_paths": (
            "resolve_invalid_texture_paths",
            "QCheckBox",
            {"setChecked": True},
        ),
        "texture_write_back": ("texture_write_back", "ComboBox", {}),
        "convert_textures": ("cmb005", "ComboBox", {}),
        "optimize_textures": ("texture_optimize", "ComboBox", {"restore_by": "text"}),
        "texture_file_type": ("texture_file_type", "ComboBox", {"restore_by": "text"}),
        "secondary_max_size": (
            "secondary_max_size",
            "ComboBox",
            {"restore_by": "text"},
        ),
        "uastc_rdo": ("uastc_rdo", "ComboBox", {"restore_by": "text"}),
        "animation_write_back": ("animation_write_back", "ComboBox", {}),
        "smart_bake": ("smart_bake", "QCheckBox", {"setChecked": True}),
        "optimize_keys": ("optimize_level", "ComboBox", {"setCurrentIndex": 2}),
        "glb_key_tolerance": (
            "glb_key_tolerance",
            "ComboBox",
            {"restore_by": "text", "setCurrentIndex": 2},
        ),
        "tie_all_keyframes": ("tie_all_keyframes", "QCheckBox", {"setChecked": True}),
        "snap_keys_to_frame": ("snap_keys_to_frame", "QCheckBox", {"setChecked": True}),
        "set_bake_animation_range": ("bake_range", "ComboBox", {"setCurrentIndex": 1}),
        "ignore_groups": (
            "ignore_groups",
            "QLineEdit",
            {"setText": "temp", "value_method": "text"},
        ),
        "check_referenced_objects": (
            "check_referenced_objects",
            "QCheckBox",
            {"setChecked": True},
        ),
        "check_duplicate_names": (
            "check_duplicate_names",
            "ComboBox",
            {"setCurrentIndex": 1},
        ),
        "check_root_default_transforms": (
            "check_root_default_transforms",
            "QCheckBox",
            {"setChecked": True},
        ),
        "check_hierarchy_vs_existing_fbx": (
            "check_hierarchy_vs_existing_fbx",
            "ComboBox",
            {},
        ),
        "check_hidden_geometry": (
            "check_hidden_geometry",
            "QCheckBox",
            {"setChecked": True},
        ),
        "check_overlapping_duplicate_mesh": (
            "check_overlapping_duplicate_mesh",
            "QCheckBox",
            {"setChecked": True},
        ),
        "check_objects_below_floor": (
            "floor_depth",
            "SpinBox",
            {"setValue": 0.5, "value_method": "value"},
        ),
        "check_path_length": (
            "check_path_length",
            "SpinBox",
            {"setValue": ptk.FileUtils.path_length_limit(), "value_method": "value"},
        ),
        "check_valid_paths": ("check_valid_paths", "QCheckBox", {"setChecked": True}),
        "check_texture_file_size": (
            "check_texture_file_size",
            "SpinBox",
            {"setValue": 16, "value_method": "value"},
        ),
        "check_framerate": ("check_framerate", "ComboBox", {}),
    }
    #: The fields of a row that :attr:`SAVED` holds (a check box's ``setText`` is its label).
    READ = (
        "restore_by",
        "value_method",
        "setChecked",
        "setCurrentIndex",
        "setValue",
        "setText",
    )
    #: What each choice of a combo saved by its index stands for, in the order the index counts.
    BY_INDEX = {
        "export_visible_objects": ["all", "visible", "selected"],
        "lods": ["authored", "lod0", "generate"],
        "lod_write_back": [False, True],
        "texture_write_back": [False, True],
        "animation_write_back": [False, True],
        "optimize_keys": [None, "static", "flat", "simplify", "extremes"],
        "set_bake_animation_range": [None, "auto", "keys", "scene"],
        "check_duplicate_names": [None, "locators", "joints", "connected", "all"],
        "check_hierarchy_vs_existing_fbx": [None, "strict", "additions"],
        "check_framerate": [
            None,
            "game",
            "film",
            "pal",
            "ntsc",
            "show",
            "palf",
            "ntscf",
        ]
        + ["23.976fps", "29.97fps", "47.952fps", "59.94fps", "44100fps", "48000fps"],
    }
    #: What each choice of a combo saved by its text stands for. The first is where it opens.
    BY_TEXT = {
        "optimize_textures": {
            "OFF": 0,
            "Optimize": True,
            **{
                f"Optimize + Max {size}": size for size in (512, 1024, 2048, 4096, 8192)
            },
            "Optimize + Template Budget": ptk.MapOptimizer.SIZE_CLAMP_TEMPLATE,
        },
        "texture_file_type": {
            "Original": "",
            **{
                name: name.lower()
                for name in (
                    "PNG",
                    "JPG",
                    "JPEG",
                    "WEBP",
                    "BMP",
                    "TGA",
                    "TIFF",
                    "GIF",
                    "DDS",
                )
            },
            "EXR": "exr",
            "HDR": "hdr",
            "KTX2": "ktx2",
            "KTX2 + PNG/JPEG": ptk.ExportRun.KTX2_WITH_FALLBACK,
        },
        "secondary_max_size": {
            "Same As Other Maps": 0,
            "Max 512": 512,
            "Max 1024": 1024,
            "Max 2048": 2048,
        },
        "uastc_rdo": {
            "OFF": 0,
            "Light (lambda 0.5)": 0.5,
            "Standard (lambda 1)": 1.0,
            "Strong (lambda 2)": 2.0,
        },
        "glb_key_tolerance": {
            "Keep Every Key": 0,
            "Within 1e-6 (near-exact)": 1e-6,
            "Within 1e-4 (0.1 mm)": 1e-4,
            "Within 1e-3 (1 mm)": 1e-3,
        },
    }

    def setUp(self):
        self.rows = {
            name: spec
            for shared in self.TABLES
            for name, spec in self._table(shared).items()
        }

    def test_each_row_keeps_its_place_its_key_and_how_it_is_read(self):
        self.assertEqual(list(self.rows), list(self.SAVED))
        for name, (key, widget, read) in self.SAVED.items():
            with self.subTest(row=name):
                spec = self.rows[name]
                self.assertEqual(ptk.ExportProfile.widget_key(name, spec), key)
                self.assertEqual(spec["widget_type"], widget)
                label = "setText" if widget == "QCheckBox" else "set_row_label"
                self.assertEqual(
                    {f: spec[f] for f in self.READ if f in spec and f != label}, read
                )

    def test_each_combo_keeps_what_its_saved_choices_stand_for(self):
        combos = {name for name, spec in self.rows.items() if "add" in spec}
        self.assertEqual({*self.BY_INDEX, *self.BY_TEXT}, combos)
        self.assertEqual(
            set(self.BY_TEXT),
            {name for name in combos if self.rows[name].get("restore_by") == "text"},
        )
        for name, choices in self.BY_INDEX.items():
            with self.subTest(row=name):
                self.assertEqual(list(self.rows[name]["add"].values()), choices)
        for name, choices in self.BY_TEXT.items():
            with self.subTest(row=name):
                offered = self.rows[name]["add"]
                self.assertEqual({text: offered.get(text) for text in choices}, choices)
                self.assertEqual(next(iter(offered)), next(iter(choices)))

    def test_a_row_says_its_name_and_where_it_shows(self):
        for name, spec in self.rows.items():
            with self.subTest(row=name):
                label = (
                    "setText" if spec["widget_type"] == "QCheckBox" else "set_row_label"
                )
                self.assertTrue(spec.get(label))
                self.assertNotEqual(
                    bool(spec.get("group")), spec.get("panel") == "settings"
                )

    def test_a_default_comes_after_what_would_reset_it(self):
        """The panel applies a row's fields in order: filling a combo lands on its first choice, and a
        spin box holds a value to the limits it has."""
        for name, spec in self.rows.items():
            fields = list(spec)
            for default, before in (
                ("setCurrentIndex", "add"),
                ("setValue", "set_limits"),
            ):
                if default in spec:
                    with self.subTest(row=name):
                        self.assertLess(fields.index(before), fields.index(default))

    def test_the_rows_a_glb_preview_shares_carry_its_labels(self):
        for name, label in ptk.ExportProfile.GLB_ROWS.items():
            with self.subTest(row=name):
                self.assertEqual(self.rows[name]["set_row_label"], label)

    def test_each_table_is_the_callers_to_change(self):
        for shared in self.TABLES:
            for name, spec in self._table(shared).items():
                spec["setEnabled"] = False
                for field in ("add", "setCustomDisplayValues"):
                    if field in spec:
                        spec[field]["mine"] = "mine"
            for name, spec in self._table(shared).items():
                with self.subTest(row=name):
                    self.assertNotIn("setEnabled", spec)
                    self.assertNotIn("mine", spec.get("add", {}))
                    self.assertNotIn("mine", spec.get("setCustomDisplayValues", {}))


class AHostsPart(_Case):
    """A host gives its words and its own rows, and each lands where it says."""

    def test_its_words_land_on_the_rows_it_names(self):
        for shared, table in self.TABLES.items():
            words, _own = self._part(shared)
            self.assertTrue(words)
            for name, spec in table(words).items():
                with self.subTest(row=name):
                    self.assertTrue(spec["setToolTip"])
                    self.assertEqual(
                        spec["setToolTip"], words.get(name, spec["setToolTip"])
                    )

    def test_it_may_say_a_shared_tooltip_in_its_own_words(self):
        words, _own = self._part("_task_rows")
        words["uastc_rdo"] = "said here"
        self.assertEqual(
            ptk.ExportRows.tasks(words)["uastc_rdo"]["setToolTip"], "said here"
        )

    def test_its_own_rows_stand_where_they_say(self):
        first = {
            "widget_type": "QCheckBox",
            "after": "check_objects_below_floor",
            "setText": "First",
        }
        given = dict(first)
        rows = self._table(
            "_check_rows",
            {
                "check_first": first,
                "check_second": {"after": "check_first", "setText": "Second"},
            },
        )
        names = list(rows)
        start = names.index("check_objects_below_floor")
        self.assertEqual(
            names[start + 1 : start + 4],
            ["check_first", "check_second", "check_path_length"],
        )
        self.assertEqual(
            rows["check_first"], {"widget_type": "QCheckBox", "setText": "First"}
        )
        self.assertEqual(first, given)


class ALaterTable(_Case):
    """A host is released apart from pythontk. Whatever a later table did to the shared rows, the host's
    panel still opens, and :meth:`ExportRows.mismatches` is what tells a developer of it."""

    #: The part a released host gives: two rows of its own, one behind the other.
    OWN = {
        "mine": {"after": "lods", "setText": "Mine", "setToolTip": "mine"},
        "mine_too": {"after": "mine", "setText": "Mine Too", "setToolTip": "mine too"},
    }

    def setUp(self):
        self.tasks = self._part("_task_rows", self.OWN)
        self.checks = self._part("_check_rows")
        self.before = ptk.ExportRows.tasks(*self.tasks)
        self.assertEqual(self._mismatches(), [])

    def _mismatches(self):
        return ptk.ExportRows.mismatches(self.tasks, self.checks)

    def _change(self, change):
        """The shared task rows as *change* leaves them, from here to the test's end."""
        rows = ptk.ExportRows._task_rows()
        change(rows)
        patcher = mock.patch.object(
            ptk.ExportRows,
            "_task_rows",
            staticmethod(lambda: {n: dict(s) for n, s in rows.items()}),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _assert_told(self, *said):
        """The mismatches are one line for each of *said*, which holds each word of it."""
        found = self._mismatches()
        self.assertEqual(len(found), len(said), found)
        for line, words in zip(found, said):
            for word in words:
                self.assertIn(word, line)

    def test_a_row_it_has_words_for_is_gone(self):
        self._change(lambda rows: rows.pop("smart_bake"))
        rows = ptk.ExportRows.tasks(*self.tasks)
        del self.before["smart_bake"]
        self.assertEqual(rows, self.before)
        self.assertEqual(list(rows), list(self.before))
        self._assert_told(["smart_bake", "words"])

    def test_a_row_of_its_own_is_shared_now(self):
        self._change(
            lambda rows: rows.update(
                mine={"setText": "Shared", "setToolTip": "shared", "setChecked": True}
            )
        )
        rows = ptk.ExportRows.tasks(*self.tasks)
        self.assertEqual(rows, self.before)
        self.assertEqual(list(rows), list(self.before))
        self._assert_told(["mine", "own"])

    def test_the_row_its_own_stands_behind_is_gone(self):
        self._change(lambda rows: rows.pop("lods"))
        rows = ptk.ExportRows.tasks(*self.tasks)
        self.assertEqual(list(rows)[-2:], ["mine", "mine_too"])
        self.assertEqual(rows["mine"], self.before["mine"])
        self._assert_told(["lods", "words"], ["mine", "lods"])

    def test_a_tooltip_is_left_to_the_hosts(self):
        self._change(lambda rows: rows["uastc_rdo"].update(setToolTip=""))
        rows = ptk.ExportRows.tasks(*self.tasks)
        self.assertEqual(rows["uastc_rdo"]["setToolTip"], "")
        self.assertEqual(list(rows), list(self.before))
        self._assert_told(["uastc_rdo", "words"])

    def test_the_checks_are_held_to_theirs(self):
        words, own = self.checks
        self.checks = ({**words, "check_misspelled": "words"}, own)
        self._assert_told(["check_misspelled", "words"])
        self.assertNotIn("check_misspelled", ptk.ExportRows.checks(*self.checks))


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""File conversions as data (``file_utils/file_conversions.py``): tables of formats and steps joined into one
planner, those an installed package declares among them (``FileConversions.GROUP``), and the table an importer of
another application's scenes states of itself (``ForeignSceneImport.file_conversions``).

``MeshConvert``'s own table, and chains of its steps, are ``test_mesh_convert_routes``'s. Added: 2026-12-22
"""

import os
import unittest
from unittest import mock

import pythontk as ptk
from pythontk.core_utils.package_manager import PackageManager


def _table(source="here", target="there", method="here_to_there", run=None, **step):
    return ptk.ConversionTable(
        {source: ptk.FileFormat(source.title(), (f".{source}",)), target: ptk.FileFormat(target.title(), (f".{target}",))},
        (ptk.ConversionStep(source, target, method, run=run or (lambda src, dst=None, **_: src), **step),),
    )


class _Point:
    """An entry point: a name, and what loading it gives."""

    def __init__(self, name, target, value=None):
        self.name, self.value, self._target = name, value or f"{name}:table", target

    def load(self):
        if isinstance(self._target, Exception):
            raise self._target
        return self._target


def _installed(*points):
    return mock.patch.object(PackageManager, "entry_points", side_effect=lambda group: list(points) if group == ptk.FileConversions.GROUP else [])


class TestJoiningTables(unittest.TestCase):
    def test_a_tables_formats_and_steps_follow_the_ones_before_it(self):
        both = ptk.FileConversions(_table("a", "b", "a_to_b"), _table("c", "d", "c_to_d"))
        self.assertEqual((both.sources(), both.targets()), (("a", "c"), ("b", "d")))
        self.assertEqual(both.targets("c"), ("d",))
        self.assertEqual(both.formats["c"].label, "C")

    def test_a_format_two_tables_know_reads_both_their_extensions(self):
        one = ptk.ConversionTable({"s": ptk.FileFormat("S", (".s",)), "t": ptk.FileFormat("T", (".t",))}, ())
        two = _table("s", "t", "s_to_t")._replace(formats={"s": ptk.FileFormat("Other", (".s", ".sb")), "t": ptk.FileFormat("T", (".t",))})
        joined = ptk.FileConversions(one, two)
        self.assertEqual(joined.formats["s"], ptk.FileFormat("S", (".s", ".sb")))
        self.assertEqual(joined.format_of("x.SB"), "s")

    def test_an_extension_is_read_in_any_case_and_by_one_format(self):
        """One another format has goes to that one; a format left with none is no format, so its steps go too."""
        loud = _table("a", "b", "a_to_b")._replace(formats={"a": ptk.FileFormat("A", (".A",)), "b": ptk.FileFormat("B", (".b",))})
        taken = _table("other", "c", "other_to_c")._replace(formats={"other": ptk.FileFormat("Other", (".a",)), "c": ptk.FileFormat("C", (".c",))})
        with self.assertLogs(ptk.FileConversions.logger, "WARNING") as said:
            joined = ptk.FileConversions(loud, taken)
        self.assertEqual((joined.format_of("x.a"), joined.sources()), ("a", ("a",)))
        self.assertIn(".a", said.output[0])

    def test_steps_of_two_tables_chain(self):
        chain = ptk.FileConversions(_table("a", "b", "a_to_b"), _table("b", "c", "b_to_c")).route("a", "c")
        self.assertEqual([step.method for step in chain], ["a_to_b", "b_to_c"])

    def test_a_conversion_already_made_is_not_replaced(self):
        first, second = _table(method="mine"), _table(method="theirs")
        with self.assertLogs(ptk.FileConversions.logger, "WARNING") as said:
            joined = ptk.FileConversions(first, second)
        self.assertEqual([step.method for step in joined.steps], ["mine"])
        self.assertIn("theirs", said.output[0])

    def test_a_step_under_a_taken_name_or_of_an_unknown_format_is_left_out(self):
        clash = _table("c", "d", "a_to_b")
        unknown = _table("e", "f", "e_to_f")._replace(formats={})
        with self.assertLogs(ptk.FileConversions.logger, "WARNING") as said:
            joined = ptk.FileConversions(_table("a", "b", "a_to_b"), clash, unknown)
        self.assertEqual(joined.sources(), ("a",))
        self.assertEqual(len(said.output), 2)


class TestInstalledTables(unittest.TestCase):
    def test_a_package_adds_its_conversion_by_an_entry_point(self):
        with _installed(_Point("pkg", _table)):
            self.assertEqual(ptk.FileConversions(*ptk.FileConversions.installed()).route("here", "there")[0].method, "here_to_there")

    def test_one_that_does_not_load_is_named_and_the_rest_are_kept(self):
        points = (_Point("bad", ImportError("no such module")), _Point("odd", lambda: 7), _Point("pkg", _table))
        with _installed(*points), self.assertLogs(ptk.FileConversions.logger, "WARNING") as said:
            tables = ptk.FileConversions.installed()
        self.assertEqual(len(tables), 1)
        self.assertEqual(["'bad'" in said.output[0], "'odd'" in said.output[1]], [True, True])

    def test_one_that_is_malformed_takes_nothing_else_with_it(self):
        """Each is named as it is read, so no front end meets it later."""
        good = _table()
        (step,) = good.steps
        choice = {"key": "k", "kind": "choice", "label": "K", "default": "x", "choices": [("Y", "y", "")]}
        bad = {
            "formats_as_a_list": good._replace(formats=list(good.formats)),
            "a_plain_tuple_for_a_format": good._replace(formats={**good.formats, "here": ("Here",)}),
            "extensions_as_text": good._replace(formats={**good.formats, "here": ptk.FileFormat("Here", ".here")}),
            "one_step_for_the_steps": good._replace(steps=step),
            "no_steps": good._replace(steps=None),
            "nothing_to_run": good._replace(steps=(step._replace(run=None),)),
            "an_unknown_kind": good._replace(steps=(step._replace(settings=({**choice, "kind": "float"},)),)),
            "a_default_not_offered": good._replace(steps=(step._replace(settings=(choice,)),)),
            "a_setting_with_no_label": good._replace(steps=(step._replace(settings=({"key": "k", "kind": "bool", "default": True},)),)),
        }
        for name, table in bad.items():
            with self.subTest(name), _installed(_Point(name, lambda table=table: table), _Point("pkg", _table)):
                with self.assertLogs(ptk.FileConversions.logger, "WARNING") as said:
                    planner = ptk.MeshConvert.conversions()
                self.assertIn(name, said.output[0])
                self.assertEqual(planner.sources(), (*ptk.MeshConvert.sources(), "here"))

    def test_one_the_host_withholds_is_never_loaded(self):
        """A host keeps a package out of its process, one whose license does not combine with its own."""
        withheld = mock.Mock()
        withheld.name = "other"
        with _installed(withheld, _Point("pkg", _table)), mock.patch.object(ptk.FileConversions, "WITHHELD", {"other"}):
            self.assertEqual(len(ptk.FileConversions.installed()), 1)
        withheld.load.assert_not_called()

    def test_a_package_found_twice_is_read_once(self):
        with _installed(_Point("pkg", _table), _Point("pkg", _table)):
            self.assertEqual(len(ptk.FileConversions.installed()), 1)

    def test_the_engines_planner_lists_them_after_its_own(self):
        with _installed(_Point("pkg", _table)):
            planner = ptk.MeshConvert.conversions()
        self.assertEqual(planner.sources(), (*ptk.MeshConvert.sources(), "here"))
        self.assertNotIn("here", ptk.MeshConvert.sources())  # its own table is its own


class TestRunningOne(unittest.TestCase):
    def setUp(self):
        temp = ptk.TempArtifacts("file_conversions_test", policy="scoped")
        self.addCleanup(temp.cleanup, force=True)
        self.folder = temp.dir_path()
        self.src = os.path.join(self.folder, "crate.here")
        with open(self.src, "w", encoding="utf-8") as fh:
            fh.write("a scene")

    def test_a_tables_step_runs_its_own_call_with_its_options_and_the_progress(self):
        calls = []

        def run(src, dst=None, *, progress=None, **options):
            calls.append((src, dst, progress, options))
            return "made"

        def tick(*_):
            return True

        planner = ptk.FileConversions(_table(run=run))
        self.assertEqual(planner.convert(self.src, "there", progress=tick, here_to_there={"x": 1}), "made")
        self.assertEqual(calls, [(self.src, None, tick, {"x": 1})])

    def test_an_owners_step_is_its_method(self):
        class Owner:
            @staticmethod
            def here_to_there(src, dst=None, **options):
                return src, dst, options

        table = _table()
        table = table._replace(steps=(table.steps[0]._replace(run=None),))
        planner = ptk.FileConversions(table, owner=Owner)
        self.assertEqual(planner.convert(self.src, "there", progress=print), (self.src, None, {}))


class _Importer(ptk.ForeignSceneImport):
    HOST, APP = "Here", "There"
    HOST_PACKAGE, APP_PACKAGE = "here_toolkit", "there_toolkit"
    SCENE_EXTENSIONS = (".there", ".thereb")
    BAKE_EXTENSION = ".here"
    lacks = (None, "a part")
    host_missing = None

    def _host_executable(self):
        if self.host_missing:
            raise FileNotFoundError(self.host_missing)
        return "here.exe"


class TestAnImportersTable(unittest.TestCase):
    """What any importer of another application's scenes states of itself, for a package to declare."""

    def setUp(self):
        self.table = _Importer.file_conversions()
        (self.step,) = self.table.steps
        temp = ptk.TempArtifacts("file_conversions_test", policy="scoped")
        self.addCleanup(temp.cleanup, force=True)
        self.src = os.path.join(temp.dir_path(), "shot.there")
        self.out = os.path.splitext(self.src)[0] + ".here"
        calls = self.calls = []

        def convert_file(_self, src, out=None, **options):
            calls.append((src, out, options))
            return out

        patched = mock.patch.object(_Importer, "convert_file", convert_file)
        patched.start()
        self.addCleanup(patched.stop)

    def test_it_reads_the_other_applications_scenes_and_writes_this_ones(self):
        self.assertEqual((self.step.source, self.step.target, self.step.method), ("there", "here", "there_to_here"))
        # Called by their extensions, as the other formats a converter lists are, never by the applications' names.
        self.assertEqual(self.table.formats["there"], ptk.FileFormat(".there", (".there", ".thereb")))
        self.assertEqual(self.table.formats["here"], ptk.FileFormat(".here", (".here",)))

    def test_what_it_lacks_is_what_a_person_is_asked_about(self):
        self.assertEqual(self.step.lacks(), ["a part"])

    def test_an_application_that_is_not_here_is_said_before_any_work(self):
        """No download brings the application that writes the file, so none is offered for it."""
        with mock.patch.object(_Importer, "host_missing", "Here was not found."):
            self.assertEqual(self.step.lacks(), [])
            with self.assertRaisesRegex(FileNotFoundError, "Here was not found"):
                self.step.run(self.src)
        self.assertEqual(self.calls, [])

    def test_a_rig_choice_there_is_not_is_refused_by_name(self):
        with self.assertRaisesRegex(ValueError, "'auto'.*rig, bake, bake_optimize, raw"):
            self.step.run(self.src, rig="auto")

    def test_its_settings_are_the_rig_choices_and_overwrite(self):
        rig, overwrite = self.step.settings
        self.assertEqual((rig["key"], rig["kind"], rig["default"]), ("rig", "choice", "rig"))
        self.assertEqual(rig["label"], "If Rigged")  # it stands over any scene, and most have no rig
        self.assertEqual([value for _label, value, _tip in rig["choices"]], [c.name for c in ptk.RIG_CHOICES])
        self.assertFalse([text for row in rig["choices"] for text in row if "{" in text])
        self.assertFalse([text for row in rig["choices"] for text in row if "Include Animation" in text])  # a send's setting
        self.assertEqual((overwrite["key"], overwrite["kind"], overwrite["default"]), ("overwrite", "bool", False))

    def test_each_rig_choice_reaches_the_engine_as_its_mode_and_key_reduction(self):
        for choice in ptk.RIG_CHOICES:
            with self.subTest(choice=choice.name):
                self.step.run(self.src, rig=choice.name)
                options = self.calls[-1][2]
                self.assertEqual((options["rig_mode"], options["reduce_keys"]), (choice.rig_mode, choice.reduce_keys))
                self.assertIn(choice.rig_mode, ptk.RIG_MODES)

    def test_a_scene_already_there_is_kept_unless_asked(self):
        """The file beside a scene can be the original it was made from: never replaced unasked."""
        with open(self.out, "w", encoding="utf-8") as fh:
            fh.write("a person's scene")
        with self.assertRaisesRegex(FileExistsError, "shot.here"):
            self.step.run(self.src)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.step.run(self.src, overwrite=True), self.out)


if __name__ == "__main__":
    unittest.main()

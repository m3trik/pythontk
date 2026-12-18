# !/usr/bin/python
# coding=utf-8
"""Tests for :class:`pythontk.ForeignSceneImport`, with a host and an application of
this test's own: the children are this Python, run on small templates."""

import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pythontk as ptk

CONVERT = '''"""Stands in for the other application."""
import json, os
__TOOLKITS__
PARAMS = __PARAMS__
assert PARAMS["RIG_MODE"] != "raw", "asked to fail"
with open(r"__OUT_PATH__", "w") as fh:
    json.dump({"scene": open(r"__SRC_PATH__").read(), "params": PARAMS}, fh)
print("::WARNING:: one thing was left out")
'''

BAKE = '''"""Stands in for this application."""
import json
with open(r"__OUT__", "w") as fh:
    json.dump({"made_of": open(r"__SRC__").read(), "info": __INFO__, "level": "__LEVEL__", "extra": "__EXTRA__"}, fh)
'''


class _Level:
    @staticmethod
    def normalize_optimize_level(level):
        if level not in ("extremes", None, False):
            raise ValueError(level)
        return level or None


class _Settings:
    content = False
    applied = None

    @classmethod
    def scene_has_content(cls):
        return cls.content

    @classmethod
    def apply_scene_settings(cls, settings):
        cls.applied = dict(settings)
        return list(settings)


class _Data:
    root = None
    received = None

    @classmethod
    def scene_project_root(cls):
        return cls.root

    @classmethod
    def receive_sections(cls, manifest, **adapters):
        cls.received = adapters
        return mock.Mock(notes=[])


class _Scene(ptk.PureForeignSceneHost):
    """The open scene's stand-in: what the import asks of its application."""

    normalize_optimize_level = staticmethod(_Level.normalize_optimize_level)
    scene_has_content = staticmethod(_Settings.scene_has_content)
    apply_scene_settings = staticmethod(_Settings.apply_scene_settings)
    scene_project_root = staticmethod(_Data.scene_project_root)

    @staticmethod
    def receive_sections(manifest, **adapters):
        return _Data.receive_sections(manifest, **adapters)

    @staticmethod
    def resolver(imported):
        return lambda name: name if name in imported else None

    @staticmethod
    def is_root(imported):
        return lambda name: "|" not in name

    @staticmethod
    def open_files():
        return Host.opened


class Host(ptk.ForeignSceneImport):
    """The smallest host."""

    HOST, APP = "Here", "There"
    HOST_PACKAGE, APP_PACKAGE = "pythontk", "notoolkitofthisname"
    SCENE_EXTENSIONS = (".there",)
    DIRECT_EXTENSIONS = (".fbx",)
    CONVERSION_STORE = "there_to_here_test"
    BAKE_EXTENSION = ".here"
    BAKE_STORE = "here_bake"
    BAKE_INFO_SOURCE, BAKE_INFO_KEY = "source", "key"
    BAKE_USER_EXTENSIONS = (".here",)
    opened = ()
    SCENE_HOST = _Scene()

    def _app_executable(self):
        return sys.executable

    _host_executable = _app_executable

    def _bake_options(self, src, project):
        return {"extra": os.path.basename(project)}

    def render_bake_script(self, src_path, out_path, info=None, reduce_keys=None, extra=""):
        return ptk.ScriptTemplate.render_template(
            self.BAKE_TEMPLATE,
            {
                "SRC": self._child_path(src_path),
                "OUT": self._child_path(out_path),
                "INFO": repr(dict(info or {})),
                "LEVEL": str(reduce_keys),
                "EXTRA": extra,
            },
        )

    @classmethod
    def bake_info(cls, baked_path):
        try:
            return json.loads(Path(baked_path).read_text(encoding="utf-8"))["info"]
        except (OSError, ValueError, KeyError):
            return {}

    def import_payload(self, path, progress=None, **options):
        progress(0, 1, "Reading")
        if options.get("broken"):
            raise RuntimeError("unreadable")
        return [json.loads(Path(path).read_text(encoding="utf-8"))["scene"]]

    def import_scene(self, src_path, *, cleanup=True, use_cache=True, progress=None, rig_mode="auto", **payload):
        src, opts = self._absolute(src_path), {}
        self._rig_mode_opts(opts, rig_mode)
        relay = ptk.ProgressRelay(progress, stages=2)
        got = self._cached_conversion(src, use_cache=use_cache, timeout=60, script_opts=opts)
        return self._import_converted(got, relay, by="There", cleanup=cleanup, **payload)


class _Case(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        (self.tmp / "convert.py").write_text(CONVERT, encoding="utf-8")
        (self.tmp / "bake.py").write_text(BAKE, encoding="utf-8")
        self.project = self.tmp / "project"
        self.project.mkdir()
        self.scene = self.tmp / "scene.there"
        self.scene.write_text("a scene", encoding="utf-8")
        for target, values in (
            (Host, {"IMPORT_TEMPLATE": self.tmp / "convert.py", "BAKE_TEMPLATE": self.tmp / "bake.py", "opened": ()}),
            (_Data, {"root": str(self.project), "received": None}),
            (_Settings, {"content": False, "applied": None}),
        ):
            patched = mock.patch.multiple(target, **values)
            patched.start()
            self.addCleanup(patched.stop)
        self.engine = Host()

    def launches(self):
        """Count the two children an engine runs."""
        runs = []
        for name in ("_run_script", "_run_bake_script"):
            real = getattr(self.engine, name)
            setattr(self.engine, name, lambda *a, _n=name, _r=real, **k: runs.append(_n) or _r(*a, **k))
        return runs


class TestConversion(_Case):
    def test_a_scene_is_converted_once_and_read(self):
        runs, said = self.launches(), []
        with self.assertLogs(self.engine.logger, "WARNING") as logged:
            got = self.engine.import_scene(
                self.scene, progress=lambda done, total, text: said.append(text)
            )
        self.assertEqual(got, ["a scene"])
        self.assertIn("scene.there: one thing was left out", logged.output[0])
        self.assertEqual([said[0], said[-1]], ["There: converted", "Here: Reading"])
        self.engine.import_scene(self.scene, progress=lambda done, total, text: said.append(text))
        self.assertEqual(runs, ["_run_script"])
        self.assertIn("There: reused the cached conversion", said)

    def test_an_edit_an_option_and_the_code_are_each_another_conversion(self):
        key = lambda **opts: Host._cache_key(str(self.scene), opts)  # noqa: E731
        first = key(rig_mode="auto")
        self.assertNotEqual(key(rig_mode="rig"), first)
        with mock.patch.object(Host, "conversion_code", lambda app=True, at=None: "fixed"):
            self.assertNotEqual(key(rig_mode="auto"), first)
        self.scene.write_text("an edited scene", encoding="utf-8")
        self.assertNotEqual(key(rig_mode="auto"), first)

    def test_a_toolkit_named_by_its_folder_is_another_conversion(self):
        """The key read the toolkit found, whatever folder the engine was given."""
        self.engine.import_scene(self.scene)
        self.engine = Host(toolkit_path=str(self.tmp / "other"))
        runs = self.launches()
        self.engine.import_scene(self.scene)
        self.assertEqual(runs, ["_run_script"])

    def test_what_cannot_be_converted_is_refused_before_a_launch(self):
        runs = self.launches()
        with self.assertRaises(FileNotFoundError):
            self.engine.convert(self.tmp / "absent.there", self.tmp / "o.fbx")
        other = self.tmp / "other.txt"
        other.write_text("")
        with self.assertRaises(ValueError):
            self.engine.convert(other, self.tmp / "o.fbx")
        with self.assertRaises(ValueError):
            self.engine.import_scene(self.scene, rig_mode="nonsense")
        with self.assertRaises(TypeError):  # a misspelled option is never passed over
            self.engine.convert(self.scene, self.tmp / "o.fbx", embed_texture=True)
        self.assertEqual(runs, [])

    def test_a_failed_conversion_is_said_and_never_cached(self):
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                self.engine.import_scene(self.scene, rig_mode="raw")

    def test_an_import_that_fails_keeps_the_file_it_read(self):
        with self.assertLogs(self.engine.logger, "WARNING") as logged:
            with self.assertRaises(RuntimeError):
                self.engine.import_scene(self.scene, use_cache=False, broken=True)
        kept = logged.output[-1].rsplit(": ", 1)[-1]
        self.addCleanup(shutil.rmtree, os.path.dirname(kept), ignore_errors=True)
        self.assertTrue(os.path.isfile(kept), logged.output)

    def test_no_stage_has_a_default_time_limit(self):
        """A production scene converts for minutes; a fixed budget killed one that
        was still working."""
        import inspect

        for fn in (Host.convert, Host.bake, Host.bake_scene):
            self.assertIsNone(inspect.signature(fn).parameters["timeout"].default)

    def test_the_toolkit_is_the_one_named(self):
        self.assertEqual(self.engine.toolkit.package, "notoolkitofthisname")
        self.assertTrue(self.engine.toolkit.fetchable)
        self.assertEqual(Host(toolkit_path="X:/there").toolkit.at, "X:/there")

    def test_a_scene_read_by_the_other_application_as_a_module(self):
        """Where the application is not installed and its makers publish it as a package."""
        folder = self.tmp / "module"
        (folder / "theremodule").mkdir(parents=True)
        runs = []
        for name in ("_run_script", "_run_read_script"):
            real = getattr(self.engine, name)
            setattr(self.engine, name, lambda *a, _n=name, _r=real, **k: runs.append(_n) or _r(*a, **k))
        plain = self.engine.render_script(str(self.scene), "out.ma")
        with mock.patch.multiple(
            Host,
            module=ptk.ChildModule("theremodule", "1 MB", at=str(folder)),
            toolkit=mock.Mock(roots=lambda: {"notoolkitofthisname": "X:/there"}),
        ):
            self.assertFalse(self.engine._reads())  # not downloaded
            (folder / "theremodule" / "__init__.py").write_text("", encoding="utf-8")
            self.assertTrue(self.engine._reads())
            read = self.engine.render_script(str(self.scene), "out.ma")
            with self.assertLogs(self.engine.logger, "WARNING") as logged:  # what it could not read
                self.assertEqual(self.engine.import_scene(self.scene, use_cache=False), ["a scene"])
        self.assertEqual(runs, ["_run_read_script"])
        self.assertIn("scene.there: one thing was left out", logged.output[0])
        self.assertIn("'theremodule'", read)
        self.assertIn("'notoolkitofthisname'", read)
        self.assertNotIn("'theremodule'", plain)  # the application has its own

    def test_the_scenes_of_a_folder(self):
        (self.tmp / "deep").mkdir()
        (self.tmp / "deep" / "b.there").write_text("")
        self.assertEqual(Host.find_scenes(str(self.tmp)), [str(self.scene)])
        self.assertEqual(len(Host.find_scenes(str(self.tmp), recursive=True)), 2)
        self.assertEqual(Host.find_scenes(str(self.tmp), extensions=[".fbx"]), [])
        self.assertEqual(Host.find_scenes(""), [])


class TestReadManifest(_Case):
    """What every landing reads first. Added: 2026-12-16"""

    def _payload(self):
        from test_fbx_media import build_carrier_fbx

        path = str(self.tmp / "sent" / "room.fbx")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        build_carrier_fbx(path, {}, scene_info={"Original|ApplicationName": "There"})
        ptk.HandoffManifest.build(materials=[{"name": "wall", "maps": []}]).write(path)
        return path

    def test_one_of_a_newer_release_stops_the_import(self):
        path = self._payload()
        self.assertEqual(self.engine._read_manifest(path)["materials"][0]["name"], "wall")
        newer = {ptk.HandoffManifest.VERSION_KEY: 9999, "materials": []}
        ptk.FbxMedia.set_document(path, ptk.HandoffManifest.SPEC.key, newer)
        with self.assertRaisesRegex(RuntimeError, "9999"):
            self.engine._read_manifest(path)

    def test_a_plain_file_has_none(self):
        self.assertFalse(self.engine._read_manifest(str(self.tmp / "plain.fbx")).present)


class TestBake(_Case):
    def test_one_bake_per_source_made_once(self):
        runs = self.launches()
        first = self.engine.bake_scene(self.scene)
        held = json.loads(Path(first).read_text(encoding="utf-8"))
        self.assertEqual(json.loads(held["made_of"])["scene"], "a scene")
        self.assertEqual((held["level"], held["extra"]), ("extremes", "project"))
        self.assertTrue(os.path.samefile(os.path.dirname(first), self.project / "cache" / "bridge"))
        self.assertTrue(os.path.samefile(Host.bake_source(first), self.scene))
        self.assertEqual(self.engine.bake_scene(self.scene), first)
        self.assertEqual(runs, ["_run_script", "_run_bake_script"])
        # Another reduction is another bake, of the same conversion, in the same slot.
        self.assertEqual(self.engine.bake_scene(self.scene, reduce_keys=False), first)
        self.assertEqual(runs[2:], ["_run_bake_script"])
        self.assertEqual(first, Host.bake_slot(str(self.scene)))

    def test_the_run_is_said_in_plain_words(self):
        """What runs, and where, as its user reads it: never an executable's path, nor
        "bake" where nothing of the scene is baked."""
        self.launches()
        said = []
        with mock.patch.object(self.engine.logger, "info", said.append):
            self.engine.bake_scene(
                self.scene, progress=lambda done, total, text: said.append(text)
            )
        self.assertIn("Converting scene.there to .here in the background (Here, with no window)...", said)
        self.assertEqual([s for s in said if s and re.search(r"\bbak(e|ed|ing)\b", s, re.I)], [])

    def test_a_direct_source_skips_the_conversion(self):
        fbx = self.tmp / "made.fbx"
        fbx.write_text("a file", encoding="utf-8")
        runs = self.launches()
        self.engine.bake_scene(fbx)
        self.assertEqual(runs, ["_run_bake_script"])
        # Its manifest may land after it: that is another version of the source.
        key = Host._bake_key(str(fbx))
        Path(ptk.HandoffManifest.path_for(str(fbx))).write_text("{}", encoding="utf-8")
        self.assertNotEqual(Host._bake_key(str(fbx)), key)

    def test_a_bake_is_never_written_to_temp(self):
        runs = self.launches()
        with mock.patch.object(_Data, "root", None):
            with self.assertRaises(RuntimeError):
                self.engine.bake_scene(self.scene)
            self.assertIsNone(Host.bake_dir())
            self.assertIsNone(Host.bake_slot(str(self.scene)))
        self.assertEqual(runs, [])

    def test_what_is_wrong_is_said_before_a_launch(self):
        runs = self.launches()
        for wrong, error in (
            ({"src_path": self.tmp / "x.txt"}, ValueError),
            ({"src_path": self.tmp / "absent.there"}, FileNotFoundError),
            ({"src_path": self.scene, "reduce_keys": "nonsense"}, ValueError),
            ({"src_path": self.scene, "rig_mode": "nonsense"}, ValueError),
        ):
            with self.subTest(wrong=wrong), self.assertRaises(error):
                self.engine.bake_scene(**wrong)
        self.assertEqual(runs, [])

    def test_a_purge_keeps_what_a_scene_names(self):
        bake = self.engine.bake_scene(self.scene)
        user = self.project / "user.here"
        user.write_text(os.path.basename(bake), encoding="utf-8")
        self.assertEqual(self.engine.purge_unused_bakes(), [])
        user.unlink()
        with mock.patch.object(Host, "opened", (bake,)):
            self.assertEqual(self.engine.purge_unused_bakes(), [])
        self.assertEqual(self.engine.purge_unused_bakes(dry_run=True), [bake])
        self.assertTrue(os.path.isfile(bake))
        self.engine.purge_unused_bakes()
        self.assertFalse(os.path.isfile(bake))


class TestFile(_Case):
    """A file in, a file out: no project, no open scene."""

    def test_a_scene_is_written_where_it_is_asked_for(self):
        _Data.root = None
        src = str(self.scene)
        out = os.path.join(str(self.tmp), "made", "other.here")
        self.assertEqual(Host().convert_file(src, out, rig_mode="rig"), out)
        made = json.loads(Path(out).read_text(encoding="utf-8"))
        self.assertEqual(json.loads(made["made_of"])["params"]["RIG_MODE"], "rig")
        self.assertEqual((made["extra"], made["info"]), ("made", {}))
        self.assertEqual(Host().convert_file(src), os.path.splitext(src)[0] + ".here")
        with self.assertRaises(ValueError):
            Host().convert_file(src, out + ".other")

    def test_a_file_that_fails_leaves_the_one_that_was_there(self):
        src, out = str(self.scene), os.path.join(str(self.tmp), "was.here")
        Path(out).write_text("was", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            Host().convert_file(src, out, rig_mode="raw")
        self.assertEqual(Path(out).read_text(encoding="utf-8"), "was")

    def test_the_command_says_what_it_wrote_or_why_not(self):
        src = str(self.scene)
        here = mock.Mock(fetchable=False, **{"roots.return_value": {}})
        with mock.patch.object(Host, "toolkit", here), mock.patch("builtins.print") as said:
            self.assertEqual(Host.main([src]), 0)
        self.assertEqual(said.call_args.args, (os.path.splitext(src)[0] + ".here",))
        with mock.patch("builtins.print") as said:
            with mock.patch.object(Host, "toolkit", here):
                self.assertEqual(Host.main([src + ".gone"]), 1)
        self.assertIn("Not converted", said.call_args.args[0])

    def test_the_command_downloads_only_what_it_is_told_to(self):
        src = str(self.scene)
        part = mock.Mock(package="half", fetchable=True, agreed=False, **{"roots.return_value": {}})
        with mock.patch.object(Host, "toolkit", part), mock.patch("builtins.print") as said:
            self.assertEqual(Host.main([src]), 1)
            self.assertIn("--fetch", said.call_args.args[0])
            part.fetch.assert_not_called()
            self.assertEqual(Host.main([src, "--fetch"]), 0)
        part.fetch.assert_called_once()

    def test_what_this_computer_lacks_is_named_where_a_conversion_needs_it(self):
        module = mock.Mock(fetchable=True)
        with mock.patch.object(Host, "module", module):
            toolkit, asked = self.engine.lacks
            self.assertEqual((toolkit.package, asked), ("notoolkitofthisname", module))
            with mock.patch.object(Host, "READER_SHAPES", True):
                self.assertEqual(self.engine.lacks, (None, module), "the scene's own words are read on this side")
            module.fetchable = False
            self.assertIsNone(self.engine.lacks[1])
        self.assertEqual(Host(toolkit_path="X:/there").lacks, (None, None), "a named folder is the only answer")


class TestSections(_Case):
    def test_the_clock_is_adopted_into_an_empty_scene_only(self):
        self.assertTrue(Host._adopts("auto"))
        self.assertFalse(Host._adopts(False))
        with mock.patch.object(_Settings, "content", True):
            self.assertFalse(Host._adopts("auto"))
            self.assertTrue(Host._adopts(True))

    def test_the_manifests_clock_is_adopted_as_stated(self):
        section = {"fps": 30.0, "frame_start": 10, "frame_end": 20}
        self.assertEqual(self.engine._apply_scene_manifest({"scene": section}), section)
        self.assertEqual(_Settings.applied, section)

    def test_no_scene_section_adopts_nothing(self):
        """A plain file's own clock is its host's neutral importer's, never read here."""
        _Settings.applied = None
        self.assertEqual(self.engine._apply_scene_manifest(None), {})
        self.assertIsNone(_Settings.applied)

    def test_records_land_by_the_imported_names(self):
        sent = self.tmp / "sent.fbx"
        sent.write_text("", encoding="utf-8")
        self.engine._apply_scene_data(str(sent), ["a", "a|b"])
        got = _Data.received
        self.assertEqual((got["resolve"]("a"), got["resolve"]("here_before")), ("a", None))
        self.assertEqual((got["converted"]("a"), got["converted"]("a|b")), (True, False))
        self.assertEqual(got["source"], "sent.fbx")


class TestForeignSceneHost(unittest.TestCase):
    """The adapter an importer asks about its open scene, and its pure default."""

    def test_the_pure_host_and_a_fake_both_answer_as_the_adapter(self):
        self.assertIsInstance(ptk.PureForeignSceneHost(), ptk.ForeignSceneHost)
        self.assertIsInstance(_Scene(), ptk.ForeignSceneHost)
        self.assertIsInstance(ptk.ForeignSceneImport.SCENE_HOST, ptk.PureForeignSceneHost)

    def test_with_no_scene_nothing_is_open_and_a_name_lands_as_itself(self):
        pure = ptk.PureForeignSceneHost()
        self.assertEqual((pure.scene_has_content(), pure.scene_project_root(), list(pure.open_files())), (False, None, []))
        self.assertEqual((pure.normalize_optimize_level("extremes"), pure.normalize_optimize_level(False)), ("extremes", None))
        resolve = pure.resolver(["a", "b"])
        self.assertEqual((resolve("a"), resolve("here_before")), ("a", None))
        self.assertTrue(pure.is_root(["a"])("a"))
        self.assertIsNone(pure.stand_in(["a"]))
        self.assertEqual((pure.land_channels({"channels": {}}, resolve), list(pure.apply_scene_settings({"fps": 24.0}))), (0, []))

    def test_with_no_scene_the_records_land_nowhere_and_the_crossing_is_still_told(self):
        pure = ptk.PureForeignSceneHost()
        ctx = pure.receive_sections({}, resolve=pure.resolver(["a"]), source="sent.ma", converted=pure.is_root(["a"]), stand_in=None)
        self.assertEqual((ctx.source, ctx.notes), ("sent.ma", []))


if __name__ == "__main__":
    unittest.main()

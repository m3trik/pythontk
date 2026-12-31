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
print("[WARNING] there.engine.Engine: another, as a toolkit's own logger says it")
print("[INFO] there.engine.Engine: Read 3 objects")
'''

BAKE = '''"""Stands in for this application."""
import json
with open(r"__OUT__", "w") as fh:
    json.dump({"made_of": open(r"__SRC__").read(), "info": __INFO__, "options": __OPTIONS__, "extra": "__EXTRA__"}, fh)
print("[WARNING] here.engine.Engine: a curve was not landed")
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

    def _bake_options(self, media, project):
        return {"extra": os.path.basename(project)}

    def render_bake_script(self, src_path, out_path, info=None, extra="", **options):
        return ptk.ScriptTemplate.render_template(
            self.BAKE_TEMPLATE,
            {
                "SRC": self._child_path(src_path),
                "OUT": self._child_path(out_path),
                "INFO": repr(dict(info or {})),
                "OPTIONS": repr(options),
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

    def import_scene(self, src_path, *, cleanup=True, use_cache=True, progress=None, rig_mode="rig", **payload):
        src, options = self._absolute(src_path), self._options(rig_mode=rig_mode)
        relay = ptk.ProgressRelay(progress, stages=2)
        got = self._cached_conversion(src, use_cache=use_cache, timeout=60, options=options)
        return self._import_converted(got, relay, by="There", cleanup=cleanup, **payload)


class Own(Host):
    """A host whose own file is what the other application writes of a scene."""

    PAYLOAD = Host.BAKE_EXTENSION
    unmade = ()

    def _media_options(self, media):
        return {"media": media}

    def render_script(self, src_path, out_path, *, media="", **options):
        return super().render_script(src_path, out_path, placeholders={"MEDIA": self._child_path(media)}, **options)

    def _host_makes(self, path):
        json.loads(Path(path).read_text(encoding="utf-8"))  # it is there to be asked about
        return self.unmade

    @classmethod
    def stamp_bake_info(cls, baked_path, info):
        held = json.loads(Path(baked_path).read_text(encoding="utf-8"))
        Path(baked_path).write_text(json.dumps({**held, "info": dict(info)}), encoding="utf-8")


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
        lost = ["scene.there: one thing was left out", "scene.there: another, as a toolkit's own logger says it"]
        self.assertEqual([record.getMessage() for record in logged.records], lost)
        self.assertEqual([said[0], said[-1]], ["There: converted", "Here: Reading"])
        with self.assertLogs(self.engine.logger, "WARNING") as again:  # what the reused file lacks is lost again
            self.engine.import_scene(self.scene, progress=lambda done, total, text: said.append(text))
        self.assertEqual([record.getMessage() for record in again.records], lost)
        self.assertEqual(runs, ["_run_script"])
        self.assertIn("There: reused the cached conversion", said)

    def test_a_warnings_file_cut_short_does_not_stop_the_import(self):
        """The cached file itself is whole; only what was said of it is lost."""
        runs = self.launches()
        # The code's own part of the key stands still, whoever edits a package meanwhile.
        still = mock.patch.object(Host, "conversion_code", lambda app=True, at=None: "as it stands")
        still.start()
        self.addCleanup(still.stop)

        def convert():
            return self.engine._cached_conversion(str(self.scene), use_cache=True, timeout=60, options=self.engine._options())

        first = convert()
        kept = Path(first.path + self.engine.WARNINGS)
        kept.write_text(kept.read_text(encoding="utf-8")[:9], encoding="utf-8")
        again = convert()
        self.assertEqual((again.path, again.hit, runs), (first.path, True, ["_run_script"]))

    def test_an_edit_an_option_and_the_code_are_each_another_conversion(self):
        key = lambda **opts: Host._cache_key(str(self.scene), opts)  # noqa: E731
        first = key(rig_mode="bake")
        self.assertNotEqual(key(rig_mode="rig"), first)
        with mock.patch.object(Host, "conversion_code", lambda app=True, at=None: "fixed"):
            self.assertNotEqual(key(rig_mode="bake"), first)
        self.scene.write_text("an edited scene", encoding="utf-8")
        self.assertNotEqual(key(rig_mode="bake"), first)

    def test_a_toolkit_named_by_its_folder_is_another_conversion(self):
        """The key read the toolkit found, whatever folder the engine was given."""
        self.engine.import_scene(self.scene)
        self.engine = Host(toolkit_path=str(self.tmp / "other"))
        runs = self.launches()
        self.engine.import_scene(self.scene)
        self.assertEqual(runs, ["_run_script"])

    def test_the_other_application_converts_on_another_machine_where_one_is_named(self):
        """This host's own Python opens nothing then, and the media it writes comes home."""
        media, made = str(self.tmp / "media"), []
        self.engine = Own()
        self.engine._run_script = lambda exe, script, **options: made.append(exe) or Host._run_script(sys.executable, script, **options)
        named = {"box": {"programs": {"there": "there.exe"}}, "other": {"programs": {}}}
        with mock.patch.multiple(Host, APP_KEY="there", module=property(lambda _: self.fail("asked for a package"))), mock.patch.object(
            ptk.RemoteWorkspace, "hosts", return_value=named
        ), mock.patch.object(ptk.SSHClient, "available", return_value=True):
            self.assertEqual(Own.machines(), ["box"])
            self.engine.run_on = "box"
            self.assertIsNone(self.engine.lacks[1])
            self.engine.convert(self.scene, self.tmp / "o.here", media=media, rig_mode="bake")
            self.engine.run_on = "other"
            with self.assertRaisesRegex(RuntimeError, "other has no 'there'"):
                self.engine.convert(self.scene, self.tmp / "o.here")
        self.assertEqual([(app.machine, app.name, app.reads, app.writes) for app in made], [("box", "there", (os.path.realpath(self.scene),), (os.path.realpath(media),))])

    def test_one_whose_scenes_only_it_can_read_offers_no_other_machine(self):
        with mock.patch.object(ptk.RemoteWorkspace, "hosts", return_value={"box": {"programs": {"": "there.exe"}}}):
            self.assertEqual(Host.machines(), [])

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


class TestBake(_Case):
    def test_one_bake_per_source_made_once(self):
        runs = self.launches()
        first = self.engine.bake_scene(self.scene)
        held = json.loads(Path(first).read_text(encoding="utf-8"))
        self.assertEqual(json.loads(held["made_of"])["scene"], "a scene")
        # A transfer keeps every key unless asked.
        self.assertEqual((held["options"]["reduce_keys"], held["extra"]), (None, "project"))
        self.assertTrue(os.path.samefile(os.path.dirname(first), self.project / "cache" / "bridge"))
        self.assertTrue(os.path.samefile(Host.bake_source(first), self.scene))
        self.assertEqual(self.engine.bake_scene(self.scene), first)
        self.assertEqual(runs, ["_run_script", "_run_bake_script"])
        # Another reduction is another bake, of the same conversion, in the same slot.
        self.assertEqual(self.engine.bake_scene(self.scene, reduce_keys="extremes"), first)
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
            ({"src_path": self.scene, "embed_texture": True}, TypeError),  # a misspelled option is never passed over
        ):
            with self.subTest(wrong=wrong), self.assertRaises(error):
                self.engine.bake_scene(**wrong)
        self.assertEqual(runs, [])

    def test_a_bake_with_nothing_asked_is_the_current_one(self):
        """Bug, fixed 2026-12-24: it was looked for under another key than it was made with,
        so a scene's reference always read as out of date."""
        self.assertIsNone(Host._current_bake(str(self.scene)))
        made = self.engine.bake_scene(self.scene)
        self.assertEqual(Host._current_bake(str(self.scene)), made)
        self.assertIsNone(Host._current_bake(str(self.scene), lights=False))
        self.assertEqual(self.engine.bake_scene(self.scene, lights=False), made)
        self.assertEqual(Host._current_bake(str(self.scene), lights=False), made)

    def test_each_option_reaches_the_child_that_acts_on_it(self):
        made = self.engine.bake_scene(self.scene, lights=False, shader_type="stingray", reduce_keys="extremes")
        held = json.loads(Path(made).read_text(encoding="utf-8"))
        params = json.loads(held["made_of"])["params"]
        self.assertEqual((params["INCLUDE_LIGHTS"], params["INCLUDE_MATERIALS"], params["RIG_MODE"]), (False, True, "rig"))
        self.assertFalse({"SHADER_TYPE", "REDUCE_KEYS"} & set(params))  # this application's alone to make
        self.assertEqual(held["options"], {"reduce_keys": "extremes", "shader_type": "stingray"})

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
    def test_what_either_child_lost_is_said(self):
        with self.assertLogs(self.engine.logger, "WARNING") as logged:
            self.engine.convert_file(self.scene, self.tmp / "out.here")
        said = [record.getMessage() for record in logged.records]
        self.assertEqual(len(said), 3, said)
        self.assertEqual(said[-1], "scene.there: a curve was not landed")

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


class TestWritten(_Case):
    """A conversion that is this application's own file already: nothing opens it again."""

    def setUp(self):
        super().setUp()
        (self.tmp / "convert.py").write_text(CONVERT.replace('"params": PARAMS', '"params": PARAMS, "media": r"__MEDIA__", "at": os.path.dirname(r"__OUT_PATH__")'), encoding="utf-8")
        self.engine = Own()
        self.runs = self.launches()
        self.out = self.project / "made" / "other.here"

    def held(self, path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def missing(self):
        gone = mock.patch.object(Own, "_host_executable", side_effect=FileNotFoundError("Here is not here"))
        gone.start()
        self.addCleanup(gone.stop)

    def test_the_file_is_the_one_the_other_application_writes(self):
        self.missing()
        said = []
        self.engine.convert_file(self.scene, self.out, lights=False, progress=lambda done, total, text: said.append((done, total)))
        held = self.held(self.out)
        self.assertEqual((held["scene"], held["params"]["INCLUDE_LIGHTS"]), ("a scene", False))
        self.assertEqual(self.runs, ["_run_script"])
        self.assertEqual(said[-1][0], said[-1][1])

    def test_it_is_written_where_it_will_stand(self):
        """A scene names what it reads by its place in the project, its own media among them."""
        (self.project / "workspace.mel").write_text("", encoding="utf-8")
        self.engine.convert_file(self.scene, self.out)
        held = self.held(self.out)
        self.assertTrue(os.path.samefile(held["at"], self.out.parent))
        self.assertEqual(Path(held["media"]), self.project / "sourceimages" / "other")
        held = self.held(self.engine.bake_scene(self.scene))
        self.assertTrue(os.path.samefile(held["at"], self.project / "cache" / "bridge"))
        self.assertEqual(Path(held["media"]), self.project / "sourceimages" / "scene")

    def test_a_run_that_fails_leaves_what_was_there_alone(self):
        self.out.parent.mkdir()
        self.out.write_text("was", encoding="utf-8")
        for scene in (self.scene, self.tmp / "gone.there"):
            with self.assertRaises((RuntimeError, FileNotFoundError)):
                self.engine.convert_file(scene, self.out, rig_mode="raw")
        self.assertEqual([p.name for p in self.out.parent.iterdir()], ["other.here"])
        self.assertEqual(self.out.read_text(encoding="utf-8"), "was")

    def test_what_this_application_alone_makes_is_made_in_that_file(self):
        self.engine.convert_file(self.scene, self.out, shader_type="stingray")
        held = self.held(self.out)
        self.assertEqual(self.runs, ["_run_script", "_run_bake_script"])
        self.assertEqual((json.loads(held["made_of"])["scene"], held["options"]["shader_type"], held["info"]), ("a scene", "stingray", {}))
        self.assertEqual([p.name for p in self.out.parent.iterdir()], ["other.here"])

    def test_without_this_application_it_is_said_and_left_as_the_scene_has_it(self):
        self.missing()
        with self.assertLogs(self.engine.logger, "WARNING") as logged:
            self.engine.convert_file(self.scene, self.out, reduce_keys="extremes")
        self.assertEqual(self.held(self.out)["scene"], "a scene")
        self.assertIn("No Here on this machine to make fewer of its baked keys in scene.there", logged.records[-1].getMessage())

    def test_a_reference_is_that_file_with_its_record(self):
        self.missing()
        made = self.engine.bake_scene(self.scene)
        self.assertEqual((self.held(made)["scene"], self.runs), ("a scene", ["_run_script"]))
        self.assertTrue(os.path.samefile(Own.bake_source(made), self.scene))
        self.assertEqual((self.engine.bake_scene(self.scene), self.runs), (made, ["_run_script"]))
        self.assertEqual(os.listdir(os.path.dirname(made)), [os.path.basename(made)])

    def test_a_reference_is_finished_where_an_import_would_make_more_of_it(self):
        self.engine.unmade = ("its game materials",)
        held = self.held(self.engine.bake_scene(self.scene))
        self.assertEqual(self.runs, ["_run_script", "_run_bake_script"])
        self.assertEqual((json.loads(held["made_of"])["scene"], sorted(held["info"])), ("a scene", ["key", "source"]))
        self.engine.convert_file(self.scene, self.out)  # as a save as from the other application
        self.assertEqual(self.runs[2:], ["_run_script"])

    def test_a_front_end_needs_only_the_other_application(self):
        self.missing()
        with mock.patch.object(Own, "lacks", (None, "a part")):
            (step,) = Own.file_conversions().steps
            self.assertEqual(step.lacks(), ["a part"])
        self.assertEqual(self.held(step.run(str(self.scene), str(self.out)))["scene"], "a scene")

    def test_the_command_takes_each_option(self):
        here = mock.Mock(fetchable=False, **{"roots.return_value": {}})
        with mock.patch.object(Own, "toolkit", here), mock.patch("builtins.print"):
            self.assertEqual(Own.main([str(self.scene), str(self.out), "--no-lights", "--rig-mode", "bake"]), 0)
        params = self.held(self.out)["params"]
        self.assertEqual((params["INCLUDE_LIGHTS"], params["RIG_MODE"]), (False, "bake"))


class TestDoors(unittest.TestCase):
    def test_no_door_states_a_default_of_its_own(self):
        import inspect

        stated = ptk.TransferOptions.read()
        for door in (ptk.ForeignSceneImport.bake_scene, ptk.ForeignSceneImport.convert_file):
            for name, parameter in inspect.signature(door).parameters.items():
                if name in stated:
                    self.assertEqual(parameter.default, stated[name], f"{door.__name__}: {name}")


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
        self.engine._apply_scene_data(str(sent), ["a", "a|b"], place=True)
        got = _Data.received
        self.assertTrue(got["place"])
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
        self.assertEqual(list(pure.apply_scene_settings({"fps": 24.0})), [])

    def test_with_no_scene_the_records_land_nowhere_and_the_crossing_is_still_told(self):
        pure = ptk.PureForeignSceneHost()
        ctx = pure.receive_sections({}, resolve=pure.resolver(["a"]), source="sent.ma", place=True, converted=pure.is_root(["a"]), stand_in=None)
        self.assertEqual((ctx.source, ctx.place, ctx.notes), ("sent.ma", True, []))


if __name__ == "__main__":
    unittest.main()

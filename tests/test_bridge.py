# !/usr/bin/python
# coding=utf-8
"""Tests for the Qt-free / DCC-free app hand-off engine (pythontk.core_utils).

Covers the shared machinery the per-DCC bridge engines previously duplicated:
generic script-template discovery / mode parsing / ``__KEY__`` substitution
(``core_utils.handoff.script_template``), executable resolution
(``AppLauncher.resolve_app_path``), and the Template-Method + Strategy orchestration
(``core_utils.handoff.app_handoff``). No DCC runtime required.
"""

import contextlib
from types import SimpleNamespace
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock
from dataclasses import replace
from pathlib import Path

from pythontk.core_utils.handoff import script_template
from pythontk.core_utils.app_launcher import AppLauncher
from pythontk.core_utils.handoff import script_launch
from pythontk.core_utils.handoff.app_handoff import (
    AppSpec,
    HandoffBridge,
    HandoffRequest,
    Payload,
    CARRIER_EXTENSIONS,
    CARRIER_PARAM,
    ROUND_TRIP,
    SAVE_AS,
    SEND_TO,
)
from pythontk.core_utils.handoff.script_launch import ScriptLaunchBridge, ScriptLaunchSpec
from pythontk.core_utils.handoff.script_run import ScriptRunResult


class TemplatesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, name, body=""):
        path = self.tmp / name
        path.write_text(body, encoding="utf-8")
        return path

    def test_list_templates_skips_underscore(self):
        self._write("import.py")
        self._write("replace_scene.py")
        self._write("_helper.py")  # underscore-prefixed -> hidden
        stems = [
            p.stem for p in script_template.ScriptTemplate.list_templates(self.tmp)
        ]
        self.assertEqual(stems, ["import", "replace_scene"])

    def test_list_templates_honors_extension(self):
        self._write("load.lua")
        self._write("ignore.py")
        stems = [
            p.stem
            for p in script_template.ScriptTemplate.list_templates(self.tmp, ".lua")
        ]
        self.assertEqual(stems, ["load"])

    def test_template_modes_declared(self):
        path = self._write("a.py", "BRIDGE_MODES = ('send_to',)\n")
        self.assertEqual(
            script_template.ScriptTemplate.template_modes(path), ("send_to",)
        )

    def test_template_modes_fallback_when_absent(self):
        path = self._write("a.py", "x = 1\n")
        self.assertEqual(
            script_template.ScriptTemplate.template_modes(path), (SEND_TO,)
        )

    def test_template_modes_filters_unknown(self):
        path = self._write("a.py", "BRIDGE_MODES = ('send_to', 'bogus')\n")
        # 'bogus' isn't in the allowed set -> dropped; only 'send_to' survives.
        self.assertEqual(
            script_template.ScriptTemplate.template_modes(path), ("send_to",)
        )

    def test_declared_modes_reports_the_raw_declaration(self):
        """The strict read: what the template SAYS, with no assumed mode."""
        path = self._write("a.py", "BRIDGE_MODES = ('send_to', 'bogus')\n")
        self.assertEqual(
            script_template.ScriptTemplate.declared_modes(path), ("send_to", "bogus")
        )

    def test_declared_modes_folds_legacy_spellings_to_the_canon(self):
        """A template written against the old ``roundtrip`` still loads.

        The mode tuple is an ON-DISK contract, so unifying the vocabulary in code would
        otherwise strand every template (including user-authored ones) that spells it the
        old way -- and strand them SILENTLY: an unrecognized mode does not raise,
        ``template_modes`` filters it out and falls back to the primary mode, turning a
        headless round trip into an interactive send with nothing naming the cause.
        """
        path = self._write("legacy.py", "BRIDGE_MODES = ('send_to', 'roundtrip')\n")
        self.assertEqual(
            script_template.ScriptTemplate.declared_modes(path),
            (SEND_TO, ROUND_TRIP),
        )
        # ...and it survives the filtered read too, rather than being dropped.
        self.assertEqual(
            script_template.ScriptTemplate.template_modes(path, (SEND_TO, ROUND_TRIP)),
            (SEND_TO, ROUND_TRIP),
        )

    def test_declared_values_never_applies_the_mode_aliases(self):
        """The generic reader must not interpret -- other fields ride it too.

        Templates declare more than modes through the same ``<FIELD> = (...)``
        convention (``BRIDGE_OUTPUT_EXT`` / ``BRIDGE_TIMEOUT`` / ...), so folding mode
        spellings in the shared reader would silently rewrite any other field whose
        value collided with a legacy spelling.
        """
        path = self._write(
            "a.py", "BRIDGE_MODES = ('roundtrip',)\nBRIDGE_TAG = ('roundtrip',)\n"
        )
        self.assertEqual(
            script_template.ScriptTemplate.declared_values(path, "BRIDGE_TAG"),
            ("roundtrip",),
        )
        self.assertEqual(
            script_template.ScriptTemplate.declared_values(path, "BRIDGE_MODES"),
            ("roundtrip",),
        )
        # Only the mode-flavored reader folds it.
        self.assertEqual(
            script_template.ScriptTemplate.declared_modes(path), (ROUND_TRIP,)
        )

    def test_a_script_declares_its_own_rows(self):
        """A person's script shows its own settings: one ``Row:`` line each, in
        whatever comment its language uses, typed by its kind."""
        path = self._write(
            "mine.py",
            '# Row: __ITERATIONS__ int 4 "Iterations" min=1 max=64 tooltip="Passes to run."\n'
            "// Row: __SOFTEN__ bool on\n"
            '-- Row: __MODE__ choice Fast "Mode" choices=Fast|Best\n'
            "# Row: __GAIN__ float 0.5 decimals=2\n"
            "# Row: __NAME__ str\n"
            "# Row: no key here\n"
            "x = '__ITERATIONS__'  # Row: __NOT_A_HEADER__ int 1\n",
        )
        rows = {r["key"]: r for r in script_template.ScriptTemplate.declared_rows(path)}
        self.assertEqual(list(rows), ["ITERATIONS", "SOFTEN", "MODE", "GAIN", "NAME"])
        self.assertEqual(
            rows["ITERATIONS"],
            {
                "key": "ITERATIONS",
                "kind": "int",
                "default": 4,
                "label": "Iterations",
                "minimum": 1,
                "maximum": 64,
                "tooltip": "Passes to run.",
            },
        )
        self.assertIs(rows["SOFTEN"]["default"], True)
        self.assertEqual(rows["MODE"]["choices"], ["Fast", "Best"])
        self.assertEqual((rows["GAIN"]["default"], rows["GAIN"]["decimals"]), (0.5, 2))
        self.assertEqual(rows["NAME"], {"key": "NAME", "kind": "str", "default": ""})

    def test_a_path_default_keeps_its_backslashes(self):
        path = self._write("p.py", '# Row: __OUT__ path "C:\\work\\out" "Out" tooltip="it\'s here"\n')
        (row,) = script_template.ScriptTemplate.declared_rows(path)
        self.assertEqual((row["default"], row["tooltip"]), ("C:\\work\\out", "it's here"))

    def test_a_quoted_default_or_label_holding_an_equals_sign_is_no_option(self):
        """An option is an unquoted ``name=value``: a quoted default or label
        that holds ``=`` is the default or the label (it read as an unknown
        option and the row vanished). Added: 2026-11-08"""
        path = self._write(
            "eq.py",
            '# Row: __QUERY__ str "a=b&c=d" "Query = filter" tooltip="k=v pairs"\n'
            "# Row: __BAD__ str a=b\n",
        )
        (row,) = script_template.ScriptTemplate.declared_rows(path)
        self.assertEqual(
            row,
            {
                "key": "QUERY",
                "kind": "str",
                "default": "a=b&c=d",
                "label": "Query = filter",
                "tooltip": "k=v pairs",
            },
        )

    def test_a_bad_row_line_is_skipped_not_raised(self):
        """A typo in one script's header must not stop the panel listing it."""
        path = self._write(
            "bad.py",
            "# Row: __A__ int many\n# Row: __B__ nonsense 1\n# Row: __C__ int 2 \"unclosed\n# Row: __D__ int 3\n",
        )
        self.assertEqual(
            [r["key"] for r in script_template.ScriptTemplate.declared_rows(path)], ["D"]
        )
        self.assertEqual(script_template.ScriptTemplate.declared_rows(self.tmp / "nope.py"), [])

    def test_a_script_saved_in_another_encoding_still_lists(self):
        """A person's script saved as cp1252 (an accented letter in a comment)
        raised UnicodeDecodeError out of every declaration reader, so one file
        took down a panel's whole script list. Declarations are ASCII: they
        read through a character that does not decode. The render stays
        strict (a replaced character in a string literal would run a wrong
        script)."""
        path = self.tmp / "mine.py"
        path.write_bytes(
            "# Café lighting pass\n"
            "BRIDGE_MODES = ('send_to',)\n"
            "# Row: __GAIN__ float 0.5\n".encode("cp1252")
        )
        st = script_template.ScriptTemplate
        self.assertEqual(st.declared_modes(path), (SEND_TO,))
        self.assertEqual(st.template_modes(path), (SEND_TO,))
        self.assertEqual(st.list_template_modes(self.tmp), [("mine", SEND_TO)])
        self.assertEqual([r["key"] for r in st.declared_rows(path)], ["GAIN"])
        with self.assertRaises(UnicodeDecodeError):
            st.render_template(path, {"GAIN": "1.0"})

    def test_declared_values_is_none_when_unannotated(self):
        """``None`` (not ``()``) has to survive the split from ``declared_modes``."""
        self.assertIsNone(
            script_template.ScriptTemplate.declared_values(
                self._write("a.py", "x = 1\n"), "BRIDGE_MODES"
            )
        )
        self.assertIsNone(
            script_template.ScriptTemplate.declared_values(
                self.tmp / "nope.py", "BRIDGE_MODES"
            )
        )

    def test_declared_modes_is_none_when_unannotated(self):
        """``None`` (not ``()``) marks "declares nothing" -- what makes the lenient
        fallback safe to apply only where it belongs."""
        self.assertIsNone(
            script_template.ScriptTemplate.declared_modes(
                self._write("a.py", "x = 1\n")
            )
        )
        self.assertIsNone(
            script_template.ScriptTemplate.declared_modes(self.tmp / "nope.py")
        )

    def test_template_modes_missing_file_fallback(self):
        self.assertEqual(
            script_template.ScriptTemplate.template_modes(
                self.tmp / "nope.py", ("send_to",)
            ),
            ("send_to",),
        )

    def test_template_modes_custom_field(self):
        path = self._write("a.py", "MODES = ('send_to',)\n")
        # Default field name finds nothing -> fallback.
        self.assertEqual(
            script_template.ScriptTemplate.template_modes(path), (SEND_TO,)
        )
        # Custom field name reads the declaration.
        self.assertEqual(
            script_template.ScriptTemplate.template_modes(path, field="MODES"),
            ("send_to",),
        )

    def test_a_script_is_a_template_a_file_or_its_own_text(self):
        """What a caller names it by; no name and no script is no script.
        Added: 2026-12-23 (two bridges each resolved their own)"""
        source = script_template.ScriptTemplate.source
        self._write("pack.lua", "ZomPack()")
        self._write("_helper.lua", "nothing a person runs")
        mine = self._write("mine.txt", "ZomSave()")
        self.assertEqual(source(self.tmp, "pack", extension=".lua"), "ZomPack()")
        self.assertEqual(source(self.tmp, script=str(mine)), "ZomSave()")
        self.assertEqual(source(self.tmp, script=mine), "ZomSave()")
        self.assertEqual(source(self.tmp, script="ZomQuit()\nZomQuit()"), "ZomQuit()\nZomQuit()")
        self.assertEqual(source(self.tmp, script=""), "")
        self.assertIsNone(source(self.tmp))
        with self.assertRaises(FileNotFoundError) as caught:
            source(self.tmp, "pakc", extension=".lua")
        for said in ("pakc", str(self.tmp), "['pack']"):
            self.assertIn(said, str(caught.exception))
        with self.assertRaises(ValueError):
            source(self.tmp, "pack", "ZomQuit()", ".lua")

    def test_a_token_nothing_replaced_is_found_outside_a_comment(self):
        """Added: 2026-12-23 (a misspelled setting ran as Lua's nil, and nothing said so)"""
        unresolved = script_template.ScriptTemplate.unresolved
        text = "a = __ITERATION__ -- __IN_CODE_STILL__\n  -- see __NOTE__\nb = __A2__ + __A2__\nc = __init__\n"
        self.assertEqual(unresolved(text, "--"), ["A2", "IN_CODE_STILL", "ITERATION"])
        self.assertEqual(unresolved("  # see __NOTE__\na = 4\n"), [])

    def test_what_opens_a_comment_is_the_scripts_languages(self):
        """One language's comment is another's code: Lua ends a statement with ``;`` and
        counts with ``#``, and Python negates twice with ``--``. Added: 2026-12-23"""
        unresolved = script_template.ScriptTemplate.unresolved
        for line in (";ZomSet({Value=__TYPO__})", "#__TYPO__", "// __TYPO__", "# __TYPO__"):
            self.assertEqual(unresolved(line, "--"), ["TYPO"], line)
        for line in ("--__TYPO__", "// __TYPO__", "; __TYPO__"):
            self.assertEqual(unresolved(line), ["TYPO"], line)
        for mark in ("--", "//", ";", "#"):
            self.assertEqual(unresolved(f"\t{mark} __NOTE__", mark), [], mark)

    def test_list_template_modes_pairs(self):
        self._write("import.py", "BRIDGE_MODES = ('send_to',)\n")
        self._write("frame.py")  # no declaration -> fallback mode
        self.assertEqual(
            script_template.ScriptTemplate.list_template_modes(self.tmp),
            [("frame", "send_to"), ("import", "send_to")],
        )

    def test_a_child_imports_the_named_packages_and_nothing_beside_them(self):
        """Verified: 2026-12-16. Blender's numpy lay in the pip folder that held the
        toolkits: the mayapy handed that folder failed on it in every conversion."""
        import subprocess
        import sys

        folder = self.tmp / "pip"
        (folder / "wanted").mkdir(parents=True)
        (folder / "wanted" / "__init__.py").write_text("HERE = 'wanted'\n", encoding="utf-8")
        (folder / "wanted" / "part.py").write_text("from wanted import HERE\n", encoding="utf-8")
        for name in ("colorsys", "beside"):  # one the child has of its own, one it has not
            (folder / f"{name}.py").write_text("HERE = 'pip'\n", encoding="utf-8")
        script = self.tmp / "child.py"
        script.write_text(
            script_template.ScriptTemplate.import_text({"wanted": str(folder), "absent": ""})
            + "import colorsys, importlib.util\n"
            "from wanted.part import HERE\n"
            "print(HERE, hasattr(colorsys, 'HERE'), importlib.util.find_spec('beside'), importlib.util.find_spec('absent'))\n",
            encoding="utf-8",
        )
        ran = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True)
        self.assertEqual(ran.stdout.split(), ["wanted", "False", "None", "None"], ran.stderr)

    def test_render_template_substitutes(self):
        path = self._write("t.py", 'FBX = r"__FBX_PATH__"\nN = __COUNT__\n')
        out = script_template.ScriptTemplate.render_template(
            path, {"FBX_PATH": "C:/x.fbx", "COUNT": "3"}
        )
        self.assertIn('FBX = r"C:/x.fbx"', out)
        self.assertIn("N = 3", out)


class ScriptTiersTest(unittest.TestCase):
    """Built-in scripts plus a person's own: one ordered list of folders, the
    first holding a name wins, so a user script shadows a built-in one."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.builtin = self.tmp / "builtin"
        self.user = self.tmp / "user"
        for folder in (self.builtin, self.user):
            folder.mkdir()
        self.ST = script_template.ScriptTemplate

    def _write(self, folder, name, body=""):
        path = folder / name
        path.write_text(body, encoding="utf-8")
        return path

    def test_a_user_script_shadows_the_built_in_one_of_its_name(self):
        self._write(self.builtin, "import.py")
        self._write(self.builtin, "lookdev.py")
        mine = self._write(self.user, "import.py")
        self._write(self.user, "turntable.py")
        found = self.ST.list_templates([self.user, self.builtin])
        self.assertEqual([p.stem for p in found], ["import", "lookdev", "turntable"])
        self.assertEqual(found[0], mine)
        self.assertEqual(self.ST.find([self.user, self.builtin], "import"), mine)
        self.assertEqual(self.ST.tier(mine, [self.user, self.builtin]), "user")
        self.assertEqual(self.ST.tier(self.builtin / "lookdev.py", [self.user, self.builtin]), "builtin")

    def test_a_missing_folder_and_a_missing_name_are_not_errors(self):
        self._write(self.builtin, "import.py")
        dirs = [self.tmp / "nowhere", self.builtin]
        self.assertEqual([p.stem for p in self.ST.list_templates(dirs)], ["import"])
        self.assertIsNone(self.ST.find(dirs, "absent"))

    def test_modes_are_listed_across_the_tiers(self):
        self._write(self.builtin, "import.py", "BRIDGE_MODES = ('send_to',)\n")
        self._write(self.user, "bake.py", "BRIDGE_MODES = ('round_trip',)\n")
        self.assertEqual(
            self.ST.list_template_modes([self.user, self.builtin], allowed=("send_to", "round_trip")),
            [("bake", "round_trip"), ("import", "send_to")],
        )

    def test_the_user_folder_is_one_per_app_and_comes_first(self):
        with mock.patch.dict(os.environ, {_config_root_env(): str(self.tmp / "cfg")}):
            folder = self.ST.user_dir("some_app")
            self.assertEqual(folder, self.tmp / "cfg" / "scripts" / "some_app")
            self.assertEqual(self.ST.search_dirs(self.builtin, "some_app"), (folder, self.builtin))


def _config_root_env():
    from pythontk.core_utils.user_config import UserConfig

    return UserConfig.CONFIG_ROOT_ENV_VAR


class AppScanTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.environ.pop("BRIDGE_TEST_EXE", None)
        os.environ.pop("BRIDGE_TEST_LOC", None)

    def test_env_var_hit(self):
        exe = self.tmp / "app.exe"
        exe.write_text("", encoding="utf-8")
        os.environ["BRIDGE_TEST_EXE"] = str(exe)
        self.assertEqual(
            AppLauncher.resolve_app_path(env_vars=("BRIDGE_TEST_EXE",)), str(exe)
        )

    def test_location_env_var_hit(self):
        (self.tmp / "bin").mkdir()
        exe = self.tmp / "bin" / "maya.exe"
        exe.write_text("", encoding="utf-8")
        os.environ["BRIDGE_TEST_LOC"] = str(self.tmp)
        got = AppLauncher.resolve_app_path(
            location_env_vars=(("BRIDGE_TEST_LOC", ("bin", "maya.exe")),)
        )
        self.assertEqual(got, str(exe))

    def test_scan_glob_newest_wins(self):
        for v in ("App 4.0", "App 5.1", "App 4.2"):
            d = self.tmp / v
            d.mkdir()
            (d / "app.exe").write_text("", encoding="utf-8")
        glob_pat = str(self.tmp / "App *" / "app.exe")
        got = AppLauncher.resolve_app_path(scan_globs=(glob_pat,))
        self.assertEqual(got, str(self.tmp / "App 5.1" / "app.exe"))

    def test_scan_glob_pattern_order_is_priority(self):
        """The first pattern's matches outrank later patterns' matches.

        Regression: the pooled reverse-sort made the FILENAME an accidental
        tiebreaker inside one install dir -- RizomUV's ``rizomuv_RS.exe``
        outranked the intended ``Rizomuv_VS.exe`` by ASCII order, inverting
        the caller's tuple priority (lowercase sorts above uppercase).
        """
        d = self.tmp / "Rizom Lab" / "RizomUV 2020.1"
        d.mkdir(parents=True)
        for name in ("Rizomuv_VS.exe", "rizomuv_RS.exe", "rizomuv.exe"):
            (d / name).write_text("", encoding="utf-8")
        base = self.tmp / "Rizom Lab" / "*"
        got = AppLauncher.resolve_app_path(
            scan_globs=(
                str(base / "Rizomuv_VS.exe"),
                str(base / "rizomuv_RS.exe"),
                str(base / "rizomuv.exe"),
            )
        )
        self.assertEqual(got, str(d / "Rizomuv_VS.exe"))

    def test_scan_glob_priority_still_prefers_newest_within_pattern(self):
        """Within one pattern, newer install dirs still win."""
        for v in ("Tool 2020.1", "Tool 2022.2"):
            d = self.tmp / v
            d.mkdir()
            (d / "primary.exe").write_text("", encoding="utf-8")
        (self.tmp / "Tool 2020.1" / "fallback.exe").write_text("", encoding="utf-8")
        got = AppLauncher.resolve_app_path(
            scan_globs=(
                str(self.tmp / "Tool *" / "primary.exe"),
                str(self.tmp / "Tool *" / "fallback.exe"),
            )
        )
        self.assertEqual(got, str(self.tmp / "Tool 2022.2" / "primary.exe"))

    def test_returns_none_when_nothing_resolves(self):
        self.assertIsNone(
            AppLauncher.resolve_app_path(
                scan_globs=(str(self.tmp / "missing" / "*.exe"),)
            )
        )

    def test_app_spec_resolve(self):
        exe = self.tmp / "app.exe"
        exe.write_text("", encoding="utf-8")
        os.environ["BRIDGE_TEST_EXE"] = str(exe)
        spec = AppSpec(name="App", env_vars=("BRIDGE_TEST_EXE",))
        self.assertEqual(spec.resolve(), str(exe))
        self.assertEqual(spec.not_found_message, "App executable not found.")

    def test_app_spec_path_is_cached(self):
        """``path`` resolves once; the discovery scan is not repeated.

        The visibility gate asks every panel build whether an app is installed,
        so an uncached probe would re-glob Program Files on each panel show
        (12-155ms measured per app). ``resolve()`` stays uncached for callers
        that genuinely want a fresh look.
        """
        exe = self.tmp / "cached.exe"
        exe.write_text("", encoding="utf-8")
        os.environ["BRIDGE_CACHE_EXE"] = str(exe)
        spec = AppSpec(name="Cached", env_vars=("BRIDGE_CACHE_EXE",))

        calls = []
        real = AppLauncher.resolve_app_path

        def counting(**kwargs):
            calls.append(kwargs)
            return real(**kwargs)

        with mock.patch.object(AppLauncher, "resolve_app_path", counting):
            self.assertEqual(spec.path, str(exe))
            self.assertEqual(spec.path, str(exe))
            self.assertTrue(spec.available)
        self.assertEqual(len(calls), 1, "path must resolve exactly once")

    def test_app_spec_available_is_false_when_missing(self):
        """A spec that resolves to nothing reads as unavailable (and caches that)."""
        spec = AppSpec(name="Ghost", scan_globs=(str(self.tmp / "nope" / "*.exe"),))
        self.assertFalse(spec.available)
        self.assertIsNone(spec.path)

    def test_app_spec_refresh_clears_the_cache(self):
        """``refresh()`` re-probes -- an app installed mid-session becomes visible."""
        target = self.tmp / "late.exe"
        os.environ["BRIDGE_LATE_EXE"] = str(target)
        spec = AppSpec(name="Late", env_vars=("BRIDGE_LATE_EXE",))
        self.assertFalse(spec.available)

        target.write_text("", encoding="utf-8")
        self.assertFalse(spec.available, "cached miss must persist until refresh")
        spec.refresh()
        self.assertTrue(spec.available)
        self.assertEqual(spec.path, str(target))

    def test_app_spec_cache_is_per_instance_not_shared(self):
        """Two specs cache independently (they are separate module singletons)."""
        exe = self.tmp / "one.exe"
        exe.write_text("", encoding="utf-8")
        os.environ["BRIDGE_ONE_EXE"] = str(exe)
        found = AppSpec(name="One", env_vars=("BRIDGE_ONE_EXE",))
        missing = AppSpec(name="Two", scan_globs=(str(self.tmp / "x" / "*.exe"),))
        self.assertTrue(found.available)
        self.assertFalse(missing.available)
        self.assertTrue(found.available)

    def test_app_spec_stays_hashable_and_frozen(self):
        """Caching must not break the frozen-dataclass contract."""
        spec = AppSpec(name="Frozen", app_names=("nothing-here",))
        self.assertFalse(spec.available)  # populate the cache
        hash(spec)  # must not raise
        with self.assertRaises(Exception):
            spec.name = "mutated"


class _StubScriptBridge(ScriptLaunchBridge):
    """A ScriptLaunchBridge wired to fakes so send() runs with no DCC/launch."""

    def __init__(self, template_dir, launched, **kw):
        # Build the dataclass spec (instance attr shadows the None class default);
        # the stub app always "resolves" via app_path below.
        self.spec = ScriptLaunchSpec(
            app=AppSpec(name="StubApp"),
            template_dir=Path(template_dir),
            launch_args=lambda script: ["--run", script],
            payload_prefix="stub_to_app",
        )
        super().__init__(**kw)
        self._launched = launched  # list mutated by the patched launcher
        self.exported = []
        # Pretend an app is always installed.
        self.app_path = "C:/fake/stubapp.exe"

    def params_defaults(self):
        return {"SCALE": 1.0}

    def render_context(self, params):
        return {k: repr(v) for k, v in params.items()}

    def _resolve_objects(self, objects):
        return objects if objects is not None else ["objA", "objB"]

    def _export_fbx(self, objects, fbx_path, params):
        Path(fbx_path).write_text("fbx", encoding="utf-8")
        self.exported.append((tuple(objects), fbx_path, dict(params)))

    def _produce(self, objects, request):
        path = self._make_payload_path(self.payload_extension(request))
        self._export_fbx(objects, path, request.params)
        return Payload(primary=path)


class HandoffSendTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "import.py").write_text(
            "BRIDGE_MODES = ('send_to',)\nFBX = r\"__FBX_PATH__\"\nSCALE = __SCALE__\n",
            encoding="utf-8",
        )
        self.launched = []
        # Patch the AppLauncher.launch the deliverer calls.
        self._orig_launch = AppLauncher.launch

        def _fake_launch(app, args=None, detached=True, **kw):
            self.launched.append((app, list(args or []), detached))
            return object()  # truthy "process"

        AppLauncher.launch = staticmethod(_fake_launch)

    def tearDown(self):
        AppLauncher.launch = staticmethod(self._orig_launch)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _bridge(self):
        return _StubScriptBridge(self.tmp, self.launched)

    def test_launch_env_hook_shapes_child_env_and_never_costs_the_send(self):
        # The hook's env reaches the launcher...
        seen = {}

        def _capturing_launch(app, args=None, detached=True, env=None, **kw):
            seen["env"] = env
            return object()

        AppLauncher.launch = staticmethod(_capturing_launch)
        br = self._bridge()
        var = AppLauncher.PYTHON_ARGV_VAR  # the script path, added to every env

        def hooked():
            return {k: v for k, v in seen["env"].items() if k != var}

        # The deliverer holds the spec (wired at __init__) -- swap it there.
        br.deliverer.spec = replace(
            br.deliverer.spec, launch_env=lambda: {"CLEAN": "1"}
        )
        self.assertIsNotNone(br.send(template="import", mode=SEND_TO))
        self.assertEqual(hooked(), {"CLEAN": "1"})
        # ...and a RAISING hook degrades to the inherited env instead of
        # killing the send (sanitizing is best-effort by contract).
        br.deliverer.spec = replace(br.deliverer.spec, launch_env=lambda: 1 / 0)
        with mock.patch.object(AppLauncher, "process_environ", return_value={"I": "1"}):
            self.assertIsNotNone(br.send(template="import", mode=SEND_TO))
        self.assertEqual(hooked(), {"I": "1"})

    def test_the_script_path_rides_in_the_child_env(self):
        """mayapy and maya.exe decode their command line in the ANSI code page, and
        the script sits under %TEMP%, which holds the user's name: a launch that
        must not name it (maya.exe's MEL) reads it from the env instead."""
        import json

        seen = {}

        def _capturing_launch(app, args=None, detached=True, env=None, **kw):
            seen.update(args=list(args), env=env)
            return object()

        AppLauncher.launch = staticmethod(_capturing_launch)
        result = self._bridge().send(template="import", mode=SEND_TO)
        carried = json.loads(seen["env"][AppLauncher.PYTHON_ARGV_VAR])
        self.assertEqual(carried, [result["script"]])
        self.assertEqual(seen["args"], ["--run", result["script"]])  # spec's argv

    def test_a_spec_without_launch_args_runs_an_interpreter_off_its_env(self):
        seen = {}

        def _capturing_launch(app, args=None, detached=True, env=None, **kw):
            seen.update(args=list(args), env=env)
            return object()

        AppLauncher.launch = staticmethod(_capturing_launch)
        br = self._bridge()
        br.deliverer.spec = replace(br.deliverer.spec, launch_args=None)
        self.assertIsNotNone(br.send(template="import", mode=SEND_TO))
        self.assertEqual(seen["args"], ["-c", AppLauncher._PYTHON_ARGV_SHIM])

    def test_send_renders_writes_and_launches(self):
        br = self._bridge()
        result = br.send(objects=["a", "b", "c"], template="import", mode=SEND_TO)
        self.assertIsNotNone(result)
        self.assertEqual(result["template"], "import")
        self.assertEqual(result["mode"], SEND_TO)
        # Script written next to the payload with the template extension.
        script = Path(result["script"])
        self.assertTrue(script.is_file())
        self.assertTrue(script.name.endswith(".py"))
        body = script.read_text(encoding="utf-8")
        self.assertIn(result["payload"].replace("\\", "/"), body)
        self.assertIn("SCALE = 1.0", body)  # default merged + rendered
        # Launched once with our argv.
        self.assertEqual(len(self.launched), 1)
        _app, args, detached = self.launched[0]
        self.assertEqual(args, ["--run", str(script)])
        self.assertTrue(detached)

    def test_user_params_override_defaults(self):
        br = self._bridge()
        result = br.send(template="import", mode=SEND_TO, params={"SCALE": 2.5})
        body = Path(result["script"]).read_text(encoding="utf-8")
        self.assertIn("SCALE = 2.5", body)

    def test_a_retired_param_key_reaches_its_live_key(self):
        """A caller still spelling a renamed knob the old way keeps its value --
        the live key's default cannot shadow it -- and is told; the live
        spelling wins when both are given."""
        from pythontk.core_utils.deprecation import Deprecation

        br = self._bridge()
        br.param_aliases = Deprecation.values(
            {"OLD_SCALE": "SCALE"}, what="stub bridge parameter", remove_in="99.0.0"
        )
        with self.assertWarns(DeprecationWarning):
            merged = br.merge_params({"OLD_SCALE": 2.5})
        self.assertEqual(merged["SCALE"], 2.5)
        self.assertNotIn("OLD_SCALE", merged)
        # Still told when the live spelling wins: the old one was given.
        with self.assertWarns(DeprecationWarning):
            both = br.merge_params({"OLD_SCALE": 2.5, "SCALE": 3.0})
        self.assertEqual(both["SCALE"], 3.0)

    def test_unknown_mode_aborts_before_export(self):
        br = self._bridge()
        result = br.send(template="import", mode="round_trip")
        self.assertIsNone(result)
        self.assertEqual(br.exported, [])  # never exported
        self.assertEqual(self.launched, [])  # never launched

    def test_missing_template_aborts(self):
        br = self._bridge()
        result = br.send(template="does_not_exist", mode=SEND_TO)
        self.assertIsNone(result)
        self.assertEqual(self.launched, [])

    def test_a_template_not_saved_as_utf8_is_refused_with_its_fix(self):
        """A script saved in another encoding is a handled failure: one error
        naming the file and the fix, nothing launched, never a
        UnicodeDecodeError at the caller."""
        path = self.tmp / "legacy.py"
        path.write_bytes(
            "BRIDGE_MODES = ('send_to',)\n# Café\nFBX = r\"__FBX_PATH__\"\n".encode("cp1252")
        )
        br = self._bridge()
        with mock.patch.object(br.logger, "error") as error:
            result = br.send(template="legacy", mode=SEND_TO)
        self.assertIsNone(result)
        self.assertEqual(self.launched, [])
        self.assertEqual(error.call_count, 1)
        message = error.call_args[0][0]
        self.assertIn(str(path), message)
        self.assertIn("save it as UTF-8", message)

    def test_empty_selection_aborts(self):
        br = self._bridge()
        # _resolve_objects returns [] for an explicit empty list.
        result = br.send(objects=[], template="import", mode=SEND_TO)
        # [] is falsy -> resolved is [] -> "No valid objects" abort.
        self.assertIsNone(result)

    def test_export_failure_returns_none(self):
        br = self._bridge()

        def _boom(objects, fbx_path, params):
            raise RuntimeError("export blew up")

        br._export_fbx = _boom
        result = br.send(template="import", mode=SEND_TO)
        self.assertIsNone(result)
        self.assertEqual(self.launched, [])

    def test_missing_app_aborts(self):
        br = self._bridge()
        br.app_path = None
        result = br.send(template="import", mode=SEND_TO)
        self.assertIsNone(result)
        self.assertEqual(self.launched, [])


class HandoffCarrierTest(HandoffSendTest):
    """The payload's interchange format is a per-request choice on one shared seam."""

    def test_default_carrier_is_fbx_and_names_the_extension(self):
        br = self._bridge()
        result = br.send(template="import", mode=SEND_TO)
        self.assertTrue(result["payload"].lower().endswith(".fbx"))
        self.assertEqual(br.carriers, ("fbx",))
        self.assertEqual(CARRIER_EXTENSIONS["fbx"], ".fbx")
        self.assertEqual(CARRIER_EXTENSIONS["usd"], ".usd")

    def test_a_bridge_offering_usd_produces_a_usd_payload_on_request(self):
        br = self._bridge()
        br.carriers = ("fbx", "usd")
        result = br.send(template="import", mode=SEND_TO, params={CARRIER_PARAM: "usd"})
        self.assertIsNotNone(result)
        self.assertTrue(result["payload"].lower().endswith(".usd"))
        # The producer saw the carrier it was asked for, nothing else changed.
        ((_objs, path, params),) = br.exported
        self.assertEqual(path, result["payload"])
        self.assertEqual(params[CARRIER_PARAM], "usd")

    def test_the_carrier_choice_is_case_insensitive(self):
        br = self._bridge()
        br.carriers = ("fbx", "usd")
        result = br.send(template="import", mode=SEND_TO, params={CARRIER_PARAM: "USD"})
        self.assertTrue(result["payload"].lower().endswith(".usd"))

    def test_an_unoffered_carrier_is_refused_before_anything_is_exported(self):
        br = self._bridge()  # offers fbx only
        result = br.send(template="import", mode=SEND_TO, params={CARRIER_PARAM: "usd"})
        self.assertIsNone(result)
        self.assertEqual(br.exported, [])
        self.assertEqual(self.launched, [])

    def test_an_unknown_carrier_is_refused_not_mapped_to_a_default(self):
        br = self._bridge()
        br.carriers = ("fbx", "usd")
        result = br.send(template="import", mode=SEND_TO, params={CARRIER_PARAM: "obj"})
        self.assertIsNone(result)
        self.assertEqual(br.exported, [])

    def test_carrier_of_keys_a_writer_table_by_extension(self):
        """Every spelling a carrier's files come in maps to the one key."""
        for path, carrier in (
            ("x/a.fbx", "fbx"),
            ("x/a.FBX", "fbx"),
            ("x/a.usd", "usd"),
            ("x/a.usda", "usd"),
            ("x/a.usdc", "usd"),
            ("x/a.usdz", "usd"),
        ):
            self.assertEqual(HandoffBridge.carrier_of(path), carrier, path)
        # No silent FBX for a path nobody writes.
        with self.assertRaises(ValueError):
            HandoffBridge.carrier_of("x/a.obj")
        with self.assertRaises(ValueError):
            HandoffBridge.carrier_of("x/a")

    def test_templates_see_the_payload_under_both_token_names(self):
        (self.tmp / "import.py").write_text(
            "BRIDGE_MODES = ('send_to',)\n"
            'FBX = r"__FBX_PATH__"\nPAYLOAD = r"__PAYLOAD_PATH__"\nSCALE = __SCALE__\n',
            encoding="utf-8",
        )
        br = self._bridge()
        br.carriers = ("fbx", "usd")
        result = br.send(template="import", mode=SEND_TO, params={CARRIER_PARAM: "usd"})
        body = Path(result["script"]).read_text(encoding="utf-8")
        payload = result["payload"].replace("\\", "/")
        self.assertIn(f'FBX = r"{payload}"', body)
        self.assertIn(f'PAYLOAD = r"{payload}"', body)


class HandoffContractTest(unittest.TestCase):
    """The bare base leaves the polymorphic steps abstract."""

    def test_resolve_objects_is_abstract(self):
        br = HandoffBridge()
        with self.assertRaises(NotImplementedError):
            br._resolve_objects(None)

    def test_produce_is_abstract(self):
        br = HandoffBridge()
        with self.assertRaises(NotImplementedError):
            br._produce(["a"], HandoffRequest())

    def test_deliver_without_strategy_raises(self):
        br = HandoffBridge()
        with self.assertRaises(NotImplementedError):
            br._deliver(Payload(primary="x.fbx"), HandoffRequest())

    def test_scene_objects_defaults_to_unsupported(self):
        """``None`` = "this host can't enumerate itself" -> save_as uses the selection."""
        self.assertIsNone(HandoffBridge()._scene_objects())


class HandoffScopeObjectsTest(unittest.TestCase):
    """``HandoffBridge.scope_objects``: every hand-off resolves the shared scope
    words through its host hooks -- not only a preview, since a panel that
    sends a host's scope through any bridge asks it the same question. Added:
    2026-10-31 (an engine workflow app's Current Scene source)."""

    class _Host(HandoffBridge):
        payload_prefix = "ptk_scope_test"

        def __init__(self, scene=None, visible=None):
            super().__init__()
            self._scene, self._visible = scene, visible

        def _resolve_objects(self, objects):
            return ["<selection>"] if objects is None else list(objects)

        def _scene_objects(self):
            return self._scene

        def _visible_objects(self):
            return self._visible

    def test_a_plain_hand_off_resolves_the_scope_words(self):
        host = self._Host(scene=["a", "b"], visible=["b"])
        self.assertEqual(host.scope_objects(), ["<selection>"])
        self.assertEqual(host.scope_objects("all"), ["a", "b"])
        self.assertEqual(host.scope_objects("visible"), ["b"])

    def test_an_unknown_scope_never_widens(self):
        host = self._Host(scene=["a", "b"], visible=["b"])
        self.assertEqual(host.scope_objects("bogus"), ["<selection>"])

    def test_an_unanswered_hook_narrows_to_the_selection(self):
        self.assertEqual(self._Host().scope_objects("all"), ["<selection>"])

    def test_the_set_a_blocking_run_carries(self):
        """``export_set``: the whole scene where no objects are named ("save the scene
        as" means the scene), else the ones named, each as the send resolves it. What a
        caller asks that holds one list across both legs of a round trip."""
        host = self._Host(scene=["a", "b"])
        self.assertEqual(host.export_set(), ["a", "b"])
        self.assertEqual(host.export_set(("b",)), ["b"])
        self.assertEqual(self._Host().export_set(), ["<selection>"])


class HandoffPublishedTest(unittest.TestCase):
    """``_published``: the host's bracket around a send's write."""

    @staticmethod
    @contextlib.contextmanager
    def _bracket(steps, refuses=False):
        if refuses:
            raise ValueError("the store refused")
        steps.append("open")
        try:
            yield SimpleNamespace(lost={})
        finally:
            steps.append("close")

    def test_a_bracket_that_does_not_open_stops_the_send_and_says_so(self):
        steps = []
        with self.assertRaises(RuntimeError) as stopped:
            with HandoffBridge()._published(self._bracket(steps, refuses=True)):
                steps.append("write")
        self.assertIn("nothing was sent", str(stopped.exception))
        self.assertIn("ValueError: the store refused", str(stopped.exception))
        self.assertIsInstance(stopped.exception.__cause__, ValueError)
        self.assertEqual(steps, [])

    def test_an_error_of_the_write_goes_on_as_raised_and_closes_the_bracket(self):
        steps = []
        with self.assertRaisesRegex(KeyError, "the write"):
            with HandoffBridge()._published(self._bracket(steps)) as snapshot:
                self.assertEqual(snapshot.lost, {})
                raise KeyError("the write")
        self.assertEqual(steps, ["open", "close"])

    def test_a_send_that_lost_a_record_says_so_last_and_names_it(self):
        """The file holds none of a record its scene could not state; the run
        ended as any other did. The next send starts clean. Added: 2026-12-25"""
        lost = {"shadows": "Scene record 'shadows' was not written: locked."}

        class Bridge(HandoffBridge):
            carriers = ("fbx",)

            def _resolve_objects(self, objects):
                return list(objects or ["x"])

            def _preflight(self, objects, request):
                return True

            def _produce(self, objects, request):
                with self._published(contextlib.nullcontext(SimpleNamespace(lost=lost))):
                    return Payload(primary="x.fbx")

            def _deliver(self, payload, request):
                self.logger.warning("delivered")
                return {"output": "x.fbx"}

        bridge = Bridge()
        with self.assertLogs(bridge.logger, level="WARNING") as logs:
            result = bridge.send()
        self.assertEqual(result["lost_records"], ["shadows"])
        self.assertIn(lost["shadows"], logs.output[-1])
        lost = {}
        self.assertNotIn("lost_records", bridge.send())


class HandoffWithoutDeliveryTest(unittest.TestCase):
    """A bridge with neither a deliverer nor a ``_deliver`` of its own refuses
    BEFORE it produces: the export is the expensive step, and paying for it
    only to raise in the delivery left a payload nobody reads. A bridge whose
    delivery a caller attaches (an engine hand-off's host halves) says what is missing.
    Added: 2026-10-31"""

    def _bridge(self):
        produced = []

        class _B(HandoffBridge):
            payload_prefix = "ptk_no_delivery_test"

            def _resolve_objects(self, objects):
                return list(objects or ["x"])

            def _produce(self, objects, request):
                produced.append(objects)
                return Payload(primary="p.fbx")

        b = _B()
        b.logger.setLevel("CRITICAL")
        return b, produced

    def test_no_deliverer_refuses_before_producing(self):
        br, produced = self._bridge()
        with mock.patch.object(br.logger, "error") as error:
            self.assertIsNone(br.send(["a"]))
        self.assertEqual(produced, [])
        self.assertIn("no deliverer", error.call_args[0][0])

    def test_an_attached_deliverer_delivers(self):
        br, produced = self._bridge()
        deliverer = mock.MagicMock(name="deliverer")
        deliverer.preflight.return_value = True
        deliverer.deliver.return_value = {"ok": True}
        br.deliverer = deliverer
        self.assertEqual(br.send(["a"]), {"ok": True})
        self.assertEqual(produced, [["a"]])

    def test_a_bridge_delivering_itself_needs_no_strategy(self):
        br, produced = self._bridge()
        br._deliver = lambda payload, request: {"own": True}
        self.assertEqual(br.send(["a"]), {"own": True})


class ChildSysPathTest(unittest.TestCase):
    """``HandoffBridge.child_sys_path``: what a CHILD APP may safely be handed.

    A bake script runs the SAME app as its parent, so it wants the parent's
    importable set rather than the named roots ``import_roots`` returns. But
    "the same app" is only true when the parent IS that app: driven from a
    workspace venv, the parent's own stdlib and site-packages go on the child's
    path AHEAD of the child's, and a cross-version child dies importing hashlib
    (measured: `ModuleNotFoundError: _sha512` from a Blender bake driven by a
    Python 3.11 venv). Dropping everything under the parent's own prefixes is
    inert in production -- the child has its own copies -- and fixes every caller.
    """

    def test_the_parents_own_interpreter_directories_are_dropped(self):
        foreign = os.path.join(sys.prefix, "Lib")
        base = os.path.join(sys.base_prefix, "Lib", "site-packages")
        repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

        kept = HandoffBridge.child_sys_path([foreign, repo, base])

        self.assertNotIn(foreign, kept)
        self.assertNotIn(base, kept)
        self.assertIn(repo, kept, "the repo roots a template imports must survive")

    def test_the_parents_user_site_packages_is_dropped_too(self):
        """Versioned and built for the parent's Python, but outside its prefix:
        a base-interpreter parent handed a 3.13 child its 3.11 binaries."""
        import site

        user_site = site.getusersitepackages()
        repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        entries = [user_site, os.path.join(user_site, "win32"), repo]
        if os.name == "nt":  # Windows compares without case
            entries.append(user_site.upper())

        kept = HandoffBridge.child_sys_path(entries)

        self.assertEqual(kept, [repo])

    def test_a_layered_environments_packages_are_dropped_too(self):
        """``uv run --with`` (the MCP servers' launch) layers an ephemeral
        environment over the workspace venv: the venv's root and site-packages
        and uv's cached archive ride ``sys.path`` through ``.pth`` files, outside
        every prefix of the running Python. Measured 2026-11-10: they led every
        owned DCC's path, so one on Python 3.13 could not import its own
        ``pxr`` (DLL load failed) and another's USD plug-in died on the venv's
        USD build."""
        import tempfile

        with tempfile.TemporaryDirectory() as scratch:
            venv = os.path.join(scratch, ".venv")
            venv_sp = os.path.join(venv, "Lib", "site-packages")
            archive_sp = os.path.join(scratch, "uv", "archive-v0", "abc", "Lib", "site-packages")
            debian = os.path.join(scratch, "usr", "lib", "python3", "dist-packages")
            for folder in (venv_sp, os.path.join(venv_sp, "win32"), archive_sp, debian):
                os.makedirs(folder)
            with open(os.path.join(venv, "pyvenv.cfg"), "w") as cfg:
                cfg.write("home = C:\\Python311\n")
            repo = os.path.join(scratch, "repo")
            os.makedirs(repo)

            kept = HandoffBridge.child_sys_path(
                [venv, venv_sp, os.path.join(venv_sp, "win32"), archive_sp, debian, repo]
            )

        self.assertEqual(kept, [os.path.abspath(repo)])

    def test_it_defaults_to_the_live_sys_path(self):
        kept = HandoffBridge.child_sys_path()
        self.assertTrue(all(entry for entry in kept), "no empty entries")
        for entry in kept:
            self.assertFalse(
                os.path.abspath(entry).startswith(os.path.abspath(sys.prefix)),
                f"{entry} is under the parent's own prefix",
            )

    def test_order_and_uniqueness_are_preserved(self):
        repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        other = os.path.join(repo, "mayatk")

        kept = HandoffBridge.child_sys_path([repo, other, repo])

        self.assertEqual(kept, [repo, other])

    def test_an_empty_or_relative_entry_is_dropped(self):
        """``sys.path`` carries ``''`` for the cwd, which means something different
        in the child -- and a relative entry resolves against the child's cwd."""
        kept = HandoffBridge.child_sys_path(["", ".", os.path.abspath(os.sep)])
        self.assertEqual(kept, [os.path.abspath(os.sep)])


class RunScratchTest(unittest.TestCase):
    """The run-scratch lifetime: who is allowed to delete what a run staged.

    A hand-off the target app reads AFTER we return has no safe delete
    (``detached``); a blocking run that CONSUMES what it staged does
    (``scoped``), and takes it away in ``_ingest``.  Added: 2026-08-18
    """

    def _bridge(self, policy="detached", delivered=()):
        class _B(HandoffBridge):
            payload_prefix = "ptk_scratch_test"

            def _scratch_policy(self, request):
                return policy

            def _delivered_paths(self, result):
                return list(delivered)

        b = _B()
        b.logger.setLevel("CRITICAL")  # keep the suite output clean
        return b

    def test_detached_run_gets_its_own_folder_and_never_deletes(self):
        """Per send, never one shared fixed folder: a second send (or a second
        host) rewrote the files a launched app was still reading. The age
        sweep bounds the generations. Changed: 2026-10-13"""
        br, req = self._bridge("detached"), HandoffRequest()
        first = br._scratch_dir(req, "handoff")
        self.assertTrue(os.path.isdir(first))
        self.addCleanup(shutil.rmtree, os.path.dirname(first), True)
        self.assertEqual(br._scratch_dir(req, "handoff"), first, "one per run")
        other = br._scratch_dir(HandoffRequest(), "handoff")
        self.addCleanup(shutil.rmtree, os.path.dirname(other), True)
        self.assertNotEqual(other, first)
        self.assertEqual(os.path.basename(other), "handoff")
        br._discard_scratch(req, {})
        self.assertTrue(os.path.isdir(first), "a detached hand-off must outlive us")

    def test_scoped_run_shares_one_root_and_ingest_removes_it(self):
        br, req = self._bridge("scoped"), HandoffRequest()
        work = br._scratch_dir(req, "handoff")
        stage = br._scratch_dir(req, "staging")
        root = os.path.dirname(work)
        self.addCleanup(shutil.rmtree, root, True)
        self.assertEqual(os.path.dirname(stage), root, "one root per run")
        # Unique per run, so two hosts cannot share -- or delete -- one dir.
        other = br._scratch_dir(HandoffRequest(), "handoff")
        self.addCleanup(shutil.rmtree, os.path.dirname(other), True)
        self.assertNotEqual(os.path.dirname(other), root)

        br._discard_scratch(req, {"ok": True})
        self.assertFalse(os.path.exists(root), "a clean scoped run removes its scratch")

    def test_scoped_scratch_holding_the_output_is_kept(self):
        req = HandoffRequest()
        br = self._bridge("scoped")
        work = br._scratch_dir(req, "handoff")
        root = os.path.dirname(work)
        self.addCleanup(shutil.rmtree, root, True)
        # The guard: the run's real output landed inside the scratch, so the
        # scratch holds the only copy.
        br._delivered_paths = lambda result: [os.path.join(work, "map.png")]
        br._discard_scratch(req, {})
        self.assertTrue(os.path.isdir(root))

    def test_a_failed_run_keeps_its_scratch(self):
        """``_ingest`` is never reached, so the scratch stays inspectable."""
        br, req = self._bridge("scoped"), HandoffRequest()
        work = br._scratch_dir(req, "handoff")
        root = os.path.dirname(work)
        self.addCleanup(shutil.rmtree, root, True)
        self.assertTrue(os.path.isdir(root))

    def test_discard_is_idempotent(self):
        br, req = self._bridge("scoped"), HandoffRequest()
        root = os.path.dirname(br._scratch_dir(req, "handoff"))
        self.addCleanup(shutil.rmtree, root, True)
        br._discard_scratch(req, {})
        br._discard_scratch(req, {})  # must not raise on the second pass
        self.assertFalse(os.path.exists(root))

    def test_default_policy_is_detached(self):
        """The safe default: nothing deletes a payload another app may be reading."""
        self.assertEqual(HandoffBridge()._scratch_policy(HandoffRequest()), "detached")

    def test_policy_reads_the_declared_modes(self):
        """The ordinary opt-in is one line of DATA, not an overridden method."""

        class _B(HandoffBridge):
            scoped_scratch_modes = (ROUND_TRIP,)

        br = _B()
        self.assertEqual(br._scratch_policy(HandoffRequest(mode=ROUND_TRIP)), "scoped")
        self.assertEqual(br._scratch_policy(HandoffRequest(mode=SEND_TO)), "detached")

    def _staging_bridge(self, ingest=None):
        """A minimal end-to-end bridge that stages a scoped scratch in ``_produce``."""
        seen = {}

        class _B(HandoffBridge):
            payload_prefix = "ptk_scratch_run"
            requires_objects = False

            def _scratch_policy(self, request):
                return "scoped"

            def _resolve_objects(self, objects):
                return list(objects or ["x"])

            def _produce(self, objects, request):
                seen["root"] = os.path.dirname(self._scratch_dir(request, "handoff"))
                return Payload(primary="p")

            def _deliver(self, payload, request):
                return {"ok": True}

        if ingest is not None:
            _B._ingest = ingest
        b = _B()
        b.logger.setLevel("CRITICAL")
        return b, seen

    def test_the_skeleton_discards_even_when_ingest_is_overridden(self):
        """The invariant is in ``_run``, so a return leg that skips ``super()``
        cannot leak the scratch -- ``blender_bridge`` is exactly such a leg."""
        br, seen = self._staging_bridge(
            ingest=lambda self, result, objects, payload, request: result
        )
        self.assertIsNotNone(br.send())
        self.addCleanup(shutil.rmtree, seen["root"], True)
        self.assertFalse(os.path.exists(seen["root"]))

    def test_a_return_leg_reporting_failure_keeps_the_scratch(self):
        """``_ingest`` -> ``None`` is a handled failure; leave it inspectable."""
        br, seen = self._staging_bridge(
            ingest=lambda self, result, objects, payload, request: None
        )
        self.assertIsNone(br.send())
        self.addCleanup(shutil.rmtree, seen["root"], True)
        self.assertTrue(os.path.isdir(seen["root"]))


class RunOutputTest(unittest.TestCase):
    """The steps a producer that writes a folder of files takes, whatever it writes:
    where they go, a model written and said, a sidecar written and said. Added:
    2026-12-23 (two bridges each wrote them)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

        class _B(HandoffBridge):
            payload_prefix = "ptk_output_test"

        self.bridge = _B()
        self.bridge.logger.setLevel("INFO")

    def test_a_run_writes_where_it_was_told_or_in_its_scratch(self):
        told = HandoffRequest(extras={"output_dir": str(self.tmp / "new" / "out"), "output_name": "hero"})
        self.assertEqual(self.bridge._run_output(told, "scene"), (str(self.tmp / "new" / "out"), "hero"))
        self.assertTrue((self.tmp / "new" / "out").is_dir())
        untold = HandoffRequest()
        folder, name = self.bridge._run_output(untold, "scene")
        self.addCleanup(shutil.rmtree, os.path.dirname(folder), True)
        self.assertEqual((os.path.isdir(folder), name), (True, "scene"))
        self.assertEqual(folder, self.bridge._scratch_dir(untold, "handoff"))
        # The deliverer reads the same two off the request.
        self.assertEqual((untold.extras["output_dir"], untold.extras["output_name"]), (folder, "scene"))

    def test_a_write_is_said_and_a_failed_one_stops_the_run(self):
        path = str(self.tmp / "a b.fbx")
        with self.assertLogs(self.bridge.logger, "INFO") as logs:
            self.assertTrue(self.bridge._write_model("FBX", path, lambda: Path(path).write_text("mesh")))
        self.assertIn("Exporting FBX", logs.output[0])
        self.assertIn("FBX written", logs.output[-1])
        self.assertIn(self.bridge.logger.log_link(path, "open", path=path), logs.output[-1])

        def broken():
            raise RuntimeError("the plug-in is not loaded")

        with self.assertLogs(self.bridge.logger, "ERROR") as logs:
            self.assertFalse(self.bridge._write_model("FBX", path, broken))
        self.assertIn("FBX export failed: the plug-in is not loaded", logs.output[0])

    def test_a_model_is_named_in_a_sentence_and_its_count_said_once(self):
        """Added: 2026-12-23 (four companion exports each worded the same three lines)"""
        path = str(self.tmp / "hero_source.fbx")
        with self.assertLogs(self.bridge.logger, "INFO") as logs:
            self.bridge._write_model("bake source", path, lambda: None, "2 object(s)")
            self.bridge._write_model("bake source", path, lambda: 1 / 0, "2 object(s)")
        said = [record.getMessage() for record in logs.records]
        self.assertEqual(said[0], "Exporting bake source (2 object(s)) ...")
        self.assertTrue(said[1].startswith("Bake source written: <a "), said[1])
        self.assertEqual(said[3], "Bake source export failed: division by zero")

    def test_a_sidecar_is_written_and_said(self):
        path = str(self.tmp / "hero.materials.json")
        with self.assertLogs(self.bridge.logger, "INFO") as logs:
            self.bridge._write_sidecar("Manifest", path, {"materials": {}})
        self.assertEqual(Path(path).read_text(encoding="utf-8").split(), ['{', '"materials":', '{}', '}'])
        self.assertIn("Manifest written", logs.output[0])
        self.assertIn(path, logs.output[0])

    def test_a_payload_is_the_model_written_and_the_sidecars_beside_it(self):
        """Added: 2026-12-24 (both hosts of one bridge wrote the same steps)"""
        request = HandoffRequest(extras={"output_dir": str(self.tmp), "output_name": "hero.v2"})
        with self.assertLogs(self.bridge.logger, "INFO") as logs:
            payload = self.bridge._model_payload(request, "scene", lambda path: Path(path).write_text("mesh"))
            told = self.bridge._add_sidecar(payload, "pairs", ".pairs.json", "Pairs", {"a": "b"})
        self.assertIs(told, payload)
        self.assertEqual(payload.primary, str(self.tmp / "hero.v2.fbx"))
        self.assertEqual(payload.extras, {"pairs": str(self.tmp / "hero.v2.pairs.json")})
        self.assertEqual(sorted(os.listdir(self.tmp)), ["hero.v2.fbx", "hero.v2.pairs.json"])
        self.assertEqual(
            [record.getMessage().split(":")[0] for record in logs.records],
            ["Exporting FBX ...", "FBX written", "Pairs written"],
        )
        with self.assertLogs(self.bridge.logger, "ERROR") as logs:
            self.assertIsNone(self.bridge._model_payload(request, "scene", lambda path: 1 / 0))
        self.assertIn("FBX export failed: division by zero", logs.output[0])


class _StubSaveBridge(_StubScriptBridge):
    """A stub bridge with BOTH routes wired: detached send + blocking save_as."""

    save_extensions = (".stub", ".stubb")

    def __init__(self, template_dir, launched, runs, **kw):
        # Set BEFORE super().__init__: that is where the mode->deliverer registry is
        # built, so a run_spec assigned afterwards would never be wired in.
        self.run_spec = ScriptLaunchSpec(
            app=AppSpec(name="StubApp"),
            template_dir=Path(template_dir),
            launch_args=lambda script: ["--headless", script],
            modes=(SAVE_AS,),
            timeout=42,
        )
        super().__init__(template_dir, launched, **kw)
        self._runs = runs

    def _scene_objects(self):
        return ["sceneA", "sceneB", "sceneC"]


class HandoffSaveAsTest(unittest.TestCase):
    """``save_as``: one export pipeline, delivered blocking, judged by the artifact.

    The point of the mode registry is that the SAME produce step feeds both routes --
    these pin that the blocking route reuses it rather than growing a second exporter.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "import.py").write_text(
            "BRIDGE_MODES = ('send_to',)\nFBX = r\"__FBX_PATH__\"\nSCALE = __SCALE__\n",
            encoding="utf-8",
        )
        (self.tmp / "_save_scene.py").write_text(
            "BRIDGE_MODES = ('save_as',)\n"
            'FBX = r"__FBX_PATH__"\n'
            'OUT = r"__OUT_FILE__"\n'
            "SCALE = __SCALE__\n",
            encoding="utf-8",
        )
        self.launched, self.runs = [], []

        # Stub the blocking runner: record the call, create the artifact it promised.
        self._orig_run = script_launch.ScriptRunDeliverer.run

        def _fake_run(
            app_exe, script_text, *, artifact, launch_args, timeout, env=None
        ):
            self.runs.append(
                {
                    "app": app_exe,
                    "script": script_text,
                    "artifact": artifact,
                    "args": list(launch_args("S.py")),
                    "timeout": timeout,
                    "env": env,
                }
            )
            Path(artifact).write_text("saved", encoding="utf-8")
            return ScriptRunResult(
                artifact=artifact,
                returncode=0,
                output="",
                duration=0.5,
                script_path="S.py",
            )

        script_launch.ScriptRunDeliverer.run = staticmethod(_fake_run)

    def tearDown(self):
        script_launch.ScriptRunDeliverer.run = staticmethod(self._orig_run)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _bridge(self):
        return _StubSaveBridge(self.tmp, self.launched, self.runs)

    def test_save_as_runs_headless_and_returns_the_artifact(self):
        br = self._bridge()
        out = self.tmp / "asset.stub"
        result = br.save_as(str(out))

        self.assertIsNotNone(result)
        self.assertEqual(result["mode"], SAVE_AS)
        self.assertEqual(result["template"], "_save_scene")
        self.assertEqual(Path(result["output"]), out)
        self.assertEqual(result["returncode"], 0)
        # Blocking route only -- nothing was launched detached.
        self.assertEqual(self.launched, [])
        self.assertEqual(len(self.runs), 1)
        self.assertEqual(self.runs[0]["args"], ["--headless", "S.py"])
        self.assertEqual(self.runs[0]["timeout"], 42)  # from the run spec

    def test_what_the_app_lost_is_said_and_returned(self):
        run = script_launch.ScriptRunDeliverer.run

        def lossy(*args, **options):
            result = run(*args, **options)
            result.output = "[WARNING] stub.engine.Engine: a volume was left out\n"
            return result

        script_launch.ScriptRunDeliverer.run = staticmethod(lossy)
        br = self._bridge()
        with self.assertLogs(br.logger, "WARNING") as logged:
            result = br.save_as(str(self.tmp / "asset.stub"))
        self.assertEqual(result["warnings"], ["a volume was left out"])
        self.assertIn("a volume was left out", logged.output[0])

    def test_a_blocking_run_leaves_no_payload(self):
        """The target has read it when the run returns; a failed one keeps it,
        to look at (2026-12-06: each save left its file for the age sweep)."""
        payloads = []

        class Bridge(_StubSaveBridge):
            def _produce(self, objects, request):
                payload = super()._produce(objects, request)
                path = self._make_payload_path(".fbx")
                Path(path).write_text("fbx", encoding="utf-8")
                Path(path + ".manifest.json").write_text("{}", encoding="utf-8")
                payloads.append(path)
                payload.primary = path
                return payload

        bridge = Bridge(self.tmp, self.launched, self.runs)
        self.assertIsNotNone(bridge.save_as(str(self.tmp / "kept.stub")))
        self.assertFalse(os.path.exists(payloads[-1]))
        self.assertFalse(os.path.exists(payloads[-1] + ".manifest.json"))

        def _failing(*args, **kwargs):
            raise RuntimeError("no artifact")

        script_launch.ScriptRunDeliverer.run = staticmethod(_failing)
        self.assertIsNone(bridge.save_as(str(self.tmp / "lost.stub")))
        self.assertTrue(os.path.exists(payloads[-1]))
        bridge._release_payload(payloads[-1])

    def _transfer_bridge(self):
        """A bridge whose export writes a file where the request asks for it."""

        class Bridge(_StubSaveBridge):
            scene_params = {"WHOLE": True}

            def _produce(self, objects, request):
                path = request.get("payload_path") or self._make_payload_path(".fbx")
                Path(path).write_text("fbx", encoding="utf-8")
                self.carried = (list(objects), dict(request.params))
                return Payload(primary=path)

        return Bridge(self.tmp, self.launched, self.runs)

    def test_a_transfer_file_is_written_with_no_app_started(self):
        """The payload alone, where it was asked for: any route's other half
        reads it, here or on another machine. Added: 2026-12-16"""
        bridge = self._transfer_bridge()
        out = self.tmp / "new folder" / "room"
        written = bridge.write_transfer(str(out), ["sceneB"])
        self.assertEqual(Path(written), self.tmp / "new folder" / "room.fbx")
        self.assertEqual(Path(written).read_text(encoding="utf-8"), "fbx")
        self.assertEqual(bridge.carried[0], ["sceneB"])
        self.assertEqual((self.launched, self.runs), ([], []))

    def test_a_whole_scene_carries_what_a_scene_holds(self):
        """``objects=None`` is the scene, on either route, with the bridge's
        ``scene_params`` over a hand-off's defaults; a given value still wins.
        Added: 2026-12-16 (File > Export wrote a scene with no animation)"""
        bridge = self._transfer_bridge()
        scene = ["sceneA", "sceneB", "sceneC"]
        bridge.write_transfer(str(self.tmp / "a.fbx"))
        self.assertEqual((bridge.carried[0], bridge.carried[1].get("WHOLE")), (scene, True))
        bridge.save_as(str(self.tmp / "a.stub"))
        self.assertEqual((bridge.carried[0], bridge.carried[1].get("WHOLE")), (scene, True))
        bridge.write_transfer(str(self.tmp / "a.fbx"), params={"WHOLE": False})
        self.assertIs(bridge.carried[1]["WHOLE"], False)
        bridge.save_as(str(self.tmp / "a.stub"), ["sceneA"])
        self.assertNotIn("WHOLE", bridge.carried[1])

    def test_a_transfer_file_that_fails_leaves_none(self):
        """Added: 2026-12-16"""
        bridge = self._transfer_bridge()
        out = self.tmp / "lost.fbx"

        def produce(objects, request):
            Path(request.get("payload_path")).write_text("half", encoding="utf-8")
            raise RuntimeError("no room")

        bridge._produce = produce
        self.assertIsNone(bridge.write_transfer(str(out), ["sceneA"]))
        self.assertEqual(list(self.tmp.glob("lost*")), [])

    def test_a_file_already_there_is_replaced_whole_or_not_at_all(self):
        """The payload takes the old file's place in one step: it is never
        copied onto it, which empties the old file before a byte of the new one
        is in (Windows moves onto an existing file by a copy)."""
        from unittest import mock

        bridge = self._transfer_bridge()
        out = self.tmp / "kept.fbx"
        out.write_text("before", encoding="utf-8")

        def broken(*_args, **_kwargs):
            raise OSError("the disk is full")

        with mock.patch("shutil.copyfileobj", broken), mock.patch("shutil.copyfile", broken):
            written = bridge.write_transfer(str(out), ["sceneA"])
        self.assertEqual(Path(written).read_text(encoding="utf-8"), "fbx")

    def test_a_stored_image_lies_beside_the_file(self):
        """One with no file of its own, in a folder by the file's name, and no other
        file is written. Added: 2026-12-16"""

        class Bridge(_StubSaveBridge):
            def _produce(self, objects, request):
                stored = Path(request.get("media_dir")) / "stored.png"
                stored.parent.mkdir(parents=True, exist_ok=True)
                stored.write_bytes(b"image")
                Path(request.get("payload_path")).write_text("fbx", encoding="utf-8")
                return Payload(primary=request.get("payload_path"))

        out = self.tmp / "sent" / "room.fbx"
        written = Bridge(self.tmp, self.launched, self.runs).write_transfer(str(out), ["sceneA"])
        self.assertEqual(Path(written), out)
        self.assertEqual(sorted(entry.name for entry in out.parent.iterdir()), ["room.fbx", "room.media"])

    def test_out_file_is_substituted_into_the_template(self):
        import re

        br = self._bridge()
        out = self.tmp / "asset.stub"
        br.save_as(str(out))
        body = self.runs[0]["script"]
        staged = br.deliverers[SAVE_AS]._staging_path(str(out))
        # The template writes the STAGING sibling; the caller's path is the promotion
        # target, not what the child app is told to save.
        self.assertIn(f'OUT = r"{staged.replace(chr(92), "/")}"', body)
        self.assertIn("SCALE = 1.0", body)  # params ride along as usual
        self.assertFalse(re.findall(r"__[A-Z][A-Z0-9_]*__", body))  # all substituted

    def test_the_file_the_user_gets_is_named_beside_its_staging_sibling(self):
        """A save-mode script writes a hidden staging sibling (``__OUT_FILE__``),
        promoted on success, so what it named after its scene -- the folder its
        media goes to -- came out ``_asset_saving``. ``__ARTIFACT_FILE__`` is the
        file the user gets. Added: 2026-12-03"""
        (self.tmp / "_save_scene.py").write_text(
            "BRIDGE_MODES = ('save_as',)\n"
            'OUT = r"__OUT_FILE__"\n'
            'ARTIFACT = r"__ARTIFACT_FILE__"\n',
            encoding="utf-8",
        )
        br = self._bridge()
        out = self.tmp / "asset.stub"
        br.save_as(str(out))
        body = self.runs[0]["script"]
        self.assertIn(f'ARTIFACT = r"{str(out).replace(chr(92), "/")}"', body)
        self.assertNotIn("__ARTIFACT_FILE__", body)

    @unittest.skipUnless(sys.platform == "win32", "the ANSI code page is Windows'")
    def test_the_paths_a_template_is_handed_are_ones_maya_can_open(self):
        """Maya opens and saves through the ANSI code page: under a folder named in
        Cyrillic (outside cp1252) ``cmds.file`` said "An invalid path was specified" /
        "File not found". The payload and the output reach the template in their
        8.3 short form; the names the code page holds are kept."""
        import re

        root = Path(__file__).resolve().parent / "temp_tests" / f"sa {os.getpid()}"
        where = root / "Zoë ★"
        where.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, root, True)
        if not (AppLauncher._short_name(str(where)) or "").isascii():
            self.skipTest("no 8.3 short names on this volume")
        with mock.patch.dict(os.environ, {"PYTHONTK_TEMP_ROOT": str(where)}):
            result = self._bridge().save_as(str(where / "asset.stub"))
        self.assertIsNotNone(result)
        Path(result["payload"]).touch()  # gone with the run: one to compare with
        body = self.runs[0]["script"]
        fbx = re.search(r'FBX = r"(.*)"', body).group(1)
        out = re.search(r'OUT = r"(.*)"', body).group(1)
        for path in (fbx, out):  # "Zoë ★" is one component: its 8.3 name is ASCII
            self.assertTrue(path.isascii(), ascii(path))
        self.assertTrue(os.path.samefile(fbx, result["payload"]))
        self.assertTrue(os.path.samefile(os.path.dirname(out), where))
        self.assertEqual(os.path.basename(out), ".asset.saving.stub")

    def test_defaults_to_the_whole_scene_not_the_selection(self):
        """ "Save the scene as ..." is about the scene; ``send`` stays selection-first."""
        br = self._bridge()
        br.save_as(str(self.tmp / "asset.stub"))
        self.assertEqual(br.exported[-1][0], ("sceneA", "sceneB", "sceneC"))

        br.send(template="import", mode=SEND_TO)
        self.assertEqual(br.exported[-1][0], ("objA", "objB"))

    def test_explicit_objects_win(self):
        br = self._bridge()
        br.save_as(str(self.tmp / "asset.stub"), ["only", "these"])
        self.assertEqual(br.exported[-1][0], ("only", "these"))

    def test_bare_path_gets_the_default_extension(self):
        br = self._bridge()
        result = br.save_as(str(self.tmp / "asset"))
        self.assertTrue(result["output"].endswith(".stub"))
        # An accepted alternative extension is left alone.
        result = br.save_as(str(self.tmp / "asset.stubb"))
        self.assertTrue(result["output"].endswith(".stubb"))

    def test_timeout_override_reaches_the_runner(self):
        br = self._bridge()
        br.save_as(str(self.tmp / "asset.stub"), timeout=7)
        self.assertEqual(self.runs[0]["timeout"], 7)

    def test_missing_artifact_is_a_handled_failure(self):
        """A raising runner is reported, never propagated at the caller."""
        br = self._bridge()

        def _boom(*a, **kw):
            raise RuntimeError("no artifact")

        script_launch.ScriptRunDeliverer.run = staticmethod(_boom)
        self.assertIsNone(br.save_as(str(self.tmp / "asset.stub")))

    def test_a_failed_run_leaves_no_staging_file_behind(self):
        """An EMPTY artifact is a failure the runner reports WITHOUT removing, and a
        timeout kills the child mid-write -- neither may litter the output folder."""
        br = self._bridge()
        out = self.tmp / "asset.stub"
        staging = Path(br.deliverers[SAVE_AS]._staging_path(str(out)))

        def _half_written(app_exe, script_text, *, artifact, **kw):
            Path(artifact).write_text("", encoding="utf-8")  # empty == failure
            raise RuntimeError("did not produce the expected artifact")

        script_launch.ScriptRunDeliverer.run = staticmethod(_half_written)
        self.assertIsNone(br.save_as(str(out)))
        self.assertFalse(staging.exists(), "staging file left in the output folder")

    def test_a_save_is_written_beside_its_output_and_renamed_last(self):
        """An app that died part way through its save left a non-empty staging
        file: the run counted as finished, and the user's scene was replaced by a
        truncated one (the exit code is advisory: a DCC crashes in teardown after
        a good save). The template writes ``__OUT_PART__``, a sibling with the
        same extension, and renames it to ``__OUT_FILE__`` last, so the artifact
        exists only once the save finished. Added: 2026-12-09"""
        import re

        (self.tmp / "_save_scene.py").write_text(
            "BRIDGE_MODES = ('save_as',)\n"
            'OUT = r"__OUT_FILE__"\n'
            'PART = r"__OUT_PART__"\n',
            encoding="utf-8",
        )
        br = self._bridge()
        out = self.tmp / "asset.stub"
        br.save_as(str(out))
        deliverer = br.deliverers[SAVE_AS]
        part = deliverer._partial_path(deliverer._staging_path(str(out)))
        self.assertEqual(Path(part).parent, out.parent)
        self.assertTrue(part.endswith(".stub"), "templates branch on the extension")
        body = self.runs[0]["script"]
        self.assertIn(f'PART = r"{part.replace(chr(92), "/")}"', body)
        self.assertFalse(re.findall(r"__[A-Z][A-Z0-9_]*__", body))

    def test_a_run_that_dies_mid_save_keeps_the_users_file_and_no_part(self):
        """The child wrote part of its save and died before the rename: no
        artifact, so the run failed, the user's file stands, and the part is
        not left in the output folder. Added: 2026-12-09"""
        br = self._bridge()
        out = self.tmp / "asset.stub"
        out.write_text("PRECIOUS", encoding="utf-8")
        deliverer = br.deliverers[SAVE_AS]
        part = Path(deliverer._partial_path(deliverer._staging_path(str(out))))

        def _died_mid_save(app_exe, script_text, *, artifact, **kw):
            part.write_bytes(b"x" * 20)
            raise RuntimeError("did not produce the expected artifact (exit code 3)")

        script_launch.ScriptRunDeliverer.run = staticmethod(_died_mid_save)
        self.assertIsNone(br.save_as(str(out)))
        self.assertEqual(out.read_text(encoding="utf-8"), "PRECIOUS")
        self.assertFalse(part.exists(), "a partial save left in the output folder")

    def test_a_failed_promotion_keeps_the_result(self):
        """If only the RENAME fails, the scene is written -- discarding it would throw
        away the run the user waited for; it is kept and named in the error."""
        br = self._bridge()
        out = self.tmp / "asset.stub"
        staging = Path(br.deliverers[SAVE_AS]._staging_path(str(out)))

        orig_replace = os.replace
        os.replace = lambda *a, **kw: (_ for _ in ()).throw(
            OSError("target is locked")
        )
        try:
            self.assertIsNone(br.save_as(str(out)))
        finally:
            os.replace = orig_replace
        self.assertTrue(staging.is_file(), "the written scene was discarded")

    def test_a_failed_save_leaves_an_existing_file_intact(self):
        """The runner CLEARS the artifact path first, so a save-over must be staged.

        Without staging, "save over my scene" would destroy the previous file the
        moment the target app failed for any reason.
        """
        br = self._bridge()
        out = self.tmp / "asset.stub"
        out.write_text("PRECIOUS", encoding="utf-8")

        def _boom(*a, **kw):
            raise RuntimeError("target app died")

        script_launch.ScriptRunDeliverer.run = staticmethod(_boom)
        self.assertIsNone(br.save_as(str(out)))
        self.assertEqual(out.read_text(encoding="utf-8"), "PRECIOUS")

    def test_the_staging_sibling_keeps_the_extension_and_is_promoted(self):
        """Templates branch on the extension (``.mb`` -> mayaBinary), so it must survive."""
        out_dir = Path(os.path.abspath(os.sep)) / "out"  # C:\out, or /out
        staging = script_launch.ScriptRunDeliverer._staging_path(
            str(out_dir / "asset.mb")
        )
        self.assertTrue(staging.endswith(".mb"))
        self.assertEqual(Path(staging).parent, out_dir)
        self.assertNotEqual(Path(staging).name, "asset.mb")

        br = self._bridge()
        out = self.tmp / "asset.stub"
        self.assertIsNotNone(br.save_as(str(out)))
        # The child wrote the sibling; the caller sees only the promoted final file.
        self.assertEqual(
            self.runs[0]["artifact"], br.deliverers[SAVE_AS]._staging_path(str(out))
        )
        self.assertTrue(out.is_file())
        self.assertFalse(Path(self.runs[0]["artifact"]).exists())

    def test_send_only_bridge_reports_instead_of_raising(self):
        br = _StubScriptBridge(self.tmp, self.launched)  # no run_spec
        self.assertIsNone(br.save_as(str(self.tmp / "asset.stub")))
        self.assertEqual(self.runs, [])

    def test_modes_dispatch_to_distinct_deliverers(self):
        br = self._bridge()
        self.assertIsInstance(br.deliverers[SEND_TO], script_launch.ScriptLaunchDeliverer)
        self.assertIsInstance(br.deliverers[SAVE_AS], script_launch.ScriptRunDeliverer)
        # An unregistered mode falls back to the default strategy (back-compat).
        self.assertIs(br._deliverer_for(HandoffRequest(mode="other")), br.deliverer)

    def test_registry_is_instance_owned(self):
        """A class-level dict would leak one bridge's strategies into every other."""
        first, second = self._bridge(), self._bridge()
        self.assertIsNot(first.deliverers, second.deliverers)
        # The class default is None, not a shared {}: a mutable default would be the
        # one object every non-rebinding subclass mutates in place.
        self.assertIsNone(HandoffBridge.deliverers)

    def test_unregistered_mode_map_is_not_a_shared_mutable(self):
        """A bridge that never rebinds `deliverers` must not write to a shared dict."""

        class _Bare(HandoffBridge):
            deliverer = None

            def _resolve_objects(self, objects):
                return list(objects or [])

            def _produce(self, objects, request):
                return Payload(primary="x")

        # Reading through the None default must not materialize a class-level dict.
        self.assertIsNone(_Bare()._deliverer_for(HandoffRequest(mode=SEND_TO)))
        self.assertIsNone(HandoffBridge.deliverers)
        self.assertIsNone(_Bare.deliverers)

    def test_save_as_rejects_a_template_that_does_not_declare_the_mode(self):
        br = self._bridge()
        self.assertIsNone(br.save_as(str(self.tmp / "a.stub"), template="import"))
        self.assertEqual(self.runs, [])
        self.assertEqual(br.exported, [])  # aborted in preflight, before exporting


class _StubRoundTripBridge(_StubScriptBridge):
    """A stub bridge with the ROUND-TRIP route wired: run headless, then ingest."""

    def __init__(self, template_dir, launched, **kw):
        # Before super().__init__ — that is where the mode->deliverer registry is built.
        self.run_spec = ScriptLaunchSpec(
            app=AppSpec(name="StubApp"),
            template_dir=Path(template_dir),
            launch_args=lambda script: ["-cfi", script],
            modes=(ROUND_TRIP,),
            timeout=11,
        )
        super().__init__(template_dir, launched, **kw)
        self.ingested = []

    def _ingest(self, result, objects, payload, request):
        # What a real bridge does here: read result["output"], transfer onto
        # `objects`, clean up. The stub just records that it was handed both.
        self.ingested.append((dict(result), list(objects), payload.primary))
        return {**result, "transferred": len(objects)}


class HandoffRoundTripTest(unittest.TestCase):
    """The inbound axis: deliver blocking, then bring the result back.

    The whole point of ROUND_TRIP being a *mode* is that it reuses the one produce
    step; these pin that, and the ingest that sets it apart from save_as.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "import.py").write_text(
            "BRIDGE_MODES = ('send_to',)\nFBX = r\"__FBX_PATH__\"\nSCALE = __SCALE__\n",
            encoding="utf-8",
        )
        (self.tmp / "unwrap.py").write_text(
            "BRIDGE_MODES = ('round_trip',)\n"
            'FBX = r"__FBX_PATH__"\n'
            'OUT = r"__OUT_FILE__"\n'
            "SCALE = __SCALE__\n",
            encoding="utf-8",
        )
        self.out = str(self.tmp / "unwrap.result")
        self.launched, self.runs = [], []
        self._orig_run = script_launch.ScriptRunDeliverer.run

        def _fake_run(
            app_exe,
            script_text,
            *,
            artifact,
            launch_args,
            timeout,
            env=None,
        ):
            self.runs.append(
                {
                    "artifact": artifact,
                    "timeout": timeout,
                    "args": list(launch_args("S.py")),
                    "script": script_text,
                }
            )
            # The target app writes its result.
            Path(artifact).write_text("unwrapped", encoding="utf-8")
            return ScriptRunResult(
                artifact=artifact,
                returncode=0,
                output="",
                duration=0.5,
                script_path="S.py",
            )

        script_launch.ScriptRunDeliverer.run = staticmethod(_fake_run)

    def tearDown(self):
        script_launch.ScriptRunDeliverer.run = staticmethod(self._orig_run)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _bridge(self):
        return _StubRoundTripBridge(self.tmp, self.launched)

    def test_round_trip_runs_headless_then_ingests(self):
        br = self._bridge()
        result = br.round_trip(objects=["a", "b"], template="unwrap", out=self.out)

        self.assertIsNotNone(result)
        self.assertEqual(result["mode"], ROUND_TRIP)
        self.assertEqual(result["transferred"], 2)  # _ingest ran and enriched
        self.assertEqual(self.launched, [])  # blocking route: nothing detached
        self.assertEqual(len(self.runs), 1)
        self.assertEqual(self.runs[0]["args"], ["-cfi", "S.py"])
        self.assertEqual(self.runs[0]["timeout"], 11)

    def test_ingest_receives_the_same_objects_produce_exported(self):
        """Pairing the result back onto the originals needs no extra bookkeeping."""
        br = self._bridge()
        br.round_trip(objects=["a", "b", "c"], template="unwrap", out=self.out)
        _result, objects, primary = br.ingested[0]
        self.assertEqual(objects, ["a", "b", "c"])
        self.assertEqual(tuple(br.exported[0][0]), ("a", "b", "c"))
        self.assertEqual(br.exported[0][1], primary)

    def test_a_failed_run_is_handled_and_never_ingests(self):
        br = self._bridge()

        def _boom(*a, **kw):
            raise RuntimeError("target app died")

        script_launch.ScriptRunDeliverer.run = staticmethod(_boom)
        self.assertIsNone(br.round_trip(objects=["a"], template="unwrap", out=self.out))
        self.assertEqual(br.ingested, [])

    def test_round_trip_rejects_a_template_that_does_not_declare_the_mode(self):
        br = self._bridge()
        self.assertIsNone(br.round_trip(objects=["a"], template="import", out=self.out))
        self.assertEqual(self.runs, [])
        self.assertEqual(br.exported, [])  # aborted in preflight, before exporting

    def test_a_bridge_without_the_spec_reports_instead_of_raising(self):
        br = _StubScriptBridge(self.tmp, self.launched)  # no run_spec
        self.assertIsNone(br.round_trip(template="unwrap", out=self.out))
        self.assertEqual(self.runs, [])

    def test_a_bridge_that_forgets_ingest_is_warned_not_silently_pointless(self):
        """The default identity ingest runs the target and throws the result away.

        Warned rather than refused: by the time it could be detected the target has
        already run, and discarding that to raise would be worse than reporting it.
        """

        class _NoIngest(_StubRoundTripBridge):
            pass

        _NoIngest._ingest = HandoffBridge._ingest  # undo the stub's override
        br = _NoIngest(self.tmp, self.launched)
        with self.assertLogs(br.logger, level="WARNING") as caught:
            result = br.round_trip(objects=["a"], template="unwrap", out=self.out)
        self.assertIsNotNone(result)  # the run still happened and is reported
        self.assertIn("_ingest", "\n".join(caught.output))

    def test_an_overriding_bridge_is_not_warned(self):
        br = self._bridge()  # _StubRoundTripBridge DOES override _ingest
        with self.assertNoLogs(br.logger, level="WARNING"):
            br.round_trip(objects=["a"], template="unwrap", out=self.out)

    def test_a_secondary_spec_that_forgets_modes_is_refused_at_construction(self):
        """ScriptLaunchSpec.modes defaults to (SEND_TO,) -- a secondary spec that
        omits it would REPLACE the interactive send deliverer, so send() would run
        the target headlessly and fail on a missing artifact with nothing pointing
        at the one-word omission. Registering a mode twice is a declaration bug."""

        class _Clashing(_StubScriptBridge):
            def __init__(self, template_dir, launched, **kw):
                self.run_spec = ScriptLaunchSpec(
                    app=AppSpec(name="StubApp"),
                    template_dir=Path(template_dir),
                    launch_args=lambda s: [s],
                    # modes= omitted on purpose -> defaults to (SEND_TO,)
                )
                super().__init__(template_dir, launched, **kw)

        with self.assertRaises(ValueError) as ctx:
            _Clashing(self.tmp, self.launched)
        self.assertIn("run_spec", str(ctx.exception))
        self.assertIn(SEND_TO, str(ctx.exception))

    def test_default_ingest_is_the_identity_for_one_way_bridges(self):
        """A send-only bridge must pay nothing for the step existing."""
        br = _StubScriptBridge(self.tmp, self.launched)
        delivered = {"script": "s", "template": "import"}
        self.assertIs(
            br._ingest(delivered, ["a"], Payload(primary="p"), HandoffRequest()),
            delivered,
        )


class RoundTripArtifactShapeTest(unittest.TestCase):
    """A round trip's target writes a NEW artifact to re-ingest, on ``run_spec``.

    mayatk's lightmap bake returns a manifest. It lands the result back in the HOST,
    which is what the mode means -- so one spec serves both blocking modes, or the bake
    is forced to advertise itself as ``save_as`` and tell the artist to go find a file
    that is deliberately never kept.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "bake.py").write_text(
            "BRIDGE_MODES = ('round_trip',)\n"
            'FBX = r"__FBX_PATH__"\n'
            'OUT = r"__OUT_FILE__"\n'
            "SCALE = __SCALE__\n",
            encoding="utf-8",
        )
        self.launched, self.runs = [], []
        self._orig_run = script_launch.ScriptRunDeliverer.run

        def _fake_run(
            app_exe,
            script_text,
            *,
            artifact,
            launch_args,
            timeout,
            env=None,
        ):
            self.runs.append({"artifact": artifact})
            Path(artifact).write_text("{}", encoding="utf-8")
            return ScriptRunResult(
                artifact=artifact,
                returncode=0,
                output="",
                duration=0.5,
                script_path="S.py",
            )

        script_launch.ScriptRunDeliverer.run = staticmethod(_fake_run)

    def tearDown(self):
        script_launch.ScriptRunDeliverer.run = staticmethod(self._orig_run)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _bridge(self):
        tmp, launched, ingested = self.tmp, self.launched, []

        class _ArtifactRoundTripBridge(_StubScriptBridge):
            # ONE spec serving both blocking modes: identical machinery, and only the
            # destination of the artifact differs. Assigned before super().__init__,
            # which is where the mode->deliverer registry is built.
            def __init__(inner, **kw):
                inner.run_spec = ScriptLaunchSpec(
                    app=AppSpec(name="StubApp"),
                    template_dir=tmp,
                    launch_args=lambda script: ["-b", script],
                    modes=(SAVE_AS, ROUND_TRIP),
                )
                super().__init__(tmp, launched, **kw)

            def _ingest(inner, result, objects, payload, request):
                ingested.append(dict(result))
                return {**result, "reassembled": len(objects)}

        br = _ArtifactRoundTripBridge()
        br.ingested = ingested
        return br

    def test_round_trip_serves_an_artifact_writing_template(self):
        br = self._bridge()
        out = str(self.tmp / "bake.result.json")
        result = br.round_trip(objects=["a", "b"], template="bake", out=out)

        self.assertIsNotNone(result)
        self.assertEqual(result["mode"], ROUND_TRIP)
        self.assertEqual(result["output"], out)
        # Written to the staging sibling first, exactly like save_as.
        self.assertNotEqual(self.runs[0]["artifact"], out)
        # The return leg ran: that is the whole difference from save_as.
        self.assertEqual(result["reassembled"], 2)
        self.assertEqual(len(br.ingested), 1)

    def test_a_round_trip_names_the_file_its_target_writes(self):
        """The target writes a new file that _ingest reads, so a round trip with no
        *out* has nothing to read back: it is refused at the call, before any
        export or launch. Added: 2026-12-04"""
        br = self._bridge()
        with self.assertRaises(TypeError):
            br.round_trip(objects=["a"], template="bake")
        self.assertEqual(self.runs, [])

    def test_a_bridge_without_the_mode_refuses_and_says_where_to_declare_it(self):
        br = _StubScriptBridge(self.tmp, self.launched)  # send-only
        self.assertNotIn(ROUND_TRIP, br.deliverers)
        self.assertIsNone(br.round_trip(objects=["a"], template="bake", out=str(self.tmp / "r.json")))
        self.assertEqual(self.runs, [])

    def test_the_in_place_deliverer_is_a_moved_name(self):
        """``ScriptRoundTripDeliverer`` (the target editing the payload in place)
        had no caller and was removed: its root name says where a round trip is
        declared now. Added: 2026-12-04"""
        import pythontk as ptk
        from pythontk.core_utils.module_resolver import MovedNameError

        with self.assertRaises(MovedNameError) as caught:
            ptk.ScriptRoundTripDeliverer
        self.assertTrue(
            caught.exception.new_home.startswith("pythontk.ScriptRunDeliverer")
        )
        self.assertIn("ROUND_TRIP", caught.exception.new_home)
        self.assertEqual(caught.exception.version, "0.29.0")
        self.assertFalse(hasattr(script_launch, "ScriptRoundTripDeliverer"))

    def test_a_script_is_handed_the_targets_toolkit_and_the_one_landing(self):
        """Every script that lands a payload runs one text, under the lines that let
        the target import its toolkit; a bridge with none has none.
        Added: 2026-12-16"""
        self.assertIsNone(self._bridge().toolkit)
        br = self._bridge()
        br.target_package = "notoolkitofthisname"
        landing = self.tmp / "_landing.py"
        landing.write_text("LANDED = True\n", encoding="utf-8")
        context = br.toolkit_context(landing)
        self.assertTrue(context["LANDING"].endswith("LANDED = True\n"))
        held = {}
        exec(context["LANDING"], held)
        self.assertTrue(held["LANDED"])
        roots = br.toolkit.roots()
        self.assertEqual(set(roots), {"pythontk"}, "this session's own, for the landing's plain way")
        self.assertTrue(context["LANDING"].startswith(context["TOOLKITS"]))
        self.assertNotIn("sys.path", context["TOOLKITS"], "a folder offers the child all it holds")

    def test_a_template_states_what_it_writes(self):
        """Its extension, whether a person names the file and how long it may take:
        one home per template, for the panel and the bridge alike, the bridge's own
        where it says nothing. Added: 2026-12-16 (from mayatk's BlenderBridge)"""
        br = self._bridge()
        declared = type("Declared", (type(br),), {"spec": br.spec, "save_extensions": (".stub",)})
        self.assertEqual(declared.template_path("mine"), self.tmp / "mine.py")
        for text, expected in (
            ("", (".stub", "prompt", None)),
            ('BRIDGE_OUTPUT = ("auto",)\nBRIDGE_OUTPUT_EXT = (".maps.json",)\nBRIDGE_TIMEOUT = ("3600",)\n',
             (".maps.json", "auto", 3600.0)),
            ('BRIDGE_TIMEOUT = ("soon",)\n', (".stub", "prompt", None)),
        ):  # fmt: skip
            path = declared.template_path("mine")
            path.write_text(text, encoding="utf-8")
            read = (declared.template_output_ext, declared.template_output_mode, declared.template_timeout)
            self.assertEqual(tuple(ask(path) for ask in read), expected)

    def test_a_round_trip_spec_is_not_read(self):
        """A round trip is declared on ``run_spec``: a bridge that still sets
        ``round_trip_spec`` gets no deliverer from it, and ``round_trip`` says
        where to declare one. Added: 2026-12-04"""
        tmp, launched = self.tmp, self.launched

        class _Stale(_StubScriptBridge):
            def __init__(inner):
                inner.round_trip_spec = ScriptLaunchSpec(
                    app=AppSpec(name="StubApp"),
                    template_dir=tmp,
                    launch_args=lambda script: ["-b", script],
                    modes=(ROUND_TRIP,),
                )
                super().__init__(tmp, launched)

        br = _Stale()
        self.assertNotIn(ROUND_TRIP, br.deliverers)
        with self.assertLogs(br.logger, level="ERROR") as caught:
            self.assertIsNone(br.round_trip(objects=["a"], template="bake", out=str(self.tmp / "r.json")))
        said = "\n".join(record.getMessage() for record in caught.records)
        self.assertIn("run_spec", said)
        self.assertNotIn("round_trip_spec", said)
        self.assertEqual(self.runs, [])

    def test_the_combo_listing_covers_every_registered_mode(self):
        """A secondary spec's modes must reach the panel's (template, mode) listing.

        ``list_template_modes`` filters declarations against the allowed tuple and
        silently falls back to its FIRST entry, so listing only ``spec.modes`` relabels
        every blocking template as the interactive send -- which the panel then routes
        through ``send()``, leaving ``__OUT_FILE__`` empty and the run to fail minutes
        in. Read off the specs, with no bridge made: a panel lists before it has one.
        """
        br = self._bridge()
        self.assertEqual(br.modes, (SEND_TO, SAVE_AS, ROUND_TRIP))
        self.assertEqual(br.modes[0], SEND_TO)  # the lenient fallback is preserved
        declared = type("Declared", (type(br),), {"spec": br.spec, "run_spec": br.run_spec})
        self.assertEqual(declared.template_modes_allowed, (SEND_TO, SAVE_AS, ROUND_TRIP))
        self.assertIn(("bake", ROUND_TRIP), declared.list_template_modes())

        # A send-only bridge is unaffected: no secondary spec, no extra modes.
        self.assertEqual(_StubScriptBridge(self.tmp, self.launched).modes, (SEND_TO,))


if __name__ == "__main__":
    unittest.main()


class RigModeVocabularyTest(unittest.TestCase):
    """The rig-transfer mode is a hand-off vocabulary like the carrier: one
    spelling for every panel and every producer, declared once in pythontk."""

    def test_the_vocabulary_is_data_beside_the_carriers(self):
        from pythontk import RIG_MODE_PARAM, RIG_MODES

        self.assertEqual(RIG_MODE_PARAM, "RIG_MODE")
        self.assertEqual(RIG_MODES, ("rig", "bake", "raw"))

    def test_rig_is_first_because_first_is_what_an_undecided_request_gets(self):
        # Mirrors ``HandoffBridge.carriers[0]``: order is the default. 2026-12-20: an
        # undecided transfer baked every rig ("auto"); a bake is the caller's choice.
        from pythontk import RIG_MODES

        self.assertEqual(RIG_MODES[0], "rig")

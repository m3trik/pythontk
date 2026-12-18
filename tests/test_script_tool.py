# !/usr/bin/python
# coding=utf-8
"""Tests for a script's tool (``ptk.ScriptTool``): what a script a bridge runs
asks for by name in its header, found in the bridge's one table.

The bridge here is a stand-in wired to a fake launcher; the only I/O is real
files in a temp dir.
"""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pythontk as ptk
from pythontk.core_utils.handoff import script_launch


class Stamp:
    """A tool that marks the payload it is handed and the result it lands."""

    def __init__(self, bridge):
        self.bridge = bridge

    def produce(self, objects, request):
        payload = self.bridge._produce([*objects, "stamped"], request)
        self.bridge.seen.append(("produce", tuple(objects)))
        return payload

    def land(self, result, objects, payload, request):
        self.bridge.seen.append(("land", tuple(objects)))
        return dict(result, stamped=True)


class Polish(Stamp):
    """A tool with settings of its own: their values, their rows, and a token it
    works out for its script."""

    DEFAULTS = {"PASSES": 4, "POLISH_NAME": "_p"}

    @classmethod
    def rows(cls):
        return {"PASSES": ("a row", "Passes")}

    @classmethod
    def tokens(cls, values):
        return {"PASSES_TWICE": repr(values["PASSES"] * 2)}


class _Bridge(ptk.ScriptLaunchBridge):
    """Its ``spec`` is a subclass's, made for a test's own folder of scripts."""

    TOOLS = {"stamp": Stamp, "late": f"{__name__}:Stamp"}

    def __init__(self):
        super().__init__()
        self.app_path = "C:/fake/stubapp.exe"
        self.seen = []
        self.sent = []

    def _resolve_objects(self, objects):
        return list(objects or ["a"])

    def _produce(self, objects, request):
        path = self._make_payload_path(self.payload_extension(request))
        Path(path).write_text("payload", encoding="utf-8")
        self.sent.append(tuple(objects))
        return ptk.Payload(primary=path)


class _Case(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        launch = script_launch.AppLauncher.launch
        script_launch.AppLauncher.launch = staticmethod(lambda *a, **k: object())
        self.addCleanup(setattr, script_launch.AppLauncher, "launch", staticmethod(launch))
        self.script("plain", "# Mode: send_to\n")
        self.script("stamped", "# Mode: send_to\n# Tool: stamp\n")
        self.script("late", "# Mode: send_to\n# Tool: late\n")
        self.script("lost", "# Mode: send_to\n# Tool: polish\n")
        spec = ptk.ScriptLaunchSpec(
            app=ptk.AppSpec(name="StubApp"),
            template_dir=self.tmp,
            launch_args=lambda script: ["--run", script],
            payload_prefix="stub_to_app",
        )
        self.bridge = type("_Stub", (_Bridge,), {"spec": spec})()

    def script(self, name, header):
        (self.tmp / f"{name}.py").write_text(header + 'PAYLOAD = r"__FBX_PATH__"\n', encoding="utf-8")


class TestAScriptsTool(_Case):
    def test_a_script_that_names_none_runs_as_the_bridge_alone(self):
        tool = self.bridge.tool("plain")
        self.assertIsInstance(tool, ptk.PureScriptTool)
        self.assertIsInstance(tool, ptk.ScriptTool)
        result = self.bridge.send(["a"], template="plain")
        self.assertTrue(result)
        self.assertEqual(self.bridge.sent, [("a",)])
        self.assertEqual(self.bridge.seen, [])
        self.assertNotIn("stamped", result)

    def test_a_named_tool_shapes_the_payload_and_lands_the_result(self):
        result = self.bridge.send(["a"], template="stamped")
        self.assertEqual(self.bridge.sent, [("a", "stamped")], "the tool said what is sent")
        self.assertEqual(self.bridge.seen, [("produce", ("a",)), ("land", ("a",))])
        self.assertTrue(result["stamped"], "the tool took what came back")

    def test_a_tool_is_made_for_the_bridge_that_runs_its_script(self):
        tool = self.bridge.tool("stamped")
        self.assertIsInstance(tool, Stamp)
        self.assertIs(tool.bridge, self.bridge)
        self.assertIsInstance(tool, ptk.ScriptTool)

    def test_a_tool_named_by_its_module_is_imported_when_asked_for(self):
        self.assertIsInstance(self.bridge.tool("late"), Stamp)

    def test_an_unknown_tool_stops_the_run_before_anything_is_made(self):
        with self.assertLogs(self.bridge.logger, level="ERROR") as said:
            self.assertIsNone(self.bridge.send(["a"], template="lost"))
        self.assertEqual(self.bridge.sent, [], "refused before the payload is paid for")
        text = " ".join(said.output)
        for word in ("lost", "polish", "late", "stamp"):
            self.assertIn(word, text)

    def test_a_header_line_that_does_not_read_is_said_when_the_script_runs(self):
        self.script("typo", "# Mode: send_to\n# Timeout: soon\n")
        with self.assertLogs(self.bridge.logger, level="WARNING") as said:
            self.assertTrue(self.bridge.send(["a"], template="typo"))
        self.assertIn("typo.py, line 2", " ".join(said.output))

    def test_what_is_made_must_be_a_tool(self):
        self.bridge.TOOLS = {"stamp": lambda bridge: object()}
        with self.assertRaises(TypeError):
            self.bridge.tool("stamped")


class TestAToolsSettings(unittest.TestCase):
    """A tool's settings are the tool's: a bridge gathers those of the tools in
    its table, and holds none of them itself."""

    TABLE = {"stamp": Stamp, "polish": f"{__name__}:Polish"}

    def test_a_tool_brings_its_settings(self):
        self.assertEqual(ptk.ScriptTools.defaults(self.TABLE), {"PASSES": 4, "POLISH_NAME": "_p"})
        self.assertEqual(ptk.ScriptTools.rows(self.TABLE), {"PASSES": ("a row", "Passes")})
        self.assertEqual(ptk.ScriptTools.tokens(self.TABLE, {"PASSES": 3}), {"PASSES_TWICE": "6"})

    def test_a_tool_with_none_brings_none(self):
        table = {"stamp": Stamp}
        self.assertEqual(ptk.ScriptTools.defaults(table), {})
        self.assertEqual(ptk.ScriptTools.rows(table), {})
        self.assertEqual(ptk.ScriptTools.tokens(table, {"PASSES": 3}), {})
        self.assertEqual(ptk.ScriptTools.defaults({}), {})

    def test_the_tools_are_read_by_name(self):
        self.assertEqual(ptk.ScriptTools.kinds(self.TABLE), {"stamp": Stamp, "polish": Polish})

    def test_a_tool_may_not_declare_what_its_bridge_states(self):
        """A bridge's own settings stand beside its tools'; a key both state would
        silently be the tool's."""
        own = {"SCOPE": "all"}
        self.assertEqual(ptk.ScriptTools.defaults(self.TABLE, beside=own), {"SCOPE": "all", "PASSES": 4, "POLISH_NAME": "_p"})
        self.assertEqual(list(ptk.ScriptTools.rows(self.TABLE, beside={"SCOPE": "its row"})), ["SCOPE", "PASSES"])
        self.assertEqual(own, {"SCOPE": "all"}, "what is given is not changed")
        for gather in (ptk.ScriptTools.defaults, ptk.ScriptTools.rows):
            with self.assertRaises(ValueError) as said:
                gather(self.TABLE, beside={"PASSES": 1})
            for word in ("polish", "PASSES", "bridge"):
                self.assertIn(word, str(said.exception))

    def test_a_setting_has_one_owner(self):
        twice = {"polish": Polish, "again": type("Again", (Polish,), {})}
        with self.assertRaises(ValueError) as said:
            ptk.ScriptTools.defaults(twice)
        for word in ("polish", "again", "PASSES"):
            self.assertIn(word, str(said.exception))

    def test_a_bridge_answers_with_its_tools_settings(self):
        spec = ptk.ScriptLaunchSpec(app=ptk.AppSpec(name="StubApp"), template_dir=".", launch_args=lambda script: [script])
        bridge = type("_Polished", (_Bridge,), {"spec": spec, "TOOLS": self.TABLE})()
        self.assertEqual(bridge.params_defaults(), {"PASSES": 4, "POLISH_NAME": "_p"})
        self.assertEqual(bridge.merge_params({"PASSES": 9}), {"PASSES": 9, "POLISH_NAME": "_p"})
        self.assertEqual(bridge.render_context({"PASSES": 3}), {"PASSES": "3", "PASSES_TWICE": "6"}, "and its tools' tokens")
        self.assertEqual(type("_Bare", (_Bridge,), {"spec": spec, "TOOLS": {}})().params_defaults(), {})


class TestARoundTripsTool(_Case):
    """A round trip whose result nothing takes back runs for nothing, and is
    said: a script's tool is one of the two that can take it."""

    def setUp(self):
        super().setUp()
        self.script("back", "# Mode: round_trip\n# Tool: stamp\n")
        self.script("nowhere", "# Mode: round_trip\n")
        spec = ptk.ScriptLaunchSpec(
            app=ptk.AppSpec(name="StubApp"),
            template_dir=self.tmp,
            launch_args=lambda script: ["--headless", script],
            modes=(ptk.ROUND_TRIP,),
        )
        self.bridge = type("_Stub", (_Bridge,), {"spec": self.bridge.spec, "run_spec": spec})()
        self.bridge.app_path = "C:/fake/stubapp.exe"

        def run(app_exe, script_text, *, artifact, launch_args, timeout, env=None):
            Path(artifact).write_text("{}", encoding="utf-8")
            return ptk.ScriptRunResult(artifact=artifact, returncode=0, output="", duration=0.1, script_path="S.py")

        seam = script_launch.ScriptRunDeliverer.run
        script_launch.ScriptRunDeliverer.run = staticmethod(run)
        self.addCleanup(setattr, script_launch.ScriptRunDeliverer, "run", staticmethod(seam))
        self.out = str(self.tmp / "out.json")

    def test_a_tool_that_lands_the_result_is_not_warned(self):
        with self.assertNoLogs(self.bridge.logger, level="WARNING"):
            result = self.bridge.round_trip(["a"], template="back", out=self.out)
        self.assertTrue(result["stamped"])

    def test_what_comes_back_ends_as_its_script_declares(self):
        """The ending of a run's file is the script's to say: the bridge lists none of it."""
        self.script("mapped", "# Mode: round_trip\n# Tool: stamp\n# Extension: .maps.json\n")
        result = self.bridge.round_trip(["a"], template="mapped", out=str(self.tmp / "room"))
        self.assertTrue(result["output"].endswith("room.maps.json"), result["output"])

    def test_a_tool_is_read_from_the_folder_its_run_renders_from(self):
        """A bridge may keep the scripts of a blocking run in a folder of their own: the
        script that runs is the one whose header is read."""
        other = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, other, True)
        (other / "back.py").write_text('# Mode: round_trip\n# Tool: stamp\nPAYLOAD = r"__FBX_PATH__"\n', encoding="utf-8")
        self.script("back", "# Mode: send_to\n")  # the send's folder: one of that name, which names none
        run = ptk.ScriptLaunchSpec(
            app=ptk.AppSpec(name="StubApp"),
            template_dir=other,
            launch_args=lambda script: ["--headless", script],
            modes=(ptk.ROUND_TRIP,),
        )
        bridge = type("_Stub", (_Bridge,), {"spec": self.bridge.spec, "run_spec": run})()
        bridge.app_path = "C:/fake/stubapp.exe"
        with self.assertNoLogs(bridge.logger, level="WARNING"):
            result = bridge.round_trip(["a"], template="back", out=self.out)
        self.assertTrue(result["stamped"])

    def test_a_round_trip_nothing_takes_back_is_said(self):
        with self.assertLogs(self.bridge.logger, level="WARNING") as said:
            self.assertTrue(self.bridge.round_trip(["a"], template="nowhere", out=self.out))
        self.assertIn("discard its result", " ".join(said.output))


if __name__ == "__main__":
    unittest.main()

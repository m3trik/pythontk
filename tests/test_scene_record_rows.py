# !/usr/bin/python
# coding=utf-8
"""SceneRecords' host-facing rules: row resolution and stack-shaped records.

What each host wrote by hand until 2026-10-29 -- ``FbxUtils``' row
resolution (``_resolve_row``, ``producers``, ``stagers``; one rule now, logged
through the host's own logger) and ``BakeSessionStore``'s ``peek`` / ``pop``.
The rows themselves (``producer_rows``, ``stager_rows``) are pinned in
``test_scene_records.py``.
"""

import logging
import unittest
from unittest import mock

from pythontk import OperationCancelled
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords as SR

#: A class every interpreter has, so a row resolves without a host.
ROW = ("json", "JSONDecoder", "decode", "raw_decode")


class TestResolveRow(unittest.TestCase):
    def setUp(self):
        self.log = logging.getLogger("test_scene_record_rows")

    def test_a_row_resolves_to_its_class_methods(self):
        import json

        self.assertEqual(
            SR.resolve_row("Stager 'x'", *ROW, log=self.log),
            (json.JSONDecoder.decode, json.JSONDecoder.raw_decode),
        )

    def test_a_column_left_none_is_a_quiet_none(self):
        with mock.patch.object(self.log, "warning") as warning:
            resolved = SR.resolve_row("Stager 'x'", "json", "JSONDecoder", "decode", None, log=self.log)
        self.assertIsNone(resolved[1])
        warning.assert_not_called()

    def test_a_misspelt_method_warns_through_the_hosts_logger(self):
        with self.assertLogs(self.log, level="WARNING") as seen:
            resolved = SR.resolve_row("Producer for 'x'", "json", "JSONDecoder", "decod", log=self.log)
        self.assertEqual(resolved, (None,))
        self.assertIn("json.JSONDecoder.decod, which does not exist", seen.output[0])

    def test_an_uninstalled_subsystem_is_none_and_only_debug_logged(self):
        with self.assertLogs(self.log, level="DEBUG") as seen:
            self.assertIsNone(SR.resolve_row("Hook 'x'", "no.such.module", "X", "y", log=self.log))
        self.assertTrue(all(line.startswith("DEBUG") for line in seen.output))
        # A package above the row's module that is not there: the same.
        missing = ModuleNotFoundError("No module named 'tool_c'", name="tool_c")
        with mock.patch("importlib.import_module", side_effect=missing):
            with self.assertLogs(self.log, level="DEBUG") as seen:
                self.assertIsNone(SR.resolve_row("Hook 'x'", "tool_c.sub.records", "X", "y", log=self.log))
        self.assertTrue(all(line.startswith("DEBUG") for line in seen.output))

    def test_an_installed_module_that_fails_to_load_warns_once(self):
        """Only a module that is not there -- the row's, or a package above
        it -- is an uninstalled subsystem. An installed one that fails to load
        (a syntax error, a broken import of its own, a class it lacks)
        stopped shipping its record with a DEBUG line alone: it warns, naming
        the module and the error, once however often the row is resolved
        (every export resolves it again). Added: 2026-12-04"""
        cases = {
            "tool_a.records": SyntaxError("invalid syntax (records.py, line 3)"),
            "tool_b.records": ModuleNotFoundError("No module named 'numpy'", name="numpy"),
            # A name that only starts like the row's is no package above it.
            "tools_d.records": ModuleNotFoundError("No module named 'tool'", name="tool"),
        }
        for module, error in cases.items():
            with self.subTest(module=module), mock.patch(
                "importlib.import_module", side_effect=error
            ):
                with self.assertLogs(self.log, level="WARNING") as seen:
                    self.assertIsNone(SR.resolve_row("Producer for 'x'", module, "Owner", "produce", log=self.log))
                (line,) = seen.output
                self.assertIn(module, line)
                self.assertIn(str(error), line)
                with self.assertNoLogs(self.log, level="WARNING"):
                    self.assertIsNone(SR.resolve_row("Producer for 'x'", module, "Owner", "produce", log=self.log))
        with self.assertLogs(self.log, level="WARNING") as seen:
            self.assertIsNone(SR.resolve_row("Stager 'x'", "json", "NoSuchDecoder_e", "decode", log=self.log))
        self.assertIn("json", seen.output[0])
        self.assertIn("NoSuchDecoder_e", seen.output[0])


class TestResolvedTables(unittest.TestCase):
    def test_producers_resolve_and_narrow_and_skip_what_does_not_import(self):
        table = {
            SR.MATERIALS: ("json", "JSONDecoder", "decode"),
            SR.LIGHTMAPS: ("no.such.module", "X", "y"),
        }
        with mock.patch.object(SR, "registered_hooks", return_value={}):
            import json

            self.assertEqual(SR.resolved_producers(table, "maya"), {SR.MATERIALS: json.JSONDecoder.decode})
            self.assertEqual(SR.resolved_producers(table, "maya", only=["lightmaps"]), {})

    def test_stagers_keep_a_row_with_a_missing_method_and_drop_an_unimportable_one(self):
        table = {
            "fx": ROW,
            "typo": ("json", "JSONDecoder", "decode", "finsh"),
            "gone": ("no.such.module", "X", "prepare", None),
        }
        with mock.patch.object(SR, "registered_hooks", return_value={}):
            with self.assertLogs(level="WARNING"):
                stagers = SR.resolved_stagers(table, "maya")
        self.assertEqual(sorted(stagers), ["fx", "typo"])
        self.assertIsNone(stagers["typo"][1])
        with mock.patch.object(SR, "registered_hooks", return_value={}):
            self.assertEqual(sorted(SR.resolved_stagers(table, "maya", names=["fx"])), ["fx"])

    def test_a_cancel_runs_every_finish_and_goes_on_up(self):
        """A cancel is no ``Exception``: raised in one stager's finish it left
        the ones after it prepared. Added: 2026-12-24"""
        ran = []

        def cancel():
            raise OperationCancelled("Esc")

        table = {
            "a": (None, lambda: ran.append("a")),
            "b": (cancel, cancel),
            "c": (None, lambda: ran.append("c")),
        }
        standing = set()
        with self.assertRaises(OperationCancelled):
            SR.run_stagers("prepare", table, standing=standing)
        self.assertEqual(standing, {"a", "b", "c"}, "for the finish that must follow")
        with self.assertRaises(OperationCancelled):
            SR.run_stagers("finish", table, standing=standing)
        self.assertEqual((ran, standing), (["c", "a"], set()))

    def test_a_finish_a_cancel_stopped_is_run_again_for_what_it_left(self):
        """A cancel inside a stager's finish left what it had not put back yet as
        the write had it, until another write. Added: 2026-12-24"""
        held, back = ["one", "two", "three"], []

        def finish():
            while held:
                if held[0] == "two" and "stopped" not in back:
                    back.append("stopped")
                    raise KeyboardInterrupt
                back.append(held.pop(0))

        with self.assertRaises(KeyboardInterrupt):
            SR.run_stagers("finish", {"a": (None, finish)})
        self.assertEqual((held, back), ([], ["one", "stopped", "two", "three"]))

        # One canceled again is left at that; a failure is no cancel.
        ran = []

        def cancel():
            ran.append("cancel")
            raise OperationCancelled("Esc")

        def fails():
            ran.append("fails")
            raise RuntimeError("no node")

        log = logging.getLogger("test_scene_record_rows")
        with self.assertLogs(log, level="WARNING"), self.assertRaises(OperationCancelled):
            SR.run_stagers("finish", {"a": (None, fails), "b": (None, cancel)}, log=log)
        self.assertEqual(ran, ["cancel", "cancel", "fails"])

    def test_the_stagers_prepare_in_order_and_finish_in_reverse(self):
        """Added: 2026-12-23"""
        ran = []

        def both(name):
            return tuple(lambda phase=phase: ran.append((phase, name)) for phase in ("prepare", "finish"))

        table = {"a": both("a"), "one_way": (both("one_way")[0], None), "b": both("b")}
        SR.run_stagers("prepare", table)
        self.assertEqual(ran, [("prepare", "a"), ("prepare", "one_way"), ("prepare", "b")])
        ran.clear()
        SR.run_stagers("finish", table)
        self.assertEqual(ran, [("finish", "b"), ("finish", "a")])

    def test_a_stager_that_fails_is_named_and_blocks_no_other(self):
        """Added: 2026-12-23"""
        ran = []

        def fails():
            raise RuntimeError("no node")

        log = logging.getLogger("test_scene_record_rows")
        with self.assertLogs(log, level="WARNING") as seen:
            SR.run_stagers("prepare", {"a": (fails, None), "b": (lambda: ran.append("b"), None)}, log=log)
        self.assertEqual(ran, ["b"])
        self.assertIn("Export stager 'a' failed to prepare.", seen.output[0])

    def test_a_staged_block_finishes_exactly_the_stagers_it_prepared(self):
        """One another holder prepared stays prepared: its finish is its
        holder's, else a preview came back up under the exporter that had
        stood it down.
        Added: 2026-12-24"""
        ran, standing = [], set()

        def both(name):
            return tuple(lambda phase=phase: ran.append(f"{phase} {name}") for phase in ("prepare", "finish"))

        table = {"a": both("a"), "b": both("b"), "c": both("c")}
        SR.run_stagers("prepare", {"b": table["b"]}, standing=standing)
        self.assertEqual(standing, {"b"})
        ran.clear()
        with self.assertRaises(ValueError):
            with SR.staged(table, standing):
                self.assertEqual(ran, ["prepare a", "prepare c"])
                self.assertEqual(standing, {"a", "b", "c"})
                with SR.staged(table, standing):  # nested: the outer block holds them all
                    ran.clear()
                self.assertEqual(ran, [])
                raise ValueError("the block fails")
        self.assertEqual(ran, ["finish c", "finish a"])
        self.assertEqual(standing, {"b"})
        SR.run_stagers("finish", table, standing=standing)
        self.assertEqual(standing, set())


class TestStackEntries(unittest.TestCase):
    """A record of ``{"id": ...}`` entries, oldest first (``SMART_BAKE_SESSIONS``)."""

    def stack(self):
        return [{"id": "a", "n": 1}, {"id": "b", "n": 2}, {"id": "a", "n": 3}]

    def test_peek_reads_the_latest_or_the_latest_with_an_id(self):
        stack = self.stack()
        self.assertEqual(SR.peek_entry(stack)["n"], 3)
        self.assertEqual(SR.peek_entry(stack, "b")["n"], 2)
        self.assertEqual(SR.peek_entry(stack, "a")["n"], 3)
        self.assertIsNone(SR.peek_entry(stack, "z"))
        self.assertIsNone(SR.peek_entry([]))
        self.assertEqual(stack, self.stack(), "a peek takes nothing")

    def test_pop_takes_what_peek_reads_and_nothing_when_none_matches(self):
        stack = self.stack()
        self.assertEqual(SR.pop_entry(stack, "a")["n"], 3)
        self.assertEqual([e["n"] for e in stack], [1, 2])
        self.assertIsNone(SR.pop_entry(stack, "z"))
        self.assertEqual([e["n"] for e in stack], [1, 2])
        self.assertEqual(SR.pop_entry(stack)["n"], 2)
        self.assertIsNone(SR.pop_entry([]))


if __name__ == "__main__":
    unittest.main()

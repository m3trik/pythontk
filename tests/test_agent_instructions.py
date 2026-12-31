# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.core_utils.agent_instructions: AgentInstructions (check, sync,
init, measure, duplicates, coverage, section) and the pack hook it writes."""

import codecs
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pythontk import AgentInstructions, OpContext

A = AgentInstructions

#: The hook sync wrote before it ran without a shell and skipped what it cannot
#: read: a repo holding it is sync's own, and is brought up to date.
EARLIER_HOOK = r'''"""Claude Code SessionStart hook, written by pythontk's AgentInstructions.sync
(edit its template, not this copy): adds this codebase's agent packs to a session
rooted here, but none a CLAUDE.md above already imports (a workspace root's stub
imports its own, and Claude Code loads it in every session below it)."""
import json
from pathlib import Path

LIMIT = 10000
here = Path(__file__).resolve().parent
provided = set()
for parent in here.parent.parents:
    stub = parent / "CLAUDE.md"
    lines = stub.read_text(encoding="utf-8-sig", errors="replace").splitlines() if stub.is_file() else []
    for line in lines:
        ref = Path(line.strip()[1:])
        if line.startswith("@") and ref.parent.as_posix().endswith(".agents/packs"):
            provided.add(ref.name)
packs = sorted((here / "packs").glob("*.md"))
text = "\n\n".join(p.read_text(encoding="utf-8") for p in packs if p.name not in provided)
if text.strip():
    out = {"hookEventName": "SessionStart", "additionalContext": text[:LIMIT]}
    print(json.dumps({"hookSpecificOutput": out}))
'''

#: How sync registered the hook before: a shell string PowerShell cannot run.
SHELL_ENTRY = {
    "type": "command",
    "command": 'python "$CLAUDE_PROJECT_DIR/.agents/session_hook.py"'
    ' || python3 "$CLAUDE_PROJECT_DIR/.agents/session_hook.py"',
    "timeout": 10,
}


class _Tree(unittest.TestCase):
    """A temporary tree: a packs source and a repo whose CLAUDE.md holds rules."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        # Resolved: the plan names every file resolved, and a TEMP spelled
        # with 8.3 short names (a Windows runner's RUNNER~1) differs.
        self.base = Path(self._tmp.name).resolve()
        self.source = self.base / "packs_source"
        self.source.mkdir()
        (self.source / "principles.md").write_text(
            "# Principles\n- Adopt before building.\n", encoding="utf-8"
        )
        (self.source / "python.md").write_text(
            "# Python\n- Lazy imports.\n", encoding="utf-8"
        )
        self.repo = self.base / "repo"
        (self.repo / "sub").mkdir(parents=True)
        self.write("repo/CLAUDE.md", "# repo\n\n- Keep the repo tidy (§3).\n")
        self.write("repo/sub/CLAUDE.md", "# sub\n\n- Sub rules.\n")

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, relative: str, text: str) -> Path:
        path = self.base / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def read(self, relative: str) -> str:
        return (self.base / relative).read_text(encoding="utf-8")

    def codes(self, **kwargs):
        return sorted(
            {p["code"] for p in A.check(str(self.repo), **kwargs)["problems"]}
        )


class TestSync(_Tree):
    def test_a_dry_run_lists_every_write_and_writes_nothing(self):
        ctx = OpContext(dry_run=True)
        planned = A.sync(
            str(self.repo), str(self.source), packs=["principles"], ctx=ctx
        )["written"]
        self.assertIn(str(self.repo / "AGENTS.md"), planned)
        self.assertIn(str(self.repo / ".agents" / "packs" / "principles.md"), planned)
        self.assertTrue(all(c.kind == "write" for c in ctx.changes))
        self.assertFalse((self.repo / "AGENTS.md").exists())
        self.assertFalse((self.repo / ".agents").exists())

    def test_rules_move_to_agents_md_and_claude_md_becomes_the_stub(self):
        A.sync(str(self.repo))
        self.assertEqual(self.read("repo/CLAUDE.md"), "@AGENTS.md\n")
        self.assertEqual(self.read("repo/sub/CLAUDE.md"), "@AGENTS.md\n")
        self.assertIn("Keep the repo tidy", self.read("repo/AGENTS.md"))
        self.assertIn("Sub rules", self.read("repo/sub/AGENTS.md"))

    def test_a_repo_gets_its_packs_a_pointer_and_the_hook(self):
        A.sync(str(self.repo), str(self.source), packs=["python", "principles"])
        agents = self.read("repo/AGENTS.md")
        self.assertTrue(agents.startswith("# repo\n\n" + A.POINTER_BEGIN))
        self.assertIn("[principles](.agents/packs/principles.md) · [python]", agents)
        self.assertEqual(
            self.read("repo/.agents/packs/python.md"), "# Python\n- Lazy imports.\n"
        )
        self.assertEqual(self.read("repo/.agents/session_hook.py"), A.HOOK_SCRIPT)
        settings = json.loads(self.read("repo/.claude/settings.json"))
        (entry,) = settings["hooks"]["SessionStart"][0]["hooks"]
        self.assertEqual(entry["args"], [f"${{CLAUDE_PROJECT_DIR}}/{A.HOOK_FILE}"])
        self.assertEqual(self.read("repo/CLAUDE.md"), "@AGENTS.md\n")
        self.assertEqual(self.codes(source=str(self.source)), [])

    def test_a_second_sync_changes_nothing_and_keeps_other_settings(self):
        self.write(
            "repo/.claude/settings.json",
            json.dumps({"permissions": {"allow": ["Read"]}}),
        )
        A.sync(str(self.repo), str(self.source), packs=["principles"])
        first = {
            p: p.read_text(encoding="utf-8")
            for p in self.repo.rglob("*")
            if p.is_file()
        }
        self.assertEqual(A.sync(str(self.repo), str(self.source))["written"], [])
        second = {
            p: p.read_text(encoding="utf-8")
            for p in self.repo.rglob("*")
            if p.is_file()
        }
        self.assertEqual(first, second)
        settings = json.loads(self.read("repo/.claude/settings.json"))
        self.assertEqual(settings["permissions"], {"allow": ["Read"]})
        self.assertEqual(len(settings["hooks"]["SessionStart"]), 1)

    def test_a_settings_file_keeps_its_indent_and_its_letters(self):
        # The file is the codebase's own: the hook goes in, and nothing else is restyled.
        self.write("repo/.claude/settings.json", '{\n    "note": "a · b",\n    "env": {\n        "A": "1"\n    }\n}\n')
        A.sync(str(self.repo), str(self.source), packs=["principles"])
        text = self.read("repo/.claude/settings.json")
        self.assertTrue(text.startswith('{\n    "note": "a · b",\n    "env": {\n        "A": "1"\n    },\n    "hooks": {'), text)
        self.assertIn(A.HOOK_FILE, text)

    def test_a_root_that_is_no_folder_is_refused_and_never_made(self):
        missing = self.base / "typo" / "repo"
        with self.assertRaises(ValueError):
            A.sync(str(missing), str(self.source), packs=["principles"])
        with self.assertRaises(ValueError):
            A.init(str(missing))
        self.assertFalse(missing.parent.exists())

    def test_a_path_scoped_pack_is_a_rule_and_skips_the_hook_and_the_imports(self):
        (self.source / "csharp.md").write_text(
            '---\npaths:\n  - "**/*.cs"\n---\n# C#\n- Seal it.\n', encoding="utf-8"
        )
        A.sync(str(self.repo), str(self.source), packs=["csharp", "principles"])
        self.assertTrue((self.repo / ".claude/rules/csharp.md").is_file())
        self.assertFalse((self.repo / ".agents/packs/csharp.md").exists())
        self.assertIn("[csharp](.claude/rules/csharp.md)", self.read("repo/AGENTS.md"))
        self.assertEqual(self.codes(source=str(self.source)), [])
        A.sync(
            str(self.base),
            str(self.source),
            packs=["csharp", "principles"],
            mode="import",
        )
        self.assertEqual(
            self.read("CLAUDE.md"), "@AGENTS.md\n@.agents/packs/principles.md\n"
        )
        launch = [Path(i["path"]).name for i in A.measure(str(self.repo))["launch"]]
        self.assertNotIn("csharp.md", launch)
        touched = A.measure(str(self.repo), [str(self.repo / "src" / "a.cs")])[
            "touched"
        ]
        self.assertIn("csharp.md", [Path(i["path"]).name for i in touched])

    def test_a_pack_that_becomes_path_scoped_moves(self):
        A.sync(str(self.repo), str(self.source), packs=["python"])
        (self.source / "python.md").write_text(
            '---\npaths: ["**/*.py"]\n---\n# Python\n', encoding="utf-8"
        )
        result = A.sync(str(self.repo), str(self.source))
        self.assertEqual(
            result["removed"], [str(self.repo / ".agents/packs/python.md")]
        )
        self.assertTrue((self.repo / ".claude/rules/python.md").is_file())
        self.assertEqual(self.codes(source=str(self.source)), [])

    def test_a_file_already_gone_is_not_listed_as_removed(self):
        A.sync(str(self.repo), str(self.source), packs=["python"])
        (self.repo / ".agents/packs/python.md").unlink()
        (self.source / "python.md").write_text(
            '---\npaths: ["**/*.py"]\n---\n# Python\n', encoding="utf-8"
        )
        self.assertEqual(A.sync(str(self.repo), str(self.source))["removed"], [])

    def test_a_claude_md_that_is_not_utf8_is_refused_and_left_as_it_was(self):
        for encoding in ("cp1252", "utf-16"):
            raw = "# repo\n\n- Keep it tidy — always.\n".encode(encoding)
            (self.repo / "CLAUDE.md").write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "not UTF-8"):
                A.sync(str(self.repo))
            self.assertEqual((self.repo / "CLAUDE.md").read_bytes(), raw)
            self.assertFalse((self.repo / "AGENTS.md").exists())
            self.assertIn("encoding", self.codes())

    def test_a_stub_keeps_its_other_imports(self):
        A.sync(str(self.repo), str(self.source), packs=["principles"], mode="import")
        stub = "@AGENTS.md\n@.agents/packs/principles.md\n@notes.md\n"
        self.write("repo/CLAUDE.md", stub)
        self.assertEqual(self.codes(source=str(self.source), mode="import"), [])
        A.sync(str(self.repo), str(self.source), mode="import")
        self.assertEqual(self.read("repo/CLAUDE.md"), stub)
        A.sync(str(self.repo), str(self.source), mode="hook")  # a hook imports no packs
        self.assertEqual(self.read("repo/CLAUDE.md"), "@AGENTS.md\n@notes.md\n")

    def test_the_pointer_block_goes_in_and_leaves_the_rest_as_written(self):
        self.write("repo/CLAUDE.md", "# repo\n- rule\n```\na\n\n\nb\n```\n")
        A.sync(str(self.repo), str(self.source), packs=["principles"])
        agents = self.read("repo/AGENTS.md")
        self.assertTrue(agents.startswith("# repo\n\n" + A.POINTER_BEGIN))
        self.assertIn(A.POINTER_END + "\n\n- rule\n```\na\n\n\nb\n```\n", agents)

    def test_a_workspace_root_imports_its_packs_and_carries_no_hook(self):
        A.sync(str(self.repo), str(self.source), packs=["principles"], mode="import")
        self.assertEqual(
            self.read("repo/CLAUDE.md"), "@AGENTS.md\n@.agents/packs/principles.md\n"
        )
        self.assertFalse((self.repo / A.HOOK_FILE).exists())
        self.assertEqual(self.codes(source=str(self.source), mode="import"), [])

    def test_rules_in_both_files_are_merged_by_hand(self):
        self.write("repo/AGENTS.md", "# repo\n- other\n")
        with self.assertRaisesRegex(ValueError, "merge them by hand"):
            A.sync(str(self.repo))

    def test_a_folder_with_no_rules_and_no_packs_is_left_alone(self):
        empty = self.base / "empty"
        empty.mkdir()
        self.assertEqual(A.sync(str(empty))["written"], [])


class TestSyncLeavesWhatItDoesNotOwn(_Tree):
    """sync removes and rewrites only its own files, and refuses what it cannot read."""

    def test_a_pointer_link_outside_the_pack_folders_removes_nothing(self):
        A.sync(str(self.repo), str(self.source), packs=["principles"])
        mine = self.write("repo/docs/principles.md", "# my notes\n")
        outside = self.write("outside/principles.md", "# not the repo's\n")
        agents = self.read("repo/AGENTS.md")
        links = (
            "docs/principles.md",
            str(outside),
            outside.as_posix(),
            "../outside/principles.md",
        )
        for link in links:
            with self.subTest(link=link):
                self.write(
                    "repo/AGENTS.md",
                    agents.replace(".agents/packs/principles.md", link),
                )
                self.assertEqual(
                    A.sync(str(self.repo), str(self.source))["removed"], []
                )
                self.assertTrue(mine.is_file())
                self.assertTrue(outside.is_file())
                self.assertIn(
                    "[principles](.agents/packs/principles.md)",
                    self.read("repo/AGENTS.md"),
                )
        self.assertEqual(
            A.vendored(str(self.repo)), {"principles": ".agents/packs/principles.md"}
        )

    def test_a_pack_name_is_a_plain_name(self):
        for name in ("../principles", "a/b", "", "principles.md"):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "is not a pack name"),
            ):
                A.sync(str(self.repo), str(self.source), packs=[name])
        self.assertFalse((self.repo / "AGENTS.md").exists())

    def test_settings_or_a_pack_that_is_not_utf8_is_refused_and_left_as_it_was(self):
        A.sync(str(self.repo), str(self.source), packs=["principles"])
        settings = self.repo / A.SETTINGS
        vendored = self.repo / ".agents/packs/principles.md"
        origin = self.source / "principles.md"
        for path, raw in (
            (
                settings,
                json.dumps({"permissions": {"allow": ["Read"]}}).encode("utf-16"),
            ),
            (vendored, "# Principles — mine\n".encode("utf-16")),
            (origin, "# Principles — changed\n".encode("cp1252")),
        ):
            with self.subTest(path=path.name):
                before = {p: p.read_bytes() for p in (settings, vendored, origin)}
                path.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, "not UTF-8"):
                    A.sync(str(self.repo), str(self.source))
                self.assertEqual(path.read_bytes(), raw)
                self.assertIn("encoding", self.codes(source=str(self.source)))
                path.write_bytes(before[path])

    def test_a_rewritten_file_keeps_its_newlines_and_its_bom(self):
        (self.repo / "AGENTS.md").write_bytes(
            "﻿# repo\r\n\r\n- a rule\r\n".encode("utf-8")
        )
        (self.repo / "CLAUDE.md").write_bytes(b"@AGENTS.md\r\n")
        A.sync(str(self.repo), str(self.source), packs=["principles"])
        raw = (self.repo / "AGENTS.md").read_bytes()
        self.assertTrue(raw.startswith(codecs.BOM_UTF8))
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))  # every line ends CRLF
        self.assertIn(A.POINTER_END.encode("utf-8") + b"\r\n\r\n- a rule\r\n", raw)
        self.assertEqual((self.repo / "CLAUDE.md").read_bytes(), b"@AGENTS.md\r\n")
        self.assertEqual(self.codes(source=str(self.source)), [])
        self.assertEqual(A.sync(str(self.repo), str(self.source))["written"], [])

    def test_a_file_another_program_holds_for_a_moment_is_written_all_the_same(self):
        """Windows refuses a rename onto a file a sync client is reading."""
        A.sync(str(self.repo))
        real, refused = os.replace, []

        def replace(src, dst):
            if len(refused) < 2:
                refused.append(dst)
                held = PermissionError(13, "held by another process", str(dst))
                held.winerror = 32  # which only Windows takes as an argument
                raise held
            real(src, dst)

        with patch("os.replace", side_effect=replace), patch("time.sleep"):
            A.sync(str(self.repo), str(self.source), packs=["principles"])
        self.assertEqual(len(refused), 2)
        self.assertEqual(self.codes(source=str(self.source)), [])

    def test_a_write_that_cannot_finish_leaves_the_file_as_it_was(self):
        A.sync(str(self.repo))
        before = self.read("repo/AGENTS.md")
        with (
            patch("os.replace", side_effect=PermissionError("held")),
            self.assertRaises(PermissionError),
        ):
            A.sync(str(self.repo), str(self.source), packs=["principles"])
        self.assertEqual(self.read("repo/AGENTS.md"), before)
        self.assertEqual([p.name for p in self.base.rglob("*.part")], [])

    def test_a_hook_sync_did_not_write_is_refused_and_an_earlier_template_replaced(
        self,
    ):
        hook = self.write("repo/.agents/session_hook.py", "print('my own hook')\n")
        with self.assertRaisesRegex(ValueError, "not the hook sync writes"):
            A.sync(str(self.repo), str(self.source), packs=["principles"])
        self.assertEqual(hook.read_text(encoding="utf-8"), "print('my own hook')\n")
        self.assertFalse((self.repo / "AGENTS.md").exists())  # refused before any write
        hook.write_text(EARLIER_HOOK, encoding="utf-8")
        A.sync(str(self.repo), str(self.source), packs=["principles"])
        self.assertEqual(self.read("repo/.agents/session_hook.py"), A.HOOK_SCRIPT)

    def test_the_hook_runs_without_a_shell_and_the_shell_form_is_rewritten(self):
        A.sync(str(self.repo), str(self.source), packs=["principles"])
        settings = self.repo / A.SETTINGS
        (entry,) = json.loads(settings.read_text(encoding="utf-8"))["hooks"][
            "SessionStart"
        ][0]["hooks"]
        self.assertEqual(
            (entry["command"], entry["args"]),
            ("python", ["${CLAUDE_PROJECT_DIR}/.agents/session_hook.py"]),
        )
        self.write(
            "repo/.claude/settings.json",
            json.dumps({"hooks": {"SessionStart": [{"hooks": [SHELL_ENTRY]}]}}),
        )
        self.assertEqual(self.codes(source=str(self.source)), ["hook"])
        A.sync(str(self.repo), str(self.source))
        groups = json.loads(settings.read_text(encoding="utf-8"))["hooks"][
            "SessionStart"
        ]
        self.assertEqual([g["hooks"] for g in groups], [[entry]])
        self.assertEqual(self.codes(source=str(self.source)), [])


class TestCheck(_Tree):
    def test_each_break_is_reported_with_sync_as_its_fix(self):
        self.write(
            "repo/sub/AGENTS.md", "# sub\n@../other.md\n- Since 2026-01-02 we do x.\n"
        )
        self.write("repo/sub/CLAUDE.md", "# leftover rules\n")
        ctx = OpContext()
        A.check(
            str(self.repo),
            standard=str(self.write("std.md", "## 3. Naming\n")),
            ctx=ctx,
        )
        codes = sorted({i.code for i in ctx.issues})
        self.assertEqual(
            codes,
            [
                "instructions.agents_import",
                "instructions.churn",
                "instructions.convert",
                "instructions.stub",
            ],
        )
        fixes = {i.code: i.fix for i in ctx.issues}
        self.assertEqual(fixes["instructions.convert"].op, "instructions.sync")
        self.assertIsNone(fixes["instructions.agents_import"])

    def test_an_unresolved_section_citation_is_reported(self):
        A.sync(str(self.repo))
        standard = self.write("std.md", "## 1. Style\n")
        problems = A.check(str(self.repo), standard=str(standard))["problems"]
        self.assertEqual([p["code"] for p in problems], ["anchor"])
        self.assertIn("§3", problems[0]["message"])

    def test_drift_a_stale_pointer_and_a_missing_hook_are_reported(self):
        A.sync(str(self.repo), str(self.source), packs=["principles"])
        (self.source / "principles.md").write_text(
            "# Principles\n- Changed.\n", encoding="utf-8"
        )
        (self.repo / A.HOOK_FILE).unlink()
        self.write("repo/.agents/packs/python.md", "# Python\n")
        self.assertEqual(
            self.codes(source=str(self.source)), ["hook", "pack_drift", "pointer"]
        )
        A.sync(str(self.repo), str(self.source))
        self.assertEqual(self.codes(source=str(self.source)), [])

    def test_a_decorator_in_a_code_block_is_no_import(self):
        A.sync(str(self.repo))
        self.write(
            "repo/sub/AGENTS.md", "# sub\n```python\n@staticmethod\ndef f(): ...\n```\n"
        )
        self.assertEqual(self.codes(), [])


class TestHook(_Tree):
    def run_hook(self, repo: Path) -> str:
        proc = subprocess.run(
            [sys.executable, str(repo / A.HOOK_FILE)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout

    def test_a_standalone_repo_gets_its_packs_and_one_under_a_provider_does_not(self):
        A.sync(str(self.repo), str(self.source), packs=["principles", "python"])
        out = json.loads(self.run_hook(self.repo))["hookSpecificOutput"]
        self.assertEqual(out["hookEventName"], "SessionStart")
        self.assertIn("Adopt before building", out["additionalContext"])
        self.assertIn("Lazy imports", out["additionalContext"])

        A.sync(str(self.base), str(self.source), packs=["principles"], mode="import")
        out = json.loads(self.run_hook(self.repo))["hookSpecificOutput"][
            "additionalContext"
        ]
        self.assertNotIn("Adopt before building", out)  # the workspace root provides it
        self.assertIn("Lazy imports", out)

        A.sync(str(self.base), str(self.source), packs=["python"], mode="import")
        self.assertEqual(self.run_hook(self.repo), "")

    def test_a_pack_is_skipped_only_when_a_folder_above_imports_it(self):
        # A worktree inside a hook-mode repo: the repo vendors the packs but its
        # stub imports none, so the worktree's own hook must add them.
        A.sync(str(self.repo), str(self.source), packs=["principles", "python"])
        tree = self.repo / ".claude" / "worktrees" / "x"
        self.write("repo/.claude/worktrees/x/CLAUDE.md", "# x\n- Worktree rules.\n")
        A.sync(str(tree), str(self.source), packs=["principles", "python"])
        out = json.loads(self.run_hook(tree))["hookSpecificOutput"]["additionalContext"]
        self.assertIn("Adopt before building", out)
        self.assertIn("Lazy imports", out)
        names = [Path(i["path"]).name for i in A.measure(str(tree))["launch"]]
        self.assertEqual(names.count("principles.md"), 1)

    def test_a_pack_it_cannot_read_is_skipped_and_the_others_are_added(self):
        A.sync(str(self.repo), str(self.source), packs=["principles", "python"])
        (self.repo / ".agents/packs/python.md").write_bytes(
            "# Python — saved as cp1252\n".encode("cp1252")
        )
        out = json.loads(self.run_hook(self.repo))["hookSpecificOutput"][
            "additionalContext"
        ]
        self.assertIn("Adopt before building", out)
        self.assertNotIn("cp1252", out)

    def test_a_claude_md_above_it_cannot_read_costs_nothing(self):
        A.sync(str(self.repo), str(self.source), packs=["principles"])
        self.write("CLAUDE.md", "@AGENTS.md\n")
        hook = self.repo / A.HOOK_FILE
        code = compile(hook.read_text(encoding="utf-8"), str(hook), "exec")
        real = Path.read_text

        def read_text(path, *args, **kwargs):
            if path.name == "CLAUDE.md":
                raise PermissionError(13, "locked by another process", str(path))
            return real(path, *args, **kwargs)

        out = io.StringIO()
        with (
            patch.object(Path, "read_text", read_text),
            contextlib.redirect_stdout(out),
        ):
            exec(code, {"__file__": str(hook), "__name__": "__main__"})
        context = json.loads(out.getvalue())["hookSpecificOutput"]["additionalContext"]
        self.assertIn("Adopt before building", context)


class TestMeasure(_Tree):
    def test_launch_and_touched_loads_follow_the_measured_rules(self):
        A.sync(str(self.repo))
        self.write(
            "repo/.claude/rules/ps.md",
            '---\npaths:\n  - "**/*.ps1"\n---\n- PowerShell rule.\n',
        )
        self.write("repo/.claude/rules/all.md", "- Always.\n")
        result = A.measure(str(self.repo), [str(self.base / "repo/sub/x.ps1")])
        launch = [
            Path(i["path"]).relative_to(self.base).as_posix() for i in result["launch"]
        ]
        touched = [
            Path(i["path"]).relative_to(self.base).as_posix() for i in result["touched"]
        ]
        self.assertEqual(
            launch, ["repo/CLAUDE.md", "repo/AGENTS.md", "repo/.claude/rules/all.md"]
        )
        self.assertEqual(
            touched,
            ["repo/.claude/rules/ps.md", "repo/sub/CLAUDE.md", "repo/sub/AGENTS.md"],
        )
        self.assertEqual(result["tokens"], result["chars"] // 4)

    def test_agents_md_alone_loads_only_while_no_claude_md_is_above(self):
        self.write("solo/AGENTS.md", "# solo\n- rule\n")
        launch = [
            Path(i["path"]).name for i in A.measure(str(self.base / "solo"))["launch"]
        ]
        self.assertEqual(launch, ["AGENTS.md"])
        self.write("CLAUDE.md", "# above\n")
        launch = [
            Path(i["path"]).name for i in A.measure(str(self.base / "solo"))["launch"]
        ]
        self.assertEqual(launch, ["CLAUDE.md"])  # the parent's silences AGENTS.md

    def test_a_repo_hook_counts_the_packs_no_folder_above_provides(self):
        A.sync(str(self.repo), str(self.source), packs=["principles", "python"])
        names = [Path(i["path"]).name for i in A.measure(str(self.repo))["launch"]]
        self.assertEqual(
            names, ["CLAUDE.md", "AGENTS.md", "principles.md", "python.md"]
        )


class TestOperations(unittest.TestCase):
    def test_the_committed_catalog_is_current(self):
        import pythontk.operations as declarations
        from pythontk import OperationProvider

        self.assertEqual(OperationProvider.problems(declarations.__name__), [])


class TestDuplicates(_Tree):
    def test_a_rule_written_in_two_files_is_one_group(self):
        self.write(
            "repo/sub/CLAUDE.md",
            "- Keep the whole repo tidy always (§3).\n- Unrelated words entirely here.\n",
        )
        groups = A.duplicates(str(self.repo))
        self.assertEqual(len(groups), 1)
        self.assertEqual(
            {Path(m["path"]).parent.name for m in groups[0]}, {"repo", "sub"}
        )

    def test_the_vendored_copies_of_one_pack_are_read_once(self):
        (self.source / "principles.md").write_text(
            "# Principles\n- Adopt what already exists before building anything new.\n",
            encoding="utf-8",
        )
        A.sync(str(self.repo), str(self.source), packs=["principles"])
        A.sync(str(self.base), str(self.source), packs=["principles"], mode="import")
        self.assertEqual(
            A.duplicates(str(self.base)), []
        )  # one pack, two sanctioned copies

    def test_a_short_rule_restated_inside_a_longer_one_is_found_by_containment(self):
        # Whole rules share too few of their words to pair; the sentence one file
        # states alone is most of a sentence the other buries in a longer rule.
        self.write(
            "repo/CLAUDE.md",
            "# repo\n\nSearch the public surface before writing any new helper function.\n",
        )
        self.write(
            "repo/sub/CLAUDE.md",
            "# sub\n\n- Naming follows the layout. Before writing any new helper function, "
            "search the public surface, then ask its owner where it belongs and why it is absent.\n",
        )
        self.assertEqual(A.duplicates(str(self.repo)), [])
        groups = A.duplicates(str(self.repo), containment=0.8)
        self.assertEqual(len(groups), 1)
        self.assertEqual({Path(m["path"]).parent.name for m in groups[0]}, {"repo", "sub"})
        self.assertTrue(all("helper function" in m["rule"] for m in groups[0]))
        self.assertNotIn("Naming follows", " ".join(m["rule"] for m in groups[0]))

    def test_containment_reads_prose_but_no_heading_table_or_code(self):
        shared = "Search the public surface before writing any new helper function"
        self.write("repo/CLAUDE.md", f"# repo\n\n## {shared}\n\n| {shared} |\n\n```\n{shared}.\n```\n")
        self.write("repo/sub/CLAUDE.md", f"# sub\n\n{shared}.\n")
        self.assertEqual(A.duplicates(str(self.repo), containment=0.8), [])

    def test_containment_leaves_short_sentences_alone(self):
        self.write("repo/CLAUDE.md", "# repo\n\nNever edit generated files.\n")
        self.write("repo/sub/CLAUDE.md", "# sub\n\nNever edit generated files, and regenerate them from their one source.\n")
        self.assertEqual(A.duplicates(str(self.repo), containment=0.8), [])


class TestSection(_Tree):
    STANDARD = (
        "# Standard\n\nIntro.\n\n## 0. The shape\n\nShape text.\n\n### Parts\n\nMore shape.\n\n"
        "## 9. Tests\n\nRed first.\n\n## 10. Scratch files\n\nOne home.\n"
    )

    def test_a_section_is_its_heading_to_the_next_one(self):
        standard = self.write("std.md", self.STANDARD)
        found = A.section(str(standard), 0)
        self.assertEqual(found["title"], "The shape")
        self.assertEqual(found["text"], "## 0. The shape\n\nShape text.\n\n### Parts\n\nMore shape.")
        self.assertEqual(A.section(str(standard), 9)["text"], "## 9. Tests\n\nRed first.")
        self.assertEqual(A.section(str(standard), 10)["text"], "## 10. Scratch files\n\nOne home.")

    def test_a_number_the_standard_lacks_names_the_ones_it_has(self):
        standard = self.write("std.md", self.STANDARD)
        with self.assertRaises(ValueError) as raised:
            A.section(str(standard), 1)
        self.assertIn("0, 9, 10", str(raised.exception))

    def test_a_heading_inside_a_code_block_ends_nothing(self):
        standard = self.write("std.md", "## 1. Style\n\n```\n## 2. Not a section\n```\n\nStill style.\n")
        self.assertTrue(A.section(str(standard), 1)["text"].endswith("Still style."))

    def test_a_line_in_a_code_block_that_repeats_a_heading_ends_nothing(self):
        # A block is told by where it is, never by its lines' text: an example that
        # quotes the document's own heading cut the section inside the block.
        text = "## 5. Real\n\nBefore.\n\n```\n## 6. Six\n```\n\nAfter.\n\n## 6. Six\n\nSix.\n"
        standard = self.write("std.md", text)
        self.assertTrue(A.section(str(standard), 5)["text"].endswith("After."))
        self.assertEqual(A.section(str(standard), 6)["text"], "## 6. Six\n\nSix.")

    def test_a_tilde_block_and_a_longer_fence_hide_their_headings(self):
        text = (
            "## 7. Seven\n\n~~~\n## 8. In tildes\n~~~\n\n````\n```\n## 9. In a longer fence\n```\n````\n\n"
            "Still seven.\n\n## 8. Eight\n\nEight.\n"
        )
        standard = self.write("std.md", text)
        self.assertTrue(A.section(str(standard), 7)["text"].endswith("Still seven."))
        self.assertEqual(A.section(str(standard), 8)["title"], "Eight")
        with self.assertRaises(ValueError) as raised:
            A.section(str(standard), 9)
        self.assertIn("7, 8", str(raised.exception))
        # check reads the sections a citation may name the same way
        self.write("repo/AGENTS.md", "# repo\n\n- Cites (§9).\n")
        self.write("repo/CLAUDE.md", "@AGENTS.md\n")
        self.assertIn("anchor", self.codes(standard=str(standard)))

    def test_a_decimal_heading_is_no_numbered_section(self):
        standard = self.write("std.md", "## 1.5 Half\n\nHalf.\n\n## 2. Two\n\nTwo.\n")
        with self.assertRaises(ValueError) as raised:
            A.section(str(standard), 1)
        self.assertIn("it has: 2", str(raised.exception))

    def test_a_document_that_is_not_there_says_so(self):
        with self.assertRaises(FileNotFoundError):
            A.section(str(self.base / "gone.md"), 1)


class TestCoverage(_Tree):
    """Each rule of the packs names what holds it: a check, review, or both."""

    def setUp(self):
        super().setUp()
        (self.source / "principles.md").write_text(
            "# Principles\n\n## Shape\n"
            "- **Depend only downward** (§0): a unit imports only what sits below it.\n"
            "- **YAGNI**: no speculative features. **Unify over duplicate**: one sanctioned copy (§6).\n"
            "- **Findings: fix now.** A minor finding is fixed in the turn that found it.\n",
            encoding="utf-8",
        )
        (self.source / "python.md").write_text(
            "---\npaths:\n  - \"**/*.py\"\n---\n# Python\n\n- **Imports** (§4): no side effects.\n- **Layout** (§3): one class a file.\n",
            encoding="utf-8",
        )
        self.write("docs/scripts/check_layers.py", "")

    TABLE = (
        "# Standard\n\n## 16. How each rule is held\n\n"
        "| Pack | Rule | Held by |\n|:--|:--|:--|\n"
        "| principles | Depend only downward | [`check_layers.py`](scripts/check_layers.py); review: what a unit knows |\n"
        "| principles | YAGNI | review |\n"
        "| principles | Unify over duplicate | `check_twins.py --written-once` |\n"
        "| principles | Findings: fix now | review |\n"
        "| python | * | review |\n"
        "| python | Imports | `ruff` |\n"
    )

    def cover(self, table: str = None, ctx=None) -> dict:
        standard = self.write("docs/std.md", self.TABLE if table is None else table)
        return A.coverage(str(standard), str(self.source), ctx=ctx)

    def test_each_rule_is_held_partly_held_or_left_to_review(self):
        found = self.cover()
        self.assertEqual(found["problems"], [])
        status = {(r["pack"], r["rule"]): r["status"] for r in found["rules"]}
        self.assertEqual(
            status,
            {
                ("principles", "Depend only downward"): "partly",
                ("principles", "YAGNI"): "review",
                ("principles", "Unify over duplicate"): "held",
                ("principles", "Findings: fix now."): "review",
                ("python", "Imports"): "held",
                ("python", "Layout"): "review",
            },
        )
        self.assertEqual(found["counts"], {"held": 2, "partly": 1, "review": 3})
        held = {r["rule"]: r["held_by"] for r in found["rules"]}
        self.assertEqual(held["Depend only downward"], ["check_layers.py"])
        self.assertEqual(held["Unify over duplicate"], ["check_twins.py --written-once"])
        self.assertEqual(held["Layout"], [])

    def test_a_rule_with_no_row_and_no_pack_default_is_reported(self):
        ctx = OpContext()
        found = self.cover(self.TABLE.replace("| principles | YAGNI | review |\n", ""), ctx=ctx)
        self.assertEqual([p["code"] for p in found["problems"]], ["unmapped"])
        self.assertIn("YAGNI", found["problems"][0]["message"])
        self.assertIn("principles", found["problems"][0]["message"])
        self.assertEqual([i.code for i in ctx.issues], ["instructions.unmapped"])

    def test_a_row_whose_rule_no_pack_states_is_stale(self):
        found = self.cover(self.TABLE + "| principles | Gone rule | review |\n| nopack | Any | review |\n")
        self.assertEqual(sorted(p["code"] for p in found["problems"]), ["stale", "stale"])
        self.assertIn("Gone rule", " ".join(p["message"] for p in found["problems"]))

    def test_a_row_that_names_neither_a_check_nor_review_is_reported(self):
        found = self.cover(self.TABLE.replace("| principles | YAGNI | review |", "| principles | YAGNI | when there is time |"))
        self.assertEqual([p["code"] for p in found["problems"]], ["empty"])

    def test_a_linked_check_that_is_not_there_is_reported(self):
        found = self.cover(self.TABLE.replace("scripts/check_layers.py", "scripts/check_gone.py"))
        self.assertEqual([p["code"] for p in found["problems"]], ["missing"])
        self.assertIn("check_gone.py", found["problems"][0]["message"])

    def test_a_link_out_of_the_tree_and_an_anchor_are_not_looked_up(self):
        table = self.TABLE.replace(
            "| principles | YAGNI | review |",
            "| principles | YAGNI | [a rule set](https://example.com/rules), [§9](#9-tests) |",
        )
        found = self.cover(table)
        self.assertEqual(found["problems"], [])
        self.assertEqual({r["rule"]: r["status"] for r in found["rules"]}["YAGNI"], "held")

    def test_a_standard_with_no_such_table_is_reported(self):
        found = self.cover("# Standard\n\n| Rule | Why |\n|:--|:--|\n| a | b |\n")
        self.assertEqual([p["code"] for p in found["problems"]], ["table"])
        self.assertEqual(found["rules"], [])

    def test_the_title_is_matched_whatever_its_case_and_closing_mark(self):
        table = self.TABLE.replace("| principles | Findings: fix now | review |", "| principles | **findings: Fix now.** | review |")
        self.assertEqual(self.cover(table)["problems"], [])

    def test_a_row_with_a_bar_it_did_not_escape_is_reported_and_still_read(self):
        # The row was dropped without a word, and its rule then read as having no row.
        table = self.TABLE.replace("| principles | YAGNI | review |", "| principles | YAGNI | `grep a|b` |")
        found = self.cover(table)
        self.assertEqual([p["code"] for p in found["problems"]], ["row"])
        self.assertIn("YAGNI", found["problems"][0]["message"])
        self.assertEqual({r["rule"]: r["held_by"] for r in found["rules"]}["YAGNI"], ["grep a|b"])

    def test_a_row_too_short_to_name_what_holds_its_rule_is_reported(self):
        found = self.cover(self.TABLE.replace("| principles | YAGNI | review |", "| principles | YAGNI |"))
        self.assertEqual(sorted(p["code"] for p in found["problems"]), ["row", "unmapped"])

    def test_a_rule_with_two_rows_is_reported(self):
        found = self.cover(self.TABLE + "| principles | yagni. | `check_yagni.py` |\n")
        self.assertEqual([p["code"] for p in found["problems"]], ["duplicate"])
        self.assertIn("YAGNI", found["problems"][0]["message"])

    def test_a_standard_or_a_packs_folder_that_is_not_there_says_so(self):
        gone = A.coverage(str(self.base / "docs" / "gone.md"), str(self.source))
        self.assertEqual([p["code"] for p in gone["problems"]], ["standard"])
        standard = self.write("docs/std.md", self.TABLE)
        ctx = OpContext()
        found = A.coverage(str(standard), str(self.base / "no_packs"), ctx=ctx)
        self.assertEqual([p["code"] for p in found["problems"]], ["source"])
        self.assertEqual([i.code for i in ctx.issues], ["instructions.source"])


class TestInit(_Tree):
    """A codebase with no packs starts from the set shipped beside the module."""

    def setUp(self):
        super().setUp()
        self.fresh = self.base / "fresh"
        self.fresh.mkdir()
        self.starter = Path(A.STARTER)

    def test_a_codebase_with_no_instructions_gets_the_starter_tree(self):
        made = A.init(str(self.fresh))
        self.assertEqual(made["packs"], sorted(p.stem for p in self.starter.glob("*.md")))
        self.assertIn("principles", made["packs"])
        self.assertEqual(
            self.read("fresh/.agents/packs/principles.md"),
            (self.starter / "principles.md").read_text(encoding="utf-8"),
        )
        agents = self.read("fresh/AGENTS.md")
        self.assertTrue(agents.startswith("# fresh\n\n" + A.POINTER_BEGIN))
        self.assertIn("[principles](.agents/packs/principles.md)", agents)
        self.assertEqual(self.read("fresh/CLAUDE.md"), "@AGENTS.md\n")
        self.assertEqual(self.read("fresh/.agents/session_hook.py"), A.HOOK_SCRIPT)
        self.assertIn(A.HOOK_FILE, self.read("fresh/.claude/settings.json"))
        self.assertEqual(A.check(str(self.fresh))["problems"], [])

    def test_a_second_run_changes_nothing_and_keeps_the_codebases_edits(self):
        A.init(str(self.fresh))
        mine = self.write("fresh/.agents/packs/principles.md", "# Principles\n- Ours now.\n")
        again = A.init(str(self.fresh))
        self.assertEqual((again["written"], again["removed"]), ([], []))
        self.assertEqual(again["packs"], ["principles"])
        self.assertEqual(mine.read_text(encoding="utf-8"), "# Principles\n- Ours now.\n")

    def test_a_codebase_that_already_takes_packs_is_left_as_it_is(self):
        A.sync(str(self.repo), str(self.source), packs=["python"])
        before = self.read("repo/AGENTS.md")
        made = A.init(str(self.repo))
        self.assertEqual((made["written"], made["packs"]), ([], ["python"]))
        self.assertEqual(self.read("repo/AGENTS.md"), before)
        self.assertFalse((self.repo / ".agents" / "packs" / "principles.md").exists())

    def test_a_run_that_stopped_half_way_is_finished_by_the_next(self):
        """The pack is the first file written, so a run stopped after it (a file it
        could not write, a cancel) left a codebase that "takes packs": the next
        run returned at once, and the tree stayed without its pointer and its hook."""
        A.init(str(self.fresh))
        rest = ("AGENTS.md", "CLAUDE.md", ".agents/session_hook.py", ".claude/settings.json")
        whole = {relative: self.read(f"fresh/{relative}") for relative in rest}
        mine = self.write("fresh/.agents/packs/principles.md", "# Principles\n- Ours now.\n")
        for relative in rest:
            (self.fresh / relative).unlink()
        again = A.init(str(self.fresh))
        self.assertEqual(again["packs"], ["principles"])
        self.assertEqual({relative: self.read(f"fresh/{relative}") for relative in rest}, whole)
        self.assertEqual(mine.read_text(encoding="utf-8"), "# Principles\n- Ours now.\n", "its own pack is never written over")
        self.assertEqual(A.check(str(self.fresh))["problems"], [])

    def test_the_path_the_module_had_still_resolves_the_class(self):
        # The module became a package; the path it was imported by is published too.
        from pythontk.core_utils.agent_instructions import AgentInstructions as by_path

        self.assertIs(by_path, A)

    def test_rules_a_claude_md_held_are_kept_under_the_pointer(self):
        A.init(str(self.repo))
        agents = self.read("repo/AGENTS.md")
        self.assertIn("Keep the repo tidy", agents)
        self.assertIn("[principles](.agents/packs/principles.md)", agents)
        self.assertEqual(self.read("repo/CLAUDE.md"), "@AGENTS.md\n")

    def test_a_workspace_root_imports_the_packs_in_its_stub(self):
        A.init(str(self.fresh), mode="import")
        self.assertEqual(self.read("fresh/CLAUDE.md"), "@AGENTS.md\n@.agents/packs/principles.md\n")
        self.assertFalse((self.fresh / ".agents" / "session_hook.py").exists())

    def test_a_name_the_starter_lacks_is_refused_with_the_names_it_holds(self):
        with self.assertRaises(ValueError) as raised:
            A.init(str(self.fresh), packs=["principles", "cobol"])
        self.assertIn("'cobol'", str(raised.exception))
        self.assertIn("principles", str(raised.exception))
        self.assertEqual(list(self.fresh.iterdir()), [])

    def test_a_rule_file_already_there_is_refused_and_nothing_is_written(self):
        """A path-scoped starter pack is vendored as a Claude Code rule, where a
        codebase may keep rules of its own that no pointer block records."""
        starter = self.base / "scoped_starter"
        starter.mkdir()
        (starter / "python.md").write_text(
            '---\npaths:\n  - "**/*.py"\n---\n# Python\n- **Layout**: ours.\n', encoding="utf-8"
        )
        mine = self.write("fresh/.claude/rules/python.md", "# Their own rule\n")
        with patch.object(A, "STARTER", str(starter)):
            with self.assertRaises(ValueError) as raised:
                A.init(str(self.fresh))
        self.assertIn("python.md", str(raised.exception))
        self.assertEqual(mine.read_text(encoding="utf-8"), "# Their own rule\n")
        self.assertFalse((self.fresh / "AGENTS.md").exists())

    def test_a_dry_run_lists_the_writes_and_writes_nothing(self):
        ctx = OpContext(dry_run=True)
        planned = A.init(str(self.fresh), ctx=ctx)["written"]
        self.assertIn(str(self.fresh / "AGENTS.md"), planned)
        self.assertIn(str(self.fresh / ".agents" / "packs" / "principles.md"), planned)
        self.assertTrue(all(c.kind == "write" for c in ctx.changes))
        self.assertEqual(list(self.fresh.iterdir()), [])

    def test_the_starter_cites_no_standard_and_fits_the_hook(self):
        texts = {p.stem: p.read_text(encoding="utf-8") for p in self.starter.glob("*.md")}
        self.assertTrue(texts)
        for name, text in texts.items():
            with self.subTest(pack=name):
                # A codebase that starts here has no standard for a rule to cite.
                self.assertNotIn("§", text)
                self.assertTrue(A._titles(text), "a pack states its rules by their bold leads")
        self.assertLess(sum(len(t.encode("utf-8")) for t in texts.values()), A.PACK_LIMIT)


if __name__ == "__main__":
    unittest.main()

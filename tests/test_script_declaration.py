# !/usr/bin/python
# coding=utf-8
"""What a script says of itself (``ptk.ScriptDeclaration``, read by
``ptk.ScriptTemplate.declared``): header lines at its top, the old tuples read by the
same reader.

Run: python -m pytest pythontk/tests/test_script_declaration.py -q

Added: 2026-12-17.
"""

import os
import unittest

import pythontk as ptk

HEADER = """\
# A bake: the selection through another app, and back.
# Mode: round_trip
# Output: auto
# Extension: .lightmaps.json
# Timeout: 10800
# Tool: lightmap
# Rows: __SCOPE__ __INCLUDE_LIGHTS__
# Row: __SAMPLES__ int 256 "Samples" min=1 tooltip="Rays a pixel."
# Row: __DENOISE__ bool on "Denoise"

import os
SAMPLES = __SAMPLES__
"""


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = ptk.TempArtifacts("test_script_declaration", policy="scoped")
        self.tmp = self._tmp.dir_path()

    def tearDown(self):
        self._tmp.cleanup()

    def script(self, text, name="mine.py"):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path


class TestTheHeader(_Case):
    def test_a_header_states_what_a_script_is(self):
        said = ptk.ScriptTemplate.declared(self.script(HEADER))
        self.assertEqual(said.modes, ["round_trip"])
        self.assertEqual((said.output, said.extension, said.timeout, said.tool), ("auto", ".lightmaps.json", 10800.0, "lightmap"))
        self.assertEqual(said.uses, ["SCOPE", "INCLUDE_LIGHTS"])
        self.assertEqual([(row["key"], row["kind"], row["default"]) for row in said.rows], [("SAMPLES", "int", 256), ("DENOISE", "bool", True)])
        self.assertEqual((said.rows[0]["minimum"], said.rows[0]["tooltip"]), (1, "Rays a pixel."))
        self.assertEqual(said.problems, [])

    def test_any_comment_reads(self):
        for mark in ("//", "--", ";"):
            with self.subTest(mark=mark):
                text = f"{mark} Mode: send_to save_as\n{mark} Timeout: 60\n{mark} Row: __GAIN__ float 1.5\n\nrun()\n"
                said = ptk.ScriptTemplate.declared(self.script(text, "mine.lua"))
                self.assertEqual((said.modes, said.timeout), (["send_to", "save_as"], 60.0))
                self.assertEqual([row["key"] for row in said.rows], ["GAIN"])

    def test_only_the_header_declares(self):
        """A comment in the code that starts with one of the words is a comment; a
        ``Row:`` line reads wherever it is, as scripts written before the header do."""
        text = "# Mode: send_to\nimport os\n# Mode: round_trip\n# Tool: lightmap\n# Row: __GAIN__ float 1.5\n"
        said = ptk.ScriptTemplate.declared(self.script(text))
        self.assertEqual((said.modes, said.tool), (["send_to"], None))
        self.assertEqual([row["key"] for row in said.rows], ["GAIN"])

    def test_a_script_that_says_nothing(self):
        for path in (self.script("print('hi')\n"), os.path.join(self.tmp, "gone.py")):
            with self.subTest(path=os.path.basename(path)):
                said = ptk.ScriptTemplate.declared(path)
                self.assertEqual((said.modes, said.output, said.extension, said.timeout, said.tool), (None, None, None, None, None))
                self.assertEqual((said.uses, said.rows, said.problems), ([], [], []))

    def test_a_line_that_does_not_read_is_said_and_the_rest_reads(self):
        text = "# Mode: round_trip\n# Timeout: soon\n# Output: wherever\n# Tool: lightmap\n"
        said = ptk.ScriptTemplate.declared(self.script(text))
        self.assertEqual((said.modes, said.timeout, said.output, said.tool), (["round_trip"], None, None, "lightmap"))
        self.assertEqual(len(said.problems), 2)
        self.assertIn("mine.py, line 2", said.problems[0])
        self.assertIn("Timeout", said.problems[0])
        self.assertIn("mine.py, line 3", said.problems[1])
        self.assertIn("prompt", said.problems[1])

    def test_a_file_saved_with_a_byte_order_mark_reads(self):
        """Some editors save UTF-8 with a mark before the first character: the first
        line is still a comment."""
        path = os.path.join(self.tmp, "marked.py")
        with open(path, "wb") as fh:
            fh.write(b"\xef\xbb\xbf" + b"# Mode: round_trip\n# Tool: lightmap\n\nrun()\n")
        said = ptk.ScriptTemplate.declared(path)
        self.assertEqual((said.modes, said.tool, said.problems), (["round_trip"], "lightmap", []))

    def test_a_word_takes_one_value(self):
        """More than its one value is a line that does not read: nothing is taken from
        it, and it is said."""
        said = ptk.ScriptTemplate.declared(self.script("# Tool: light map\n# Output: auto manual\n# Timeout: 60 s\n# Extension: .a .b\n"))
        self.assertEqual((said.tool, said.output, said.timeout, said.extension), (None, None, None, None))
        self.assertEqual(len(said.problems), 4)
        for number, problem in enumerate(said.problems, 1):
            self.assertIn(f"line {number}", problem)

    def test_the_words_a_header_has(self):
        """An on-disk contract with every script a person wrote: a word is added, never
        renamed."""
        self.assertEqual(ptk.ScriptDeclaration.words(), ("Mode", "Output", "Extension", "Timeout", "Tool", "Rows", "Row"))


class TestTheOldSpelling(_Case):
    def test_the_tuples_still_read(self):
        text = 'BRIDGE_MODES = ("roundtrip",)\nBRIDGE_OUTPUT = ("auto",)\nBRIDGE_OUTPUT_EXT = (".maps.json",)\nBRIDGE_TIMEOUT = ("3600",)\n'
        said = ptk.ScriptTemplate.declared(self.script(text))
        self.assertEqual(said.modes, ["round_trip"], "an old spelling of a mode is folded, as before")
        self.assertEqual((said.output, said.extension, said.timeout), ("auto", ".maps.json", 3600.0))
        self.assertEqual(said.problems, [])

    def test_a_header_line_wins_and_a_disagreement_is_said(self):
        text = '# Mode: round_trip\n# Timeout: 60\n\nBRIDGE_MODES = ("send_to",)\nBRIDGE_TIMEOUT = ("60",)\n'
        said = ptk.ScriptTemplate.declared(self.script(text))
        self.assertEqual((said.modes, said.timeout), (["round_trip"], 60.0))
        self.assertEqual(len(said.problems), 1, "the two timeouts agree")
        self.assertIn("BRIDGE_MODES", said.problems[0])
        self.assertIn("Mode", said.problems[0])

    def test_a_line_that_does_not_read_leaves_the_tuple_standing(self):
        said = ptk.ScriptTemplate.declared(self.script('# Timeout: soon\n\nBRIDGE_TIMEOUT = ("3600",)\n'))
        self.assertEqual(said.timeout, 3600.0)
        self.assertEqual(len(said.problems), 1)
        self.assertIn("line 1", said.problems[0])

    def test_the_old_readers_see_a_header(self):
        path = self.script("# Mode: round_trip send_to\n")
        self.assertEqual(ptk.ScriptTemplate.declared_modes(path), ("round_trip", "send_to"))
        self.assertEqual(ptk.ScriptTemplate.template_modes(path, ("send_to", "round_trip")), ("round_trip", "send_to"))
        self.assertIsNone(ptk.ScriptTemplate.declared_modes(self.script("run()\n", "bare.py")), "one that declares none still says so")
        self.assertEqual(ptk.ScriptTemplate.declared_rows(self.script(HEADER, "full.py"))[0]["key"], "SAMPLES")


class TestTheBridgeReadsIt(_Case):
    def test_what_a_script_writes_comes_from_its_header(self):
        """The bridge's three questions of a script, answered by its header as by the
        tuples before it."""
        path = self.script("# Output: auto\n# Extension: .maps.json\n# Timeout: 3600\n")
        bridge = type("Stub", (ptk.ScriptLaunchBridge,), {"save_extensions": (".stub",)})
        asked = (bridge.template_output_ext(path), bridge.template_output_mode(path), bridge.template_timeout(path))
        self.assertEqual(asked, (".maps.json", "auto", 3600.0))
        bare = self.script("run()\n", "bare.py")
        asked = (bridge.template_output_ext(bare), bridge.template_output_mode(bare), bridge.template_timeout(bare))
        self.assertEqual(asked, (".stub", "prompt", None))

    def test_a_path_ends_as_the_script_says_its_file_does(self):
        """What a script declares it writes is accepted because the script declares it:
        a bridge lists only the endings of its own."""
        bridge = type("Stub", (ptk.ScriptLaunchBridge,), {"save_extensions": (".stub", ".stb")})
        out = os.path.join(self.tmp, "room")
        self.assertEqual(bridge.resolve_save_path(out), out + ".stub")
        self.assertEqual(bridge.resolve_save_path(out + ".stb"), out + ".stb")
        self.assertEqual(bridge.resolve_save_path(out, ".maps.json"), out + ".maps.json")
        self.assertEqual(bridge.resolve_save_path(out + ".maps.json", ".maps.json"), out + ".maps.json")
        self.assertEqual(bridge.resolve_save_path(out + ".stb", ".maps.json"), out + ".stb", "one of the bridge's own stays")


if __name__ == "__main__":
    unittest.main()

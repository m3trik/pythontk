# !/usr/bin/python
# coding=utf-8
"""What a script says of itself (``ptk.ScriptDeclaration``, read by
``ptk.ScriptTemplate.declared``): header lines at its top, the old tuples read by the
same reader.

Run: python -m pytest pythontk/tests/test_script_declaration.py -q

Added: 2026-12-17.
"""

import pytest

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


@pytest.fixture
def script(tmp_path):
    def write(text, name="mine.py"):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    return write


class TestTheHeader:
    def test_a_header_states_what_a_script_is(self, script):
        said = ptk.ScriptTemplate.declared(script(HEADER))
        assert said.modes == ["round_trip"]
        assert (said.output, said.extension, said.timeout, said.tool) == ("auto", ".lightmaps.json", 10800.0, "lightmap")
        assert said.uses == ["SCOPE", "INCLUDE_LIGHTS"]
        assert [(row["key"], row["kind"], row["default"]) for row in said.rows] == [("SAMPLES", "int", 256), ("DENOISE", "bool", True)]
        assert said.rows[0]["minimum"] == 1 and said.rows[0]["tooltip"] == "Rays a pixel."
        assert said.problems == []

    @pytest.mark.parametrize("mark", ["//", "--", ";"])
    def test_any_comment_reads(self, script, mark):
        text = f"{mark} Mode: send_to save_as\n{mark} Timeout: 60\n{mark} Row: __GAIN__ float 1.5\n\nrun()\n"
        said = ptk.ScriptTemplate.declared(script(text, "mine.lua"))
        assert (said.modes, said.timeout) == (["send_to", "save_as"], 60.0)
        assert [row["key"] for row in said.rows] == ["GAIN"]

    def test_only_the_header_declares(self, script):
        """A comment in the code that starts with one of the words is a comment; a
        ``Row:`` line reads wherever it is, as scripts written before the header do."""
        text = '# Mode: send_to\nimport os\n# Mode: round_trip\n# Tool: lightmap\n# Row: __GAIN__ float 1.5\n'
        said = ptk.ScriptTemplate.declared(script(text))
        assert (said.modes, said.tool) == (["send_to"], None)
        assert [row["key"] for row in said.rows] == ["GAIN"]

    def test_a_script_that_says_nothing(self, script, tmp_path):
        for path in (script("print('hi')\n"), tmp_path / "gone.py"):
            said = ptk.ScriptTemplate.declared(path)
            assert (said.modes, said.output, said.extension, said.timeout, said.tool) == (None, None, None, None, None)
            assert (said.uses, said.rows, said.problems) == ([], [], [])

    def test_a_line_that_does_not_read_is_said_and_the_rest_reads(self, script):
        text = "# Mode: round_trip\n# Timeout: soon\n# Output: wherever\n# Tool: lightmap\n"
        said = ptk.ScriptTemplate.declared(script(text))
        assert (said.modes, said.timeout, said.output, said.tool) == (["round_trip"], None, None, "lightmap")
        assert len(said.problems) == 2
        assert "mine.py, line 2" in said.problems[0] and "Timeout" in said.problems[0]
        assert "mine.py, line 3" in said.problems[1] and "prompt" in said.problems[1]

    def test_a_file_saved_with_a_byte_order_mark_reads(self, tmp_path):
        """Some editors save UTF-8 with a mark before the first character: the first
        line is still a comment."""
        path = tmp_path / "marked.py"
        path.write_bytes(b"\xef\xbb\xbf" + b"# Mode: round_trip\n# Tool: lightmap\n\nrun()\n")
        said = ptk.ScriptTemplate.declared(path)
        assert (said.modes, said.tool, said.problems) == (["round_trip"], "lightmap", [])

    def test_a_word_takes_one_value(self, script):
        """More than its one value is a line that does not read: nothing is taken from
        it, and it is said."""
        said = ptk.ScriptTemplate.declared(script("# Tool: light map\n# Output: auto manual\n# Timeout: 60 s\n# Extension: .a .b\n"))
        assert (said.tool, said.output, said.timeout, said.extension) == (None, None, None, None)
        assert len(said.problems) == 4
        assert all(f"line {number}" in problem for number, problem in enumerate(said.problems, 1))

    def test_the_words_a_header_has(self):
        """An on-disk contract with every script a person wrote: a word is added, never
        renamed."""
        assert ptk.ScriptDeclaration.words() == ("Mode", "Output", "Extension", "Timeout", "Tool", "Rows", "Row")


class TestTheOldSpelling:
    def test_the_tuples_still_read(self, script):
        text = 'BRIDGE_MODES = ("roundtrip",)\nBRIDGE_OUTPUT = ("auto",)\nBRIDGE_OUTPUT_EXT = (".maps.json",)\nBRIDGE_TIMEOUT = ("3600",)\n'
        said = ptk.ScriptTemplate.declared(script(text))
        assert said.modes == ["round_trip"], "an old spelling of a mode is folded, as before"
        assert (said.output, said.extension, said.timeout) == ("auto", ".maps.json", 3600.0)
        assert said.problems == []

    def test_a_header_line_wins_and_a_disagreement_is_said(self, script):
        text = '# Mode: round_trip\n# Timeout: 60\n\nBRIDGE_MODES = ("send_to",)\nBRIDGE_TIMEOUT = ("60",)\n'
        said = ptk.ScriptTemplate.declared(script(text))
        assert (said.modes, said.timeout) == (["round_trip"], 60.0)
        assert len(said.problems) == 1, "the two timeouts agree"
        assert "BRIDGE_MODES" in said.problems[0] and "Mode" in said.problems[0]

    def test_a_line_that_does_not_read_leaves_the_tuple_standing(self, script):
        said = ptk.ScriptTemplate.declared(script('# Timeout: soon\n\nBRIDGE_TIMEOUT = ("3600",)\n'))
        assert said.timeout == 3600.0
        assert len(said.problems) == 1 and "line 1" in said.problems[0]

    def test_the_old_readers_see_a_header(self, script):
        path = script("# Mode: round_trip send_to\n")
        assert ptk.ScriptTemplate.declared_modes(path) == ("round_trip", "send_to")
        assert ptk.ScriptTemplate.template_modes(path, ("send_to", "round_trip")) == ("round_trip", "send_to")
        assert ptk.ScriptTemplate.declared_modes(script("run()\n")) is None, "one that declares none still says so"
        assert ptk.ScriptTemplate.declared_rows(script(HEADER))[0]["key"] == "SAMPLES"


class TestTheBridgeReadsIt:
    def test_what_a_script_writes_comes_from_its_header(self, script):
        """The bridge's three questions of a script, answered by its header as by the
        tuples before it."""
        path = script("# Output: auto\n# Extension: .maps.json\n# Timeout: 3600\n")
        bridge = type("Stub", (ptk.ScriptLaunchBridge,), {"save_extensions": (".stub",)})
        asked = (bridge.template_output_ext(path), bridge.template_output_mode(path), bridge.template_timeout(path))
        assert asked == (".maps.json", "auto", 3600.0)
        bare = script("run()\n", "bare.py")
        asked = (bridge.template_output_ext(bare), bridge.template_output_mode(bare), bridge.template_timeout(bare))
        assert asked == (".stub", "prompt", None)

    def test_a_path_ends_as_the_script_says_its_file_does(self, tmp_path):
        """What a script declares it writes is accepted because the script declares it:
        a bridge lists only the endings of its own."""
        bridge = type("Stub", (ptk.ScriptLaunchBridge,), {"save_extensions": (".stub", ".stb")})
        out = str(tmp_path / "room")
        assert bridge.resolve_save_path(out) == out + ".stub"
        assert bridge.resolve_save_path(out + ".stb") == out + ".stb"
        assert bridge.resolve_save_path(out, ".maps.json") == out + ".maps.json"
        assert bridge.resolve_save_path(out + ".maps.json", ".maps.json") == out + ".maps.json"
        assert bridge.resolve_save_path(out + ".stb", ".maps.json") == out + ".stb", "one of the bridge's own stays"

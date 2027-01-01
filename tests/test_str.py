#!/usr/bin/python
# coding=utf-8
"""
Unit tests for pythontk StrUtils.

Comprehensive edge case coverage for:
- set_case
- get_mangled_name
- get_text_between_delimiters
- get_matching_hierarchy_items
- split_at_delimiter
- insert / rreplace
- truncate
- get_trailing_integers
- natural_sort_key
- find_str / find_str_and_format
- format_suffix

Run with:
    python -m pytest test_str.py -v
    python test_str.py
"""

import unittest

from pythontk import StrUtils

from conftest import BaseTestCase


class StrTest(BaseTestCase):
    """String utilities test class with comprehensive edge case coverage."""

    # -------------------------------------------------------------------------
    # set_case Tests
    # -------------------------------------------------------------------------

    def test_set_case_basic(self):
        """Test set_case converts strings to various cases."""
        self.assertEqual(StrUtils.set_case("xxx", "upper"), "XXX")
        self.assertEqual(StrUtils.set_case("XXX", "lower"), "xxx")
        self.assertEqual(StrUtils.set_case("xxx", "capitalize"), "Xxx")
        self.assertEqual(StrUtils.set_case("xxX", "swapcase"), "XXx")
        self.assertEqual(StrUtils.set_case("xxx XXX", "title"), "Xxx Xxx")
        self.assertEqual(StrUtils.set_case("xXx", "pascal"), "XXx")
        self.assertEqual(StrUtils.set_case("xXx", "camel"), "xXx")

    def test_set_case_list_input(self):
        """Test set_case with list input."""
        self.assertEqual(StrUtils.set_case(["xXx"], "camel"), ["xXx"])
        self.assertEqual(StrUtils.set_case(["abc", "def"], "upper"), ["ABC", "DEF"])

    def test_set_case_none_and_empty(self):
        """Test set_case with None and empty string."""
        self.assertEqual(StrUtils.set_case(None, "camel"), "")
        self.assertEqual(StrUtils.set_case("", "camel"), "")
        self.assertEqual(StrUtils.set_case("", "upper"), "")

    def test_set_case_unicode(self):
        """Test set_case with unicode characters."""
        self.assertEqual(StrUtils.set_case("naïve", "upper"), "NAÏVE")
        self.assertEqual(StrUtils.set_case("CAFÉ", "lower"), "café")
        self.assertEqual(StrUtils.set_case("über", "capitalize"), "Über")

    def test_set_case_single_char(self):
        """Test set_case with single character."""
        self.assertEqual(StrUtils.set_case("a", "upper"), "A")
        self.assertEqual(StrUtils.set_case("Z", "lower"), "z")

    def test_set_case_numbers_and_symbols(self):
        """Test set_case with numbers and symbols."""
        self.assertEqual(StrUtils.set_case("123abc", "upper"), "123ABC")
        self.assertEqual(StrUtils.set_case("!@#ABC", "lower"), "!@#abc")

    def test_cases_lists_every_case_set_case_applies(self):
        """``CASES`` is what a case picker offers: each one transforms."""
        for case in StrUtils.CASES:
            self.assertNotEqual(StrUtils.set_case("aB c", case), "", case)
        self.assertEqual(StrUtils.set_case("aB c", "title"), "Ab C")

    def test_upper_first_and_upper_initials_keep_the_rest(self):
        """The name-safe forms of 'capitalize' / 'title': they raise first
        letters and never lower one, so camelCase and side markers survive
        (Python's own turned 'myBigBox' into 'Mybigbox', 'arm_L_ctrl' into
        'Arm_l_ctrl')."""
        self.assertEqual(StrUtils.set_case("myBigBox", "upper_first"), "MyBigBox")
        self.assertEqual(StrUtils.set_case("arm_L_ctrl", "upper_first"), "Arm_L_ctrl")
        self.assertEqual(StrUtils.set_case("arm_L_ctrl", "upper_initials"), "Arm_L_Ctrl")
        self.assertEqual(StrUtils.set_case("myBigBox", "upper_initials"), "MyBigBox")
        self.assertEqual(StrUtils.set_case("lod0_geo pCube1", "upper_initials"), "Lod0_Geo PCube1")
        self.assertEqual(StrUtils.set_case("_x", "upper_first"), "_x")
        self.assertIn("upper_first", StrUtils.CASES)
        self.assertIn("upper_initials", StrUtils.CASES)

    def test_apply_name_rule_dispatches_to_each_legalizer(self):
        text = "Red Door  Lock."
        self.assertEqual(StrUtils.apply_name_rule(text, "legal"), "Red_Door__Lock_")
        self.assertEqual(StrUtils.apply_name_rule(text, "sanitized"), "Red_Door_Lock")
        self.assertEqual(
            StrUtils.apply_name_rule("Red Door: Lock", "filename"), "Red Door Lock"
        )
        self.assertEqual(set(StrUtils.NAME_RULES), {"legal", "sanitized", "filename"})
        with self.assertRaises(ValueError):
            StrUtils.apply_name_rule(text, "shout")

    def test_to_identifier(self):
        """A scene-node identifier: every other character becomes '_', and a
        leading digit gets a '_' in front rather than being lost."""
        self.assertEqual(StrUtils.to_identifier("my box-1"), "my_box_1")
        self.assertEqual(StrUtils.to_identifier("1box"), "_1box")
        self.assertEqual(StrUtils.to_identifier("crate_#"), "crate__")
        self.assertEqual(StrUtils.to_identifier(""), "")
        self.assertEqual(StrUtils.to_identifier("_ok9"), "_ok9")

    def test_set_case_whitespace(self):
        """Test set_case with whitespace strings."""
        self.assertEqual(StrUtils.set_case("   ", "upper"), "   ")
        self.assertEqual(StrUtils.set_case("\t\n", "lower"), "\t\n")

    # -------------------------------------------------------------------------
    # get_mangled_name Tests
    # -------------------------------------------------------------------------

    def test_get_mangled_name_with_class_string(self):
        """Test get_mangled_name with class name as string."""
        self.assertEqual(
            StrUtils.get_mangled_name("DummyClass", "__my_attribute"),
            "_DummyClass__my_attribute",
        )

    def test_get_mangled_name_with_class(self):
        """Test get_mangled_name with class object."""

        class DummyClass:
            pass

        self.assertEqual(
            StrUtils.get_mangled_name(DummyClass, "__my_attribute"),
            "_DummyClass__my_attribute",
        )

    def test_get_mangled_name_with_instance(self):
        """Test get_mangled_name with class instance."""

        class DummyClass:
            pass

        dummy_instance = DummyClass()
        self.assertEqual(
            StrUtils.get_mangled_name(dummy_instance, "__my_attribute"),
            "_DummyClass__my_attribute",
        )

    def test_get_mangled_name_invalid_attr_type(self):
        """Test get_mangled_name raises TypeError for non-string attribute."""
        with self.assertRaises(TypeError):
            StrUtils.get_mangled_name("DummyClass", 123)

    def test_get_mangled_name_invalid_attr_prefix(self):
        """Test get_mangled_name raises ValueError for non-dunder attribute."""
        with self.assertRaises(ValueError):
            StrUtils.get_mangled_name("DummyClass", "my_attribute")

    def test_get_mangled_name_single_underscore(self):
        """Test get_mangled_name with single underscore prefix."""
        with self.assertRaises(ValueError):
            StrUtils.get_mangled_name("MyClass", "_single")

    # -------------------------------------------------------------------------
    # get_text_between_delimiters Tests
    # -------------------------------------------------------------------------

    def test_get_text_between_delimiters_basic(self):
        """Test get_text_between_delimiters extracts text between markers."""
        input_string = (
            "Here is the <!-- start -->first match<!-- end --> and "
            "here is the <!-- start -->second match<!-- end -->"
        )
        result = StrUtils.get_text_between_delimiters(
            input_string, "<!-- start -->", "<!-- end -->", as_string=True
        )
        self.assertEqual(result, "first match second match")

    def test_get_text_between_delimiters_no_match(self):
        """Test get_text_between_delimiters with no matches."""
        result = StrUtils.get_text_between_delimiters(
            "no delimiters here", "[start]", "[end]", as_string=True
        )
        self.assertEqual(result, "")

    def test_get_text_between_delimiters_empty_string(self):
        """Test get_text_between_delimiters with empty input."""
        result = StrUtils.get_text_between_delimiters(
            "", "[start]", "[end]", as_string=True
        )
        self.assertEqual(result, "")

    def test_get_text_between_delimiters_nested(self):
        """Test get_text_between_delimiters with adjacent delimiters."""
        input_string = "(a)(b)(c)"
        result = list(StrUtils.get_text_between_delimiters(input_string, "(", ")"))
        self.assertEqual(result, ["a", "b", "c"])

    def test_get_text_between_delimiters_empty_content(self):
        """Test get_text_between_delimiters with empty content between delimiters."""
        result = list(
            StrUtils.get_text_between_delimiters("[start][end]", "[start]", "[end]")
        )
        self.assertEqual(result, [""])

    # -------------------------------------------------------------------------
    # get_matching_hierarchy_items Tests
    # -------------------------------------------------------------------------

    def test_get_matching_hierarchy_items_upstream(self):
        """Test get_matching_hierarchy_items finds upstream items."""
        hierarchy_items = [
            "polygons|mesh#submenu",
            "polygons|submenu",
            "polygons",
            "polygons|mesh",
            "polygons|other",
            "polygons|mesh|other",
            "other",
        ]
        target = "polygons|mesh"
        self.assertEqual(
            StrUtils.get_matching_hierarchy_items(
                hierarchy_items, target, upstream=True
            ),
            ["polygons"],
        )

    def test_get_matching_hierarchy_items_downstream(self):
        """Test get_matching_hierarchy_items finds downstream items."""
        hierarchy_items = [
            "polygons|mesh#submenu",
            "polygons|submenu",
            "polygons",
            "polygons|mesh",
            "polygons|other",
            "polygons|mesh|other",
            "other",
        ]
        target = "polygons|mesh"
        self.assertEqual(
            StrUtils.get_matching_hierarchy_items(
                hierarchy_items, target, downstream=True, delimiters=["|", "#"]
            ),
            ["polygons|mesh|other", "polygons|mesh#submenu"],
        )

    def test_get_matching_hierarchy_items_reversed(self):
        """Test get_matching_hierarchy_items with reverse option."""
        hierarchy_items = [
            "polygons|mesh#submenu",
            "polygons|mesh|other",
        ]
        target = "polygons|mesh"
        self.assertEqual(
            StrUtils.get_matching_hierarchy_items(
                hierarchy_items,
                target,
                downstream=True,
                delimiters=["|", "#"],
                reverse=True,
            ),
            ["polygons|mesh#submenu", "polygons|mesh|other"],
        )

    def test_get_matching_hierarchy_items_exact(self):
        """Test get_matching_hierarchy_items with exact option."""
        hierarchy_items = ["polygons", "polygons|mesh"]
        target = "polygons|mesh"
        self.assertEqual(
            StrUtils.get_matching_hierarchy_items(
                hierarchy_items, target, upstream=True, exact=True
            ),
            ["polygons", "polygons|mesh"],
        )

    def test_get_matching_hierarchy_items_empty_list(self):
        """Test get_matching_hierarchy_items with empty list."""
        self.assertEqual(
            StrUtils.get_matching_hierarchy_items([], "target", upstream=True), []
        )

    # -------------------------------------------------------------------------
    # split_delimited_string Tests
    # -------------------------------------------------------------------------

    def test_split_delimited_string_basic(self):
        """Test split_delimited_string splits strings correctly."""
        # Test list output (default)
        self.assertEqual(
            StrUtils.split_delimited_string("str|ing"),
            ["str", "ing"],
        )
        # Test tuple output (occurrence specified)
        self.assertEqual(
            StrUtils.split_delimited_string("str|ing", occurrence=-1),
            ("str", "ing"),
        )
        # Test list input (vectorized)
        self.assertEqual(
            StrUtils.split_delimited_string(["str|ing", "string"], occurrence=-1),
            [("str", "ing"), ("string", "")],
        )

    def test_split_delimited_string_with_occurrence(self):
        """Test split_delimited_string with specific occurrence."""
        self.assertEqual(
            StrUtils.split_delimited_string("aCHARScCHARSd", "CHARS", occurrence=0),
            ("", "a"),
        )

    def test_split_delimited_string_empty_string(self):
        """Test split_delimited_string with empty string."""
        # List mode
        self.assertEqual(StrUtils.split_delimited_string(""), [])
        # Tuple mode
        self.assertEqual(StrUtils.split_delimited_string("", occurrence=-1), ("", ""))

    def test_split_delimited_string_no_delimiter(self):
        """Test split_delimited_string when delimiter not found."""
        # List mode
        self.assertEqual(StrUtils.split_delimited_string("hello", "|"), ["hello"])
        # Tuple mode
        self.assertEqual(
            StrUtils.split_delimited_string("hello", "|", occurrence=-1), ("hello", "")
        )

    def test_split_delimited_string_delimiter_at_start(self):
        """Test split_delimited_string with delimiter at start."""
        self.assertEqual(
            StrUtils.split_delimited_string("|hello", occurrence=-1), ("", "hello")
        )

    def test_split_delimited_string_delimiter_at_end(self):
        """Test split_delimited_string with delimiter at end."""
        self.assertEqual(
            StrUtils.split_delimited_string("hello|", occurrence=-1), ("hello", "")
        )

    def test_split_delimited_string_multiple_delimiters(self):
        """Test split_delimited_string with multiple occurrences."""
        # Default splits all
        self.assertEqual(StrUtils.split_delimited_string("a|b|c"), ["a", "b", "c"])
        # Split at last
        self.assertEqual(
            StrUtils.split_delimited_string("a|b|c", occurrence=-1), ("a|b", "c")
        )

    # -------------------------------------------------------------------------
    # insert Tests
    # -------------------------------------------------------------------------

    def test_insert_basic(self):
        """Test insert adds substrings at specified positions."""
        self.assertEqual(
            StrUtils.insert("ins into str", "substr ", " "),
            "ins substr into str",
        )

    def test_insert_from_end(self):
        """Test insert from end of string."""
        self.assertEqual(
            StrUtils.insert("ins into str", " end of", " ", -1, True),
            "ins into end of str",
        )

    def test_insert_no_delimiter(self):
        """Test insert when delimiter not found."""
        self.assertEqual(
            StrUtils.insert("ins into str", "insert this", "atCharsThatDontExist"),
            "ins into str",
        )

    def test_insert_at_index(self):
        """Test insert at numeric index."""
        self.assertEqual(StrUtils.insert("ins into str", 666, 0), "666ins into str")

    def test_insert_empty_string(self):
        """Test insert into empty string."""
        self.assertEqual(StrUtils.insert("", "text", 0), "text")

    def test_insert_empty_substring(self):
        """Test insert empty substring."""
        self.assertEqual(StrUtils.insert("hello", "", " "), "hello")

    # -------------------------------------------------------------------------
    # strip_ansi Tests
    # -------------------------------------------------------------------------

    def test_strip_ansi_removes_sgr_color(self):
        """SGR color codes are removed, the visible text is kept verbatim."""
        self.assertEqual(StrUtils.strip_ansi("\x1b[35mFile\x1b[0m"), "File")
        self.assertEqual(StrUtils.strip_ansi("\x1b[1;31mbold red\x1b[0m"), "bold red")

    def test_strip_ansi_python_colored_traceback(self):
        """CPython emits this shape whenever stderr is a TTY; a tee inherits it."""
        line = (
            '  File \x1b[35m"space_view3d.py"\x1b[0m, line \x1b[35m5560\x1b[0m, '
            "in \x1b[35mdraw\x1b[0m"
        )
        self.assertEqual(
            StrUtils.strip_ansi(line), '  File "space_view3d.py", line 5560, in draw'
        )
        self.assertNotIn("\x1b", StrUtils.strip_ansi(line))

    def test_strip_ansi_preserves_indentation_and_newlines(self):
        """Block formatting downstream keys off leading whitespace — it must survive."""
        self.assertEqual(
            StrUtils.strip_ansi("    arm = \x1b[1;31mx.data\x1b[0m\n"),
            "    arm = x.data\n",
        )

    def test_strip_ansi_non_sgr_sequences(self):
        """Cursor/erase sequences and two-character escapes go too, not just color."""
        self.assertEqual(StrUtils.strip_ansi("a\x1b[2J\x1b[Hb"), "ab")  # erase + home
        self.assertEqual(StrUtils.strip_ansi("a\x1bDb"), "ab")  # ESC Fe (index)

    def test_strip_ansi_leaves_a_bare_escape_alone(self):
        """Scope is CSI + the ESC Fe range (0x40-0x5F) — the sequences a color-capable
        stream actually emits. An ESC that opens nothing recognizable is left as-is
        rather than swallowing the character after it."""
        self.assertEqual(StrUtils.strip_ansi("a\x1bb"), "a\x1bb")

    def test_strip_ansi_passes_clean_text_through(self):
        """Maya's reporter carries no escapes — its text must be untouched."""
        text = "// Error: line 1 //\n"
        self.assertEqual(StrUtils.strip_ansi(text), text)

    def test_strip_ansi_is_idempotent(self):
        """Stripped at ingest AND at the widget; the second pass must be a no-op."""
        once = StrUtils.strip_ansi("\x1b[35mx\x1b[0m")
        self.assertEqual(StrUtils.strip_ansi(once), once)

    def test_strip_ansi_edge_inputs(self):
        """Empty/non-str input returns unchanged rather than raising."""
        self.assertEqual(StrUtils.strip_ansi(""), "")
        self.assertIsNone(StrUtils.strip_ansi(None))
        self.assertEqual(StrUtils.strip_ansi(42), 42)

    # -------------------------------------------------------------------------
    # rreplace Tests
    # -------------------------------------------------------------------------

    def test_rreplace_all_occurrences(self):
        """Test rreplace replaces all from right side."""
        self.assertEqual(StrUtils.rreplace("aabbccbb", "bb", 22), "aa22cc22")

    def test_rreplace_limited(self):
        """Test rreplace with count limit."""
        self.assertEqual(StrUtils.rreplace("aabbccbb", "bb", 22, 1), "aabbcc22")
        self.assertEqual(StrUtils.rreplace("aabbccbb", "bb", 22, 3), "aa22cc22")

    def test_rreplace_zero_count(self):
        """Test rreplace with zero count."""
        self.assertEqual(StrUtils.rreplace("aabbccbb", "bb", 22, 0), "aabbccbb")

    def test_rreplace_not_found(self):
        """Test rreplace when pattern not found."""
        self.assertEqual(StrUtils.rreplace("hello", "xyz", "abc"), "hello")

    def test_rreplace_empty_string(self):
        """Test rreplace on empty string."""
        self.assertEqual(StrUtils.rreplace("", "a", "b"), "")

    # -------------------------------------------------------------------------
    # collapse_delimiter_runs Tests
    # -------------------------------------------------------------------------

    def test_collapse_delimiter_runs_basic(self):
        """Test runs of the delimiter collapse to a single one."""
        self.assertEqual(
            StrUtils.collapse_delimiter_runs("prop____Shape702"), "prop_Shape702"
        )

    def test_collapse_delimiter_runs_trailing(self):
        """Test trailing runs are stripped by default."""
        self.assertEqual(StrUtils.collapse_delimiter_runs("Crate__"), "Crate")
        self.assertEqual(
            StrUtils.collapse_delimiter_runs("Crate__", strip_trailing=False), "Crate_"
        )

    def test_collapse_delimiter_runs_leading_preserved(self):
        """Test a leading delimiter (legality prefix) survives."""
        self.assertEqual(StrUtils.collapse_delimiter_runs("_Lead__x"), "_Lead_x")

    def test_collapse_delimiter_runs_noop_and_edge(self):
        """Test clean names and non-string input pass through."""
        self.assertEqual(StrUtils.collapse_delimiter_runs("a_b_c"), "a_b_c")
        self.assertEqual(StrUtils.collapse_delimiter_runs(""), "")
        self.assertIsNone(StrUtils.collapse_delimiter_runs(None))

    # -------------------------------------------------------------------------
    # truncate Tests
    # -------------------------------------------------------------------------

    def test_typed_numbers_reads_a_list_however_it_is_written(self):
        """A text field's numbers: commas, spaces, arrows and a unit on any of
        them are how people write a list."""
        for written in ("50, 25", "50 25", "50% > 25%", " 50;25 ", "50%,25%", "50 / 25"):
            with self.subTest(written=written):
                self.assertEqual(StrUtils.typed_numbers(written), [50.0, 25.0])
        self.assertEqual(StrUtils.typed_numbers(""), [])
        self.assertEqual(StrUtils.typed_numbers(None), [])
        self.assertEqual(StrUtils.typed_numbers("0.02"), [0.02])
        self.assertEqual(StrUtils.typed_numbers("-1.5e3"), [-1500.0])

    def test_typed_numbers_takes_the_units_it_is_told(self):
        self.assertEqual(StrUtils.typed_numbers("0.02mm, 0.1 mm", units=("mm",)), [0.02, 0.1])
        self.assertEqual(StrUtils.typed_numbers("8 deg", units=("deg", "%")), [8.0])
        with self.assertRaises(ValueError) as caught:
            StrUtils.typed_numbers("0.02mm")
        self.assertEqual(str(caught.exception), "'0.02mm' is not a number.")

    def test_typed_numbers_takes_its_units_from_any_iterable(self):
        self.assertEqual(StrUtils.typed_numbers("0.1 mm", units=(unit for unit in ("mm",))), [0.1])

    def test_typed_numbers_refuses_digits_grouped_by_a_comma(self):
        """A comma separates entries: ``5,000`` would read as 5 and 0."""
        for text in ("5,000", "12,050", "1,000,000", "5,000%"):
            with self.assertRaisesRegex(ValueError, "write 5000, not 5,000"):
                StrUtils.typed_numbers(text)
        self.assertEqual(StrUtils.typed_numbers("0, 0.5, 100"), [0.0, 0.5, 100.0])

    def test_typed_numbers_names_the_entry_that_is_no_number(self):
        with self.assertRaises(ValueError) as caught:
            StrUtils.typed_numbers("50, half, 25")
        self.assertEqual(str(caught.exception), "'half' is not a number.")
        for wrong in ("nan", "inf"):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                StrUtils.typed_numbers(wrong)

    def test_counted_says_a_count_with_its_noun_singular_for_one_alone(self):
        """A count in product copy reads as English, never "1 row(s)" (the panels' summaries,
        2026-11-28). Added: 2026-11-28"""
        self.assertEqual(StrUtils.counted(1, "row"), "1 row")
        self.assertEqual(StrUtils.counted(0, "warning"), "0 warnings")
        self.assertEqual(StrUtils.counted(31, "row"), "31 rows")
        self.assertEqual(StrUtils.counted(2, "match", "matches"), "2 matches", "an irregular plural given")
        self.assertEqual(StrUtils.counted(1, "match", "matches"), "1 match")
        self.assertEqual(StrUtils.counted(3, "local edit"), "3 local edits", "the last word takes the plural")
        self.assertEqual(StrUtils.counted(1.0, "shot"), "1 shot", "a whole float reads as an integer")

    def test_counted_takes_the_regular_plurals_english_spells(self):
        """Bug: "11 meshs" (Texture Combine's report). Fixed: 2026-11-30. -s, -x, -z, -ch and -sh take "es", a
        consonant and y "ies"; a vowel and y, and every other ending, "s"; an irregular plural is still given."""
        for noun, plural in (("mesh", "meshes"), ("match", "matches"), ("box", "boxes"), ("status", "statuses"),
                             ("class", "classes"), ("buzz", "buzzes"), ("entry", "entries"), ("key", "keys"),
                             ("day", "days"), ("map", "maps"), ("local batch", "local batches"), ("y", "ys"),
                             ("FBX", "FBXs"), ("KEY", "KEYs")):
            with self.subTest(noun=noun):
                self.assertEqual(StrUtils.counted(2, noun), "2 " + plural)
        self.assertEqual(StrUtils.counted(2, "matrix", "matrices"), "2 matrices")

    def test_listed_names_the_first_few_and_counts_the_rest(self):
        """A message about many objects names a few and counts the rest, on one line
        (the bridge importers' visibility replay). Added: 2026-12-03"""
        self.assertEqual(StrUtils.listed([]), "")
        self.assertEqual(StrUtils.listed(["a"]), "a")
        self.assertEqual(StrUtils.listed(["a", "b", "c"], limit=3), "a, b, c")
        self.assertEqual(StrUtils.listed(["a", "b", "c", "d"], limit=2), "a, b and 2 more")
        self.assertEqual(StrUtils.listed(range(3), limit=0), "0 and 2 more", "at least one is named")
        self.assertEqual(StrUtils.listed(("x", "y"), sep=" / "), "x / y")

    def test_truncate_start(self):
        """Test truncate from start (default)."""
        self.assertEqual(StrUtils.truncate("12345678", 4), "..5678")

    def test_truncate_end(self):
        """Test truncate from end."""
        self.assertEqual(StrUtils.truncate("12345678", 4, "end"), "1234..")

    def test_truncate_custom_indicator(self):
        """Test truncate with custom indicator."""
        self.assertEqual(StrUtils.truncate("12345678", 4, "end", "--"), "1234--")

    def test_truncate_middle(self):
        """Test truncate from middle."""
        self.assertEqual(StrUtils.truncate("12345678", 6, "middle"), "12..78")

    def test_truncate_path_keeps_root_dir_and_filename(self):
        """'path' mode opens on drive + first dir and closes on the filename."""
        p = "O:/Cloud/Projects/jets/plane/sourceimages/textures/plane_body_DIFF.png"
        result = StrUtils.truncate(p, 48, "path", "…")
        self.assertEqual(result, "O:/Cloud/Projects/…/textures/plane_body_DIFF.png")
        self.assertLessEqual(len(result), 48)

    def test_truncate_path_matches_the_documented_example(self):
        """Pin the docstring example — a wrong example is a wrong contract."""
        self.assertEqual(
            StrUtils.truncate(
                "O:/Cloud/jets/plane/sourceimages/tex/x_DIFF.png", 36, "path"
            ),
            "O:/Cloud/jets/../tex/x_DIFF.png",
        )

    def test_truncate_path_relative_keeps_leading_dirs(self):
        """The common DCC case: paths stored relative to a project root."""
        p = "sourceimages/textures/props/crate/deep/crate_DIFF.png"
        self.assertEqual(
            StrUtils.truncate(p, 40, "path", "…"),
            "sourceimages/textures/…/crate_DIFF.png",
        )

    def test_truncate_path_head_cap_widens_the_tail(self):
        """``head`` pins the front so the budget lands on the filename end."""
        p = "O:/Cloud/Projects/jets/plane/sourceimages/textures/plane_body_DIFF.png"
        capped = StrUtils.truncate(p, 48, "path", "…", head=1)
        self.assertEqual(capped, "O:/…/sourceimages/textures/plane_body_DIFF.png")
        self.assertLessEqual(len(capped), 48)
        # Same budget, uncapped: the head takes what the tail could not use.
        uncapped = StrUtils.truncate(p, 48, "path", "…")
        self.assertEqual(uncapped, "O:/Cloud/Projects/…/textures/plane_body_DIFF.png")

    def test_truncate_path_head_cap_never_narrows_the_tail(self):
        """The tail is grown first, so a lower cap can only widen it."""
        p = "O:/Cloud/Projects/jets/plane/sourceimages/textures/plane_body_DIFF.png"

        def tail_len(result):
            return len(result.split("…", 1)[1])

        for length in (40, 48, 56, 67, 80):
            wide = StrUtils.truncate(p, length, "path", "…")
            narrow = StrUtils.truncate(p, length, "path", "…", head=1)
            if "…" in wide and "…" in narrow:
                self.assertGreaterEqual(tail_len(narrow), tail_len(wide), length)

    def test_truncate_path_head_none_is_the_previous_behavior(self):
        p = "O:/Cloud/Projects/jets/plane/sourceimages/textures/plane_body_DIFF.png"
        self.assertEqual(
            StrUtils.truncate(p, 48, "path", "…", head=None),
            StrUtils.truncate(p, 48, "path", "…"),
        )

    def test_truncate_path_head_below_one_is_clamped(self):
        """A head of 0 would leave no anchor at all; 1 is the floor."""
        p = "O:/Cloud/Projects/jets/plane/sourceimages/textures/plane_body_DIFF.png"
        self.assertEqual(
            StrUtils.truncate(p, 48, "path", "…", head=0),
            StrUtils.truncate(p, 48, "path", "…", head=1),
        )

    def test_truncate_path_head_cap_ignored_by_other_modes(self):
        p = "O:/Cloud/Projects/jets/sourceimages/plane_body_DIFF.png"
        for mode in ("start", "end", "middle"):
            self.assertEqual(
                StrUtils.truncate(p, 30, mode, "…", head=1),
                StrUtils.truncate(p, 30, mode, "…"),
            )

    def test_truncate_path_head_cap_still_marks_a_real_elision(self):
        """Capping the head must not emit an insert between adjacent parts."""
        p = "aaa/bbb/ccc.png"
        result = StrUtils.truncate(p, 13, "path", "…", head=1)
        kept = [c for c in result.split("/") if c != "…"]
        if "…" in result:
            self.assertLess(len(kept), len(p.split("/")))

    def test_truncate_path_cuts_only_at_separators(self):
        """The point of 'path' over 'middle': no half-component at the seam."""
        p = "O:/Cloud/Projects/jets/plane/sourceimages/textures/plane_body_DIFF.png"
        path_mode = StrUtils.truncate(p, 48, "path", "…")
        middle_mode = StrUtils.truncate(p, 48, "middle", "…")
        for segment in path_mode.split("/"):
            self.assertIn(segment, p.split("/") + ["…"])
        self.assertNotEqual(path_mode, middle_mode)

    def test_truncate_path_preserves_separator_style(self):
        p = "D:\\Art\\Projects\\jets\\plane\\sourceimages\\tex\\body_DIFF.png"
        result = StrUtils.truncate(p, 48, "path")
        self.assertNotIn("/", result)
        self.assertTrue(result.startswith("D:\\Art\\"))
        self.assertTrue(result.endswith("body_DIFF.png"))

    def test_truncate_path_preserves_leading_separators(self):
        """A UNC share / posix root must not lose its leading separators."""
        unc = "//server/share/proj/sourceimages/textures/tile_1001.png"
        self.assertTrue(StrUtils.truncate(unc, 44, "path").startswith("//server/"))
        posix = "/usr/local/share/textures/deep/deeper/deepest/tex_DIFF.png"
        self.assertTrue(StrUtils.truncate(posix, 40, "path").startswith("/usr/"))

    def test_truncate_path_falls_back_when_nothing_to_drop(self):
        """Two components, or a filename that alone overruns, degrade to 'middle'."""
        two = "textures/an_extremely_long_texture_filename_here.png"
        self.assertEqual(
            StrUtils.truncate(two, 30, "path"), StrUtils.truncate(two, 30, "middle")
        )
        tiny = "O:/Cloud/Projects/jets/sourceimages/tex/body_DIFF.png"
        self.assertEqual(
            StrUtils.truncate(tiny, 12, "path"), StrUtils.truncate(tiny, 12, "middle")
        )

    def test_truncate_path_no_separator_falls_back(self):
        no_sep = "nofileseparatoratallbutlongenoughtotriggertruncation.png"
        self.assertEqual(
            StrUtils.truncate(no_sep, 30, "path"),
            StrUtils.truncate(no_sep, 30, "middle"),
        )

    def test_truncate_path_marker_always_marks_a_real_elision(self):
        """Never emit an insert between components that were adjacent."""
        p = "aaa/" + "b" * 20 + "/ccc.png"
        result = StrUtils.truncate(p, 20, "path", "…")
        self.assertEqual(result, "aaa/…/ccc.png")
        # Round-tripping the kept components must skip at least one original.
        kept = [c for c in result.split("/") if c != "…"]
        self.assertLess(len(kept), len(p.split("/")))

    def test_truncate_path_short_enough_is_untouched(self):
        p = "sourceimages/textures/props/crate/crate_DIFF.png"
        self.assertEqual(StrUtils.truncate(p, 48, "path"), p)

    def test_truncate_path_never_exceeds_length(self):
        p = "O:/Cloud/Projects/jets/plane/sourceimages/textures/plane_body_DIFF.png"
        for n in range(8, 80):
            self.assertLessEqual(len(StrUtils.truncate(p, n, "path", "…")), n)

    def test_truncate_none_input(self):
        """Test truncate with None input."""
        self.assertIsNone(StrUtils.truncate(None, 4))

    def test_truncate_no_truncation_needed(self):
        """Test truncate when string is shorter than limit."""
        self.assertEqual(StrUtils.truncate("hi", 10), "hi")

    def test_truncate_empty_string(self):
        """Test truncate with empty string."""
        self.assertEqual(StrUtils.truncate("", 10), "")

    def test_truncate_exact_length(self):
        """Test truncate when string equals limit."""
        self.assertEqual(StrUtils.truncate("1234", 4), "1234")

    def test_truncate_unicode(self):
        """Test truncate with unicode characters."""
        result = StrUtils.truncate("Ångström", 4)
        self.assertEqual(len(result), 6)  # 4 chars + 2 for ..

    def test_truncate_very_long_string(self):
        """Test truncate with very long string."""
        long_str = "a" * 1000
        result = StrUtils.truncate(long_str, 10)
        self.assertEqual(len(result), 12)  # 10 chars + 2 for ..

    # -------------------------------------------------------------------------
    # get_trailing_integers Tests
    # -------------------------------------------------------------------------

    def test_get_trailing_integers_basic(self):
        """Test get_trailing_integers extracts numbers from end of string."""
        self.assertEqual(StrUtils.get_trailing_integers("p001Cube1"), 1)

    def test_get_trailing_integers_as_string(self):
        """Test get_trailing_integers returning string."""
        self.assertEqual(StrUtils.get_trailing_integers("p001Cube1", 0, True), "1")

    def test_get_trailing_integers_increment(self):
        """Test get_trailing_integers with increment."""
        self.assertEqual(StrUtils.get_trailing_integers("p001Cube1", 1), 2)

    def test_get_trailing_integers_none_input(self):
        """Test get_trailing_integers with None input."""
        self.assertIsNone(StrUtils.get_trailing_integers(None))

    def test_get_trailing_integers_no_numbers(self):
        """Test get_trailing_integers with no trailing numbers."""
        result = StrUtils.get_trailing_integers("Cube")
        self.assertIsNone(result)

    def test_get_trailing_integers_as_string_no_numbers(self):
        """as_string=True must return None (not the string 'None') on no match."""
        self.assertIsNone(StrUtils.get_trailing_integers("Cube", as_string=True))

    def test_get_trailing_integers_multi_digit(self):
        """Test get_trailing_integers with multi-digit number."""
        self.assertEqual(StrUtils.get_trailing_integers("object123"), 123)

    # -------------------------------------------------------------------------
    # natural_sort_key Tests
    # -------------------------------------------------------------------------

    def test_natural_sort_key_orders_numbers_by_value(self):
        names = ["Cube10", "Cube2", "Cube1", "Cube02b", "Cube"]
        self.assertEqual(
            sorted(names, key=StrUtils.natural_sort_key),
            ["Cube", "Cube1", "Cube2", "Cube02b", "Cube10"],
        )

    def test_natural_sort_key_version_strings(self):
        """4.10 outranks 4.9 (the version-path use: newest install first)."""
        paths = ["Blender 4.9", "Blender 4.10", "Blender 5.1", "Blender 4.2"]
        self.assertEqual(
            sorted(paths, key=StrUtils.natural_sort_key, reverse=True)[0],
            "Blender 5.1",
        )
        self.assertLess(
            StrUtils.natural_sort_key("Blender 4.9"),
            StrUtils.natural_sort_key("Blender 4.10"),
        )

    def test_natural_sort_key_shape(self):
        """A hashable tuple alternating text and int, text first."""
        self.assertEqual(StrUtils.natural_sort_key("a12b3"), ("a", 12, "b", 3, ""))
        self.assertEqual(StrUtils.natural_sort_key("12"), ("", 12, ""))
        self.assertEqual(StrUtils.natural_sort_key(""), ("",))
        # Leading digits and plain text never compare an int against a str.
        self.assertEqual(
            sorted(["b", "10", "a2", "9"], key=StrUtils.natural_sort_key),
            ["9", "10", "a2", "b"],
        )

    def test_natural_sort_key_case(self):
        self.assertLess(
            StrUtils.natural_sort_key("Zeta"), StrUtils.natural_sort_key("alpha")
        )
        self.assertLess(
            StrUtils.natural_sort_key("alpha", ignore_case=True),
            StrUtils.natural_sort_key("Zeta", ignore_case=True),
        )
        self.assertEqual(
            StrUtils.natural_sort_key("Cube2", ignore_case=True), ("cube", 2, "")
        )

    def test_natural_sort_key_non_decimal_digit_text(self):
        """A text run of digit-like characters that are not decimal digits
        (a superscript) stays text: it must not reach ``int()``."""
        self.assertEqual(StrUtils.natural_sort_key("x\u00b2"), ("x\u00b2",))
        self.assertEqual(StrUtils.natural_sort_key("\u00b2"), ("\u00b2",))

    # -------------------------------------------------------------------------
    # time_stamp Tests
    # -------------------------------------------------------------------------

    def test_time_stamp_round_trip(self):
        """Attaching then detaching a timestamp must return the original path,
        including paths that contain spaces."""
        import tempfile
        import os

        tmpdir = tempfile.mkdtemp(prefix="time stamp ")  # space in dir name
        path = os.path.join(tmpdir, "auto save.0001.mb")
        try:
            with open(path, "w") as f:
                f.write("x")
            normalized = path.replace("\\", "/")

            stamped = StrUtils.time_stamp(path)
            self.assertNotEqual(stamped, normalized)
            self.assertTrue(stamped.endswith(normalized))

            detached = StrUtils.time_stamp(stamped)
            self.assertEqual(detached, normalized)
        finally:
            os.remove(path)
            os.rmdir(tmpdir)

    def test_get_trailing_integers_zero(self):
        """Test get_trailing_integers with trailing zero."""
        self.assertEqual(StrUtils.get_trailing_integers("item0"), 0)

    def test_get_trailing_integers_leading_zeros(self):
        """Test get_trailing_integers with leading zeros - zeros are NOT preserved."""
        # Note: The implementation uses int() internally, so leading zeros are lost
        self.assertEqual(StrUtils.get_trailing_integers("item007", 0, True), "7")

    def test_get_trailing_integers_empty_string(self):
        """Test get_trailing_integers with empty string returns empty string."""
        result = StrUtils.get_trailing_integers("")
        self.assertEqual(result, "")

    # -------------------------------------------------------------------------
    # find_str Tests
    # -------------------------------------------------------------------------

    def test_find_str_wildcard(self):
        """Test find_str with wildcard patterns."""
        lst = [
            "invertVertexWeights",
            "keepCreaseEdgeWeight",
            "keepBorder",
            "keepBorderWeight",
            "keepColorBorder",
            "keepColorBorderWeight",
        ]
        expected = [
            "invertVertexWeights",
            "keepCreaseEdgeWeight",
            "keepBorderWeight",
            "keepColorBorderWeight",
        ]
        self.assertEqual(StrUtils.find_str("*Weight*", lst), expected)

    def test_find_str_regex(self):
        """Test find_str with regex patterns."""
        lst = [
            "invertVertexWeights",
            "keepCreaseEdgeWeight",
            "keepBorder",
            "keepBorderWeight",
        ]
        expected = [
            "invertVertexWeights",
            "keepCreaseEdgeWeight",
            "keepBorderWeight",
        ]
        self.assertEqual(
            StrUtils.find_str("Weight$|Weights$", lst, regex=True), expected
        )

    def test_find_str_case_insensitive(self):
        """Test find_str with case insensitive matching."""
        lst = ["Weight", "WEIGHT", "weight"]
        result = StrUtils.find_str("*weight*", lst, False, True)
        self.assertEqual(len(result), 3)

    def test_find_str_multiple_patterns(self):
        """Test find_str with multiple patterns."""
        lst = ["invertVertexWeights", "keepBorderWeight"]
        self.assertEqual(
            StrUtils.find_str("*Weights|*Weight", lst),
            ["invertVertexWeights", "keepBorderWeight"],
        )

    def test_find_str_empty_list(self):
        """Test find_str with empty list."""
        self.assertEqual(StrUtils.find_str("*test*", []), [])

    def test_find_str_no_matches(self):
        """Test find_str when nothing matches."""
        self.assertEqual(StrUtils.find_str("xyz", ["abc", "def"]), [])

    def test_find_str_all_match(self):
        """Test find_str when all match."""
        self.assertEqual(StrUtils.find_str("*", ["a", "b", "c"]), ["a", "b", "c"])

    # -------------------------------------------------------------------------
    # find_str_and_format Tests
    # -------------------------------------------------------------------------

    def test_find_str_and_format_remove_pattern(self):
        """Test find_str_and_format to remove matched pattern."""
        lst = ["invertVertexWeights"]
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "", "*Weights"), ["invertVertex"]
        )

    def test_find_str_and_format_replace(self):
        """Test find_str_and_format with replacement."""
        lst = ["invertVertexWeights"]
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "new name", "*Weights"), ["new name"]
        )

    def test_find_str_and_format_insert(self):
        """Test find_str_and_format with insert pattern."""
        lst = ["invertVertexWeights"]
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "*insert*", "*Weights"),
            ["invertVertexinsert"],
        )

    def test_find_str_and_format_suffix(self):
        """Test find_str_and_format adding suffix."""
        lst = ["invertVertexWeights"]
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "*_suffix", "*Weights"),
            ["invertVertex_suffix"],
        )
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "**_suffix", "*Weights"),
            ["invertVertexWeights_suffix"],
        )

    def test_find_str_and_format_prefix(self):
        """Test find_str_and_format adding prefix."""
        lst = ["invertVertexWeights"]
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "prefix_*", "*Weights"),
            ["prefix_"],
        )
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "prefix_**", "*Weights"),
            ["prefix_invertVertexWeights"],
        )

    def test_find_str_and_format_with_original(self):
        """Test find_str_and_format with return_originals."""
        lst = ["invertVertexWeights"]
        self.assertEqual(
            StrUtils.find_str_and_format(
                lst, "new name", "*weights", False, True, True
            ),
            [("invertVertexWeights", "new name")],
        )

    def test_find_str_and_format_empty_list(self):
        """Test find_str_and_format with empty list."""
        self.assertEqual(StrUtils.find_str_and_format([], "new", "*old*"), [])

    # -------------------------------------------------------------------------
    # find_str_and_format - multi-term filters (per-term 'from')
    # -------------------------------------------------------------------------

    def test_find_str_and_format_multi_term_filter(self):
        """A '|' filter must format each string against the term that matched it.

        Regression: 'frm_ = fltr.strip("*")' collapsed the whole filter into one
        literal ('pCube*|nurbs'), which is never a substring of any name -- so
        matched strings silently came back unformatted.
        """
        lst = ["pCube1", "nurbsSphere1"]
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "*box*", "pCube*|nurbs*"),
            ["box1", "boxSphere1"],
        )

    def test_find_str_and_format_multi_term_filter_strip(self):
        """Strip mode must also resolve 'from' per matching filter term."""
        lst = ["pCube1", "nurbsSphere1"]
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "", "*Cube*|*Sphere*"),
            ["p1", "nurbs1"],
        )

    def test_find_str_and_format_preserves_duplicate_inputs(self):
        """A filtered format returns one entry per input, duplicates included.

        Regression: filtering delegated to find_str, which dedupes -- so two
        objects sharing a short name collapsed to a single rename pair and only
        the first of them was ever renamed.
        """
        self.assertEqual(
            StrUtils.find_str_and_format(["pCube1", "pCube1"], "*box*", "*Cube*"),
            ["pbox1", "pbox1"],
        )

    def test_find_str_and_format_preserves_input_order(self):
        """Results stay parallel to the surviving inputs, duplicates included."""
        self.assertEqual(
            StrUtils.find_str_and_format(
                ["arm_R", "arm_L", "arm_R"], "*_lt|*_rt", "*_L|*_R"
            ),
            ["arm_rt", "arm_lt", "arm_rt"],
        )

    def test_find_str_and_format_term_pairing(self):
        """'|' terms in 'to' pair positionally with '|' terms in the filter."""
        lst = ["arm_L", "arm_R"]
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "*_lt|*_rt", "*_L|*_R"),
            ["arm_lt", "arm_rt"],
        )

    def test_find_str_and_format_term_pairing_order_independent(self):
        """Pairing follows the matching term, not the input ordering."""
        lst = ["arm_R", "arm_L"]
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "*_lt|*_rt", "*_L|*_R"),
            ["arm_rt", "arm_lt"],
        )

    def test_find_str_and_format_single_to_term_applies_to_all(self):
        """One 'to' term against many filter terms applies to every match."""
        lst = ["pCube1", "nurbsSphere1"]
        self.assertEqual(
            StrUtils.find_str_and_format(lst, "**_GEO", "pCube*|nurbs*"),
            ["pCube1_GEO", "nurbsSphere1_GEO"],
        )

    def test_find_str_and_format_pipe_literal_without_filter_terms(self):
        """'|' in 'to' stays literal when the filter has no terms to pair with."""
        self.assertEqual(
            StrUtils.find_str_and_format(["pCube1"], "a|b", "*Cube*"), ["a|b"]
        )

    # -------------------------------------------------------------------------
    # find_str_and_format - regex mode
    # -------------------------------------------------------------------------

    def test_find_str_and_format_regex_replace_chars(self):
        """Regex mode must substitute via the compiled pattern, not a literal.

        Regression: the regex source was used as a plain substring, so the
        filter selected the right strings and then formatting was a no-op.
        """
        self.assertEqual(
            StrUtils.find_str_and_format(
                ["pCube1", "pCube2"], "*box*", r"pCube\d+", regex=True
            ),
            ["box", "box"],
        )

    def test_find_str_and_format_regex_replace_suffix(self):
        """Regex replace-suffix must cut at the match, not blindly append."""
        self.assertEqual(
            StrUtils.find_str_and_format(["pCube1"], "*_GEO", r"Cube.*", regex=True),
            ["p_GEO"],
        )

    def test_find_str_and_format_regex_replace_prefix(self):
        """Regex replace-prefix must cut at the end of the match."""
        self.assertEqual(
            StrUtils.find_str_and_format(["pCube1"], "L_*", r"^pCube", regex=True),
            ["L_1"],
        )

    def test_find_str_and_format_regex_strip(self):
        """Regex strip must remove the matched span."""
        self.assertEqual(
            StrUtils.find_str_and_format(["pCube1"], "", r"Cube", regex=True), ["p1"]
        )

    def test_find_str_and_format_regex_preserves_asterisks(self):
        """A regex filter must not be mangled by asterisk stripping.

        Regression: 'fltr.strip("*")' turned '.*Cube.*' into '.*Cube.'.
        """
        self.assertEqual(
            StrUtils.find_str_and_format(["pCube1"], "*box*", r".*Cube.*", regex=True),
            ["box"],
        )

    def test_find_str_and_format_regex_ignore_case(self):
        """ignore_case must reach the substitution in regex mode too."""
        self.assertEqual(
            StrUtils.find_str_and_format(
                ["PCUBE1"], "*box*", "pcube", regex=True, ignore_case=True
            ),
            ["box1"],
        )

    def test_find_str_and_format_regex_alternation_is_not_a_term_split(self):
        """In regex mode '|' stays alternation; it is not a term separator."""
        self.assertEqual(
            StrUtils.find_str_and_format(
                ["arm_L", "arm_R"], "*_x", r"_L|_R", regex=True
            ),
            ["arm_x", "arm_x"],
        )

    # -------------------------------------------------------------------------
    # find_str_and_format - capture-group backrefs (regex mode only)
    # -------------------------------------------------------------------------

    def test_find_str_and_format_backrefs_replace_chars(self):
        """'\\1'/'\\2' in 'to' expand to filter capture groups."""
        self.assertEqual(
            StrUtils.find_str_and_format(
                ["pCube1", "pCube2"], r"*\1_box_\2*", r"(p)Cube(\d+)", regex=True
            ),
            ["p_box_1", "p_box_2"],
        )

    def test_find_str_and_format_backrefs_append_suffix(self):
        """Backrefs expand in append/replace modes, not just substitution."""
        self.assertEqual(
            StrUtils.find_str_and_format(
                ["pCube1"], r"**_\1", r"Cube(\d+)", regex=True
            ),
            ["pCube1_1"],
        )

    def test_find_str_and_format_backrefs_named_group(self):
        """Named groups expand via the standard '\\g<name>' form."""
        self.assertEqual(
            StrUtils.find_str_and_format(
                ["pCube1"], r"*\g<idx>_GEO", r"Cube(?P<idx>\d+)", regex=True
            ),
            ["p1_GEO"],
        )

    def test_find_str_and_format_backrefs_not_expanded_without_regex(self):
        """In wildcard mode a backslash sequence stays literal."""
        self.assertEqual(
            StrUtils.find_str_and_format(["pCube1"], r"*a\1b*", "*Cube*"), [r"pa\1b1"]
        )

    def test_find_str_and_format_invalid_backref_falls_back_to_literal(self):
        """An unusable escape in 'to' must not raise; it is used verbatim."""
        self.assertEqual(
            StrUtils.find_str_and_format(["pCube1"], r"*bo\dx*", r"Cube", regex=True),
            [r"pbo\dx1"],
        )

    def test_find_str_and_format_unknown_group_name_falls_back_to_literal(self):
        """A named backref with no matching group must not raise either.

        re.sub raises IndexError (not re.error) for an unknown group *name*, so
        catching only re.error let it escape.
        """
        self.assertEqual(
            StrUtils.find_str_and_format(
                ["pCube1"], r"*\g<nope>*", r"Cube", regex=True
            ),
            [r"p\g<nope>1"],
        )

    def test_find_str_and_format_unknown_group_number_falls_back_to_literal(self):
        """Same for a numbered backref past the pattern's group count."""
        self.assertEqual(
            StrUtils.find_str_and_format(["pCube1"], r"**_\3", r"Cube(\d)", regex=True),
            [r"pCube1_\3"],
        )

    # -------------------------------------------------------------------------
    # find_str_and_format - degenerate patterns
    # -------------------------------------------------------------------------

    def test_find_str_and_format_double_asterisk_is_noop(self):
        """'**' appends an empty suffix -- it must not strip the match.

        Regression: the replace_chars branch caught all-asterisk patterns first,
        so '**' silently deleted the matched token.
        """
        self.assertEqual(
            StrUtils.find_str_and_format(["pCube1"], "**", "*Cube*"), ["pCube1"]
        )
        self.assertEqual(
            StrUtils.find_str_and_format(["pCube1"], "***", "*Cube*"), ["pCube1"]
        )

    def test_find_str_and_format_single_asterisk_truncates_at_match(self):
        """'*' is replace-suffix with an empty payload."""
        self.assertEqual(StrUtils.find_str_and_format(["pCube1"], "*", "*Cube*"), ["p"])

    # -------------------------------------------------------------------------
    # strip_suffix Tests
    # -------------------------------------------------------------------------

    def test_strip_suffix_removes_only_a_listed_suffix(self):
        exts = [".fbx", ".usd", ".usda"]
        self.assertEqual(StrUtils.strip_suffix("asset.fbx", exts), "asset")
        self.assertEqual(StrUtils.strip_suffix("asset.FBX", exts), "asset")
        self.assertEqual(StrUtils.strip_suffix("asset.usda", exts), "asset")
        # A dotted token that is not a listed suffix is part of the name.
        self.assertEqual(StrUtils.strip_suffix("asset.v2", exts), "asset.v2")
        self.assertEqual(StrUtils.strip_suffix("asset", exts), "asset")
        self.assertEqual(StrUtils.strip_suffix("asset.fbx", []), "asset.fbx")

    def test_strip_suffix_strips_once_longest_first(self):
        self.assertEqual(StrUtils.strip_suffix("a.fbx.fbx", [".fbx"]), "a.fbx")
        self.assertEqual(StrUtils.strip_suffix("a.usda", [".usd", ".usda"]), "a")

    # -------------------------------------------------------------------------
    # retain_suffix Tests
    # -------------------------------------------------------------------------

    def test_retain_suffix_replaces_recognized_new_suffix(self):
        valid = ["_GRP", "_LOC", "_GEO"]
        self.assertEqual(
            StrUtils.retain_suffix("S00B6_TAG_GRP", "S00B8_TAG_LOC", valid),
            "S00B8_TAG_GRP",
        )
        self.assertEqual(
            StrUtils.retain_suffix("S00B6_TAG_LOC", "S00B8_TAG_LOC", valid),
            "S00B8_TAG_LOC",
        )

    def test_retain_suffix_strips_trailing_digits(self):
        valid = ["_GRP", "_LOC"]
        self.assertEqual(
            StrUtils.retain_suffix("Asset_GRP2", "NewAsset_LOC", valid), "NewAsset_GRP"
        )

    def test_retain_suffix_unknown_new_suffix_kept(self):
        self.assertEqual(
            StrUtils.retain_suffix("Part_GEO", "Detail_HIGH", ["_GEO"]),
            "Detail_HIGH_GEO",
        )

    def test_retain_suffix_any_suffix_when_unrestricted(self):
        self.assertEqual(StrUtils.retain_suffix("Foo_GRP", "Bar_GEO"), "Bar_GRP")
        self.assertEqual(StrUtils.retain_suffix("Foo_GRP", "Bar"), "Bar_GRP")

    def test_retain_suffix_numeric_token_is_not_a_suffix(self):
        self.assertEqual(StrUtils.retain_suffix("Screw_01", "Bolt"), "Bolt")

    def test_retain_suffix_no_suffix_or_not_valid(self):
        self.assertEqual(StrUtils.retain_suffix("Screw", "Bolt"), "Bolt")
        self.assertEqual(StrUtils.retain_suffix("Screw_ABC", "Bolt", ["_GRP"]), "Bolt")

    def test_retain_suffix_not_duplicated_when_new_name_still_carries_it(self):
        valid = ["_GRP", "_GEO"]
        # The append patterns ('**_A', '*_v2') keep the whole old name, so the
        # type suffix was never lost -- a second copy is not a retention.
        self.assertEqual(
            StrUtils.retain_suffix("Sphere_GEO", "Sphere_GEO_A", valid),
            "Sphere_GEO_A",
        )
        self.assertEqual(
            StrUtils.retain_suffix("Master_GRP", "Master_GRP_v2", valid),
            "Master_GRP_v2",
        )

    def test_retain_suffix_keeps_numbering_on_the_new_name(self):
        valid = ["_GEO"]
        # A host's auto-numbered '_GEO1' has to survive: stripping the number
        # and re-appending the bare suffix collapses distinct names onto one.
        self.assertEqual(
            StrUtils.retain_suffix("pCube_GEO1", "pCube_GEO1", valid), "pCube_GEO1"
        )
        self.assertEqual(
            StrUtils.retain_suffix("pCube_GEO1", "pCube_GEO1_A", valid),
            "pCube_GEO1_A",
        )

    # -------------------------------------------------------------------------
    # format_suffix Tests
    # -------------------------------------------------------------------------

    def test_format_suffix_basic(self):
        """Test format_suffix adds suffixes correctly."""
        self.assertEqual(
            StrUtils.format_suffix("p001Cube1", "_suffix", "Cube1"),
            "p001_suffix",
        )

    def test_format_suffix_list_strip(self):
        """Test format_suffix with list of strings to strip.

        Literal entries are end-anchored (see
        test_format_suffix_literal_strip_is_end_anchored), so a list peels
        nested suffixes off in the order given.
        """
        self.assertEqual(
            StrUtils.format_suffix("p001Cube1", "_suffix", ["_GRP", "Cube1"]),
            "p001_suffix",
        )
        self.assertEqual(
            StrUtils.format_suffix("p001_GEO_LOC", "_suffix", ["_LOC", "_GEO"]),
            "p001_suffix",
        )

    def test_format_suffix_literal_strip_is_end_anchored(self):
        """A literal strip token is a SUFFIX, not a substring.

        Bug: any token that merely COMPILED as a regex (i.e. every plain
        string) was substituted out globally, so stripping '_LOC' turned
        'DOOR_LOCKHANDLE' into 'DOORKHANDLE' -- mayatk's
        create_locator_at_object renamed the object mid-name.
        Fixed: 2026-08-25
        """
        affixes = ("_GRP", "_LOC", "_GEO")
        # Mid-name occurrences are left alone.
        self.assertEqual(
            StrUtils.format_suffix("DOOR_LOCKHANDLE", "", affixes),
            "DOOR_LOCKHANDLE",
        )
        self.assertEqual(
            StrUtils.format_suffix("DOOR_LOCKHANDLE_GEO", "_LOC", affixes),
            "DOOR_LOCKHANDLE_LOC",
        )
        # A real trailing affix still comes off, repeatedly and in list order.
        self.assertEqual(StrUtils.format_suffix("pCube_LOC", "", affixes), "pCube")
        self.assertEqual(StrUtils.format_suffix("pCube_GEO_LOC", "", affixes), "pCube")
        # A token that spells a regex still matches anywhere.
        self.assertEqual(StrUtils.format_suffix("a1b2c3", "", r"\d"), "abc")
        # An empty entry is a no-op, not an infinite loop.
        self.assertEqual(StrUtils.format_suffix("pCube", "", ["", "_LOC"]), "pCube")

    def test_format_suffix_strip_trailing(self):
        """Test format_suffix with strip_trailing option."""
        self.assertEqual(
            StrUtils.format_suffix("p001Cube1", "_suffix", "", True),
            "p001Cube_suffix",
        )

    def test_format_suffix_strip_chars(self):
        """Test format_suffix with strip_chars option."""
        self.assertEqual(
            StrUtils.format_suffix("pCube_GEO1", "_suffix", "", True, True),
            "pCube_suffix",
        )

    def test_format_suffix_empty_suffix(self):
        """Test format_suffix with empty suffix."""
        self.assertEqual(
            StrUtils.format_suffix("test", "", ""),
            "test",
        )

    def test_format_suffix_no_strip(self):
        """Test format_suffix with nothing to strip."""
        self.assertEqual(
            StrUtils.format_suffix("hello", "_end", "xyz"),
            "hello_end",
        )

    def test_format_suffix_strip_trailing_ints_preserves_underscore_separated(self):
        """Verify strip_trailing_ints only strips digits directly appended to the
        name (e.g. CHECKLIST01 -> CHECKLIST) and preserves intentional underscore-
        separated numbering (e.g. CHECKLIST_01 stays CHECKLIST_01).

        Bug: regex r'\\d+$' stripped digits regardless of preceding underscore.
        Fixed: 2026-03-02
        """
        # Digits directly appended — should be stripped
        self.assertEqual(
            StrUtils.format_suffix("CHECKLIST01", "", "", strip_trailing_ints=True),
            "CHECKLIST",
        )
        # Underscore-separated digits — should be preserved
        self.assertEqual(
            StrUtils.format_suffix("CHECKLIST_01", "", "", strip_trailing_ints=True),
            "CHECKLIST_01",
        )
        # Single digit directly appended
        self.assertEqual(
            StrUtils.format_suffix("pCube1", "", "", strip_trailing_ints=True),
            "pCube",
        )
        # Single digit after underscore — preserved
        self.assertEqual(
            StrUtils.format_suffix("pCube_1", "", "", strip_trailing_ints=True),
            "pCube_1",
        )

    # -------------------------------------------------------------------------
    # alpha_sequence Tests
    # -------------------------------------------------------------------------

    def test_alpha_sequence_single_letter(self):
        """Indices 0-25 produce A-Z."""
        self.assertEqual(StrUtils.alpha_sequence(0), "A")
        self.assertEqual(StrUtils.alpha_sequence(1), "B")
        self.assertEqual(StrUtils.alpha_sequence(25), "Z")

    def test_alpha_sequence_double_letter(self):
        """Indices 26+ wrap to AA, AB, ..., AZ, BA."""
        self.assertEqual(StrUtils.alpha_sequence(26), "AA")
        self.assertEqual(StrUtils.alpha_sequence(27), "AB")
        self.assertEqual(StrUtils.alpha_sequence(51), "AZ")
        self.assertEqual(StrUtils.alpha_sequence(52), "BA")

    def test_alpha_sequence_triple_letter(self):
        """Index 702 wraps to AAA (after ZZ at 701)."""
        self.assertEqual(StrUtils.alpha_sequence(701), "ZZ")
        self.assertEqual(StrUtils.alpha_sequence(702), "AAA")

    def test_alpha_sequence_negative_raises(self):
        """Negative indices raise ValueError."""
        with self.assertRaises(ValueError):
            StrUtils.alpha_sequence(-1)

    # -------------------------------------------------------------------------
    # sequential_suffixes Tests
    # -------------------------------------------------------------------------

    def test_sequential_suffixes_letters_under_threshold(self):
        """Counts at or below the switch threshold return uppercase letters."""
        self.assertEqual(StrUtils.sequential_suffixes(0), [])
        self.assertEqual(StrUtils.sequential_suffixes(3), ["A", "B", "C"])
        self.assertEqual(
            StrUtils.sequential_suffixes(26),
            [chr(ord("A") + i) for i in range(26)],
        )

    def test_sequential_suffixes_numeric_above_threshold(self):
        """Counts above the threshold fall back to zero-padded numerics."""
        out = StrUtils.sequential_suffixes(27)
        self.assertEqual(len(out), 27)
        self.assertEqual(out[0], "01")
        self.assertEqual(out[26], "27")
        # Padding widens to match the count's digit length.
        out_120 = StrUtils.sequential_suffixes(120)
        self.assertEqual(out_120[0], "001")
        self.assertEqual(out_120[-1], "120")

    def test_sequential_suffixes_lowercase(self):
        """``lowercase=True`` returns lowercase letters in the letter scheme."""
        self.assertEqual(
            StrUtils.sequential_suffixes(3, lowercase=True), ["a", "b", "c"]
        )
        # Lowercase is irrelevant once we're in numeric mode.
        out = StrUtils.sequential_suffixes(40, lowercase=True)
        self.assertTrue(all(s.isdigit() for s in out))

    def test_sequential_suffixes_custom_switch_at(self):
        """``switch_at`` lets callers force the numeric branch earlier."""
        self.assertEqual(
            StrUtils.sequential_suffixes(5, switch_at=3)[:3], ["01", "02", "03"]
        )

    # -------------------------------------------------------------------------
    # sequence_names Tests (the suffix-by-location plan both DCCs share)
    # -------------------------------------------------------------------------

    def test_sequence_names_numbers_in_the_given_order(self):
        """Old numbers are stripped and each name gets its place."""
        out = StrUtils.sequence_names(
            {"a": "tile12", "b": "tile_3"},
            order=lambda keys: sorted(keys, reverse=True),
            strip_trailing_ints=True,
        )
        self.assertEqual(list(out.items()), [("b", "tile_01"), ("a", "tile_02")])

    def test_sequence_names_takes_plain_names(self):
        self.assertEqual(
            StrUtils.sequence_names(["rock"], alphabetical=True),
            {"rock": "rock_A"},
        )

    def test_sequence_names_number_separators(self):
        """Blender numbers a duplicate ``tile.001``: the dot goes with it."""
        names = {"x": "tile.001", "y": "tile.002"}
        kept = StrUtils.sequence_names(names, strip_trailing_ints=True)
        self.assertEqual(kept, {"x": "tile._01", "y": "tile._02"})
        dotted = StrUtils.sequence_names(
            names, strip_trailing_ints=True, number_separators="._"
        )
        self.assertEqual(dotted, {"x": "tile_01", "y": "tile_02"})

    def test_sequence_names_rerun_strips_only_its_own_letters(self):
        """A batch's run of letters from A is this tool's; a lone side marker
        (``_L``) is content and stays."""
        rerun = StrUtils.sequence_names(
            {"1": "tile_A", "2": "tile_B", "3": "tile_C"}, alphabetical=True
        )
        self.assertEqual(list(rerun.values()), ["tile_A", "tile_B", "tile_C"])
        side = StrUtils.sequence_names({"1": "arm_L", "2": "arm_R"}, alphabetical=True)
        self.assertEqual(list(side.values()), ["arm_L_A", "arm_R_B"])

    def test_sequence_names_independent_groups_keep_a_type_suffix(self):
        """Each base numbers on its own; a kept type suffix moves to the end
        (and is dropped with ``strip_defined_suffixes``)."""
        names = {
            "c1": "Container_01_GRP",
            "c2": "Container_02_GRP",
            "p1": "pipe7",
        }
        kept = StrUtils.sequence_names(
            names,
            strip_trailing_ints=True,
            valid_suffixes=["_GRP"],
            independent_groups=True,
        )
        self.assertEqual(
            kept,
            {"c1": "Container_01_GRP", "c2": "Container_02_GRP", "p1": "pipe_01"},
        )
        dropped = StrUtils.sequence_names(
            names,
            strip_trailing_ints=True,
            strip_defined_suffixes=True,
            valid_suffixes=["_GRP"],
            independent_groups=True,
        )
        self.assertEqual(dropped["c2"], "Container_02")
        ungrouped = StrUtils.sequence_names(
            names,
            strip_trailing_ints=True,
            strip_defined_suffixes=True,
            valid_suffixes=["_GRP"],
        )
        self.assertEqual(
            ungrouped,
            {"c1": "Container_01", "c2": "Container_02", "p1": "pipe_03"},
        )

    # -------------------------------------------------------------------------
    # resolve_name_collisions Tests
    # -------------------------------------------------------------------------

    def test_resolve_collisions_alpha_basic(self):
        """Three colliding mats get _A, _B, _C; lone wood3 just strips to wood."""
        result = StrUtils.resolve_name_collisions(
            ["mat", "mat1", "mat2", "wood3"],
            strip_trailing_ints=True,
            collision_suffix="alpha",
        )
        self.assertEqual(
            result,
            {"mat": "mat_A", "mat1": "mat_B", "mat2": "mat_C", "wood3": "wood"},
        )

    def test_resolve_collisions_single_member_strips_to_base(self):
        """A non-colliding name still strips to base regardless of suffix scheme."""
        result = StrUtils.resolve_name_collisions(
            ["mat3"], strip_trailing_ints=True, collision_suffix="alpha"
        )
        self.assertEqual(result, {"mat3": "mat"})

    def test_resolve_collisions_no_change_omitted(self):
        """A name already at its target base does not appear in the result."""
        result = StrUtils.resolve_name_collisions(
            ["mat"], strip_trailing_ints=True, collision_suffix="alpha"
        )
        self.assertEqual(result, {})

    def test_resolve_collisions_none_keeps_originals(self):
        """collision_suffix=None leaves multi-member groups unchanged."""
        result = StrUtils.resolve_name_collisions(
            ["mat", "mat1"], strip_trailing_ints=True, collision_suffix=None
        )
        self.assertEqual(result, {})

    def test_resolve_collisions_none_still_strips_singletons(self):
        """Even with collision_suffix=None, single-member groups strip to base."""
        result = StrUtils.resolve_name_collisions(
            ["wood3"], strip_trailing_ints=True, collision_suffix=None
        )
        self.assertEqual(result, {"wood3": "wood"})

    def test_resolve_collisions_numeric(self):
        """Numeric scheme zero-pads to width = max(2, len(str(count)))."""
        result = StrUtils.resolve_name_collisions(
            ["mat", "mat1", "mat2"],
            strip_trailing_ints=True,
            collision_suffix="numeric",
        )
        self.assertEqual(result, {"mat": "mat_01", "mat1": "mat_02", "mat2": "mat_03"})

    def test_resolve_collisions_numeric_pads_for_large_groups(self):
        """100+ members -> 3-digit padding."""
        names = [f"x{i}" if i else "x" for i in range(100)]
        result = StrUtils.resolve_name_collisions(
            names, strip_trailing_ints=True, collision_suffix="numeric"
        )
        self.assertEqual(result["x"], "x_001")
        self.assertEqual(result["x99"], "x_100")

    def test_resolve_collisions_callable_scheme(self):
        """Custom callable suffix(i, count) is honored."""
        result = StrUtils.resolve_name_collisions(
            ["mat", "mat1"],
            strip_trailing_ints=True,
            collision_suffix=lambda i, count: f"v{i}",
        )
        self.assertEqual(result, {"mat": "mat_v0", "mat1": "mat_v1"})

    def test_resolve_collisions_preserves_input_order(self):
        """Within a group, suffixes are assigned in input order."""
        result = StrUtils.resolve_name_collisions(
            ["mat2", "mat", "mat1"],
            strip_trailing_ints=True,
            collision_suffix="alpha",
        )
        self.assertEqual(result, {"mat2": "mat_A", "mat": "mat_B", "mat1": "mat_C"})

    def test_resolve_collisions_empty_base_skipped(self):
        """Names that strip to empty are omitted from grouping."""
        result = StrUtils.resolve_name_collisions(
            ["123", "mat", "mat1"],
            strip_trailing_ints=True,
            collision_suffix="alpha",
        )
        self.assertNotIn("123", result)
        self.assertEqual(result, {"mat": "mat_A", "mat1": "mat_B"})

    def test_resolve_collisions_custom_separator(self):
        """suffix_separator is used between base and suffix."""
        result = StrUtils.resolve_name_collisions(
            ["mat", "mat1"],
            strip_trailing_ints=True,
            collision_suffix="alpha",
            suffix_separator="-",
        )
        self.assertEqual(result, {"mat": "mat-A", "mat1": "mat-B"})

    def test_resolve_collisions_alpha_27_members(self):
        """Group of 27 wraps from Z to AA."""
        names = [f"x{i}" if i else "x" for i in range(27)]
        result = StrUtils.resolve_name_collisions(
            names, strip_trailing_ints=True, collision_suffix="alpha"
        )
        self.assertEqual(result["x"], "x_A")
        self.assertEqual(result["x25"], "x_Z")
        self.assertEqual(result["x26"], "x_AA")

    # -------------------------------------------------------------------------
    # replace_placeholders Tests
    # -------------------------------------------------------------------------

    def test_replace_placeholders_basic(self):
        self.assertEqual(StrUtils.replace_placeholders("{a}_{b}", a="x", b="y"), "x_y")

    def test_replace_placeholders_format_spec(self):
        self.assertEqual(StrUtils.replace_placeholders("v{n:03d}", n=5), "v005")

    def test_replace_placeholders_missing_preserves_placeholder(self):
        self.assertEqual(StrUtils.replace_placeholders("{a}_{b}", a="x"), "x_{b}")

    def test_replace_placeholders_missing_preserves_format_spec(self):
        # The bug fixed in SafeFormatter.format_field: unresolved {n:03d}
        # used to collapse to {n}, losing padding for a second pass.
        self.assertEqual(
            StrUtils.replace_placeholders("{stem}_v{n:03d}", stem="shot"),
            "shot_v{n:03d}",
        )
        self.assertEqual(
            StrUtils.replace_placeholders("{user}_{stem}_v{n:03d}", user="maya"),
            "maya_{stem}_v{n:03d}",
        )

    def test_replace_placeholders_two_stage_substitution(self):
        # Stage 1 leaves {n:03d} intact; stage 2 applies the spec.
        stage1 = StrUtils.replace_placeholders("{user}_{stem}_v{n:03d}", user="m")
        self.assertEqual(stage1.format(stem="shot", n=7), "m_shot_v007")

    def test_replace_placeholders_other_format_specs_preserved(self):
        self.assertEqual(StrUtils.replace_placeholders("{key:>10}"), "{key:>10}")
        self.assertEqual(StrUtils.replace_placeholders("{key:.4f}"), "{key:.4f}")

    def test_replace_placeholders_preserves_a_positional_field(self):
        """This takes keywords only, so a positional field has no value — it is
        preserved like any other missing key rather than raising IndexError out
        of the formatter. Every caller resolves text a USER typed into a pattern
        field, where a stray brace pair is a typo, not a reason to abort a run."""
        self.assertEqual(StrUtils.replace_placeholders("{}", name="x"), "{0}")
        self.assertEqual(StrUtils.replace_placeholders("{0}_v", name="x"), "{0}_v")
        # It must not swallow a real keyword sitting beside it.
        self.assertEqual(StrUtils.replace_placeholders("{}{n}", n="7"), "{0}7")
        self.assertEqual(StrUtils.resolve_placeholders("{}")["result"], "{0}")

    # -------------------------------------------------------------------------
    # replace_delimited Tests
    # -------------------------------------------------------------------------

    def test_replace_delimited_never_rescans_an_inserted_value(self):
        """A value is inserted as it is: a placeholder spelled inside one (a
        value a person typed, a file path) is text, never filled by a later
        key. Every script template is rendered through this."""
        self.assertEqual(
            StrUtils.replace_delimited("A = __A__", {"A": "'__B__'", "B": "2"}),
            "A = '__B__'",
        )

    def test_replace_delimited_prefers_the_longer_token(self):
        """With an empty suffix one token can begin another: the longer one
        wins, whatever order the context lists them in."""
        self.assertEqual(
            StrUtils.replace_delimited("$AB $A", {"A": 1, "AB": 2}, prefix="$", suffix=""),
            "2 1",
        )

    def test_replace_delimited_keeps_values_and_delimiters_literal(self):
        self.assertEqual(
            StrUtils.replace_delimited(
                "p = r'__P__'; n = __N__; __X____N__", {"P": "C:\\new\\1", "N": 3}
            ),
            "p = r'C:\\new\\1'; n = 3; __X__3",
        )
        self.assertEqual(
            StrUtils.replace_delimited(
                "a: (*A*); b: (*B*)", {"A": "x", "B": "y"}, prefix="(*", suffix="*)"
            ),
            "a: x; b: y",
        )
        self.assertEqual(StrUtils.replace_delimited("__A__", {}), "__A__")

    # -------------------------------------------------------------------------
    # resolve_placeholders Tests
    # -------------------------------------------------------------------------

    def test_resolve_placeholders_reports_resolved_and_unresolved(self):
        info = StrUtils.resolve_placeholders(
            "{root}/{name}_{ver:03d}", root="C:/p", name="shot"
        )
        # Unresolved tokens keep their format spec verbatim (see replace_placeholders).
        self.assertEqual(info["result"], "C:/p/shot_{ver:03d}")
        self.assertEqual(info["fields"], ["root", "name", "ver"])
        self.assertEqual(info["resolved"], {"root": "C:/p", "name": "shot"})
        self.assertEqual(info["unresolved"], ["ver"])

    def test_resolve_placeholders_result_matches_replace_placeholders(self):
        """The 'result' key must be byte-identical to replace_placeholders."""
        tmpl = "{scenes}/{name}/{missing}"
        info = StrUtils.resolve_placeholders(tmpl, scenes="scenes", name="shot")
        self.assertEqual(
            info["result"],
            StrUtils.replace_placeholders(tmpl, scenes="scenes", name="shot"),
        )

    def test_resolve_placeholders_first_seen_order_and_dedup(self):
        """Fields are first-seen order; repeats collapse to one entry."""
        info = StrUtils.resolve_placeholders("{b}{a}{b}{c}", a="1")
        self.assertEqual(info["fields"], ["b", "a", "c"])
        self.assertEqual(info["unresolved"], ["b", "c"])
        self.assertEqual(info["resolved"], {"a": "1"})

    def test_resolve_placeholders_index_access_reports_base_name(self):
        """Index access reduces to the base name in the reported fields."""
        info = StrUtils.resolve_placeholders("{parts[0]}", parts=["a", "b"])
        self.assertEqual(info["fields"], ["parts"])
        self.assertIn("parts", info["resolved"])

    def test_resolve_placeholders_stringifies_values(self):
        info = StrUtils.resolve_placeholders("{n}", n=5)
        self.assertEqual(info["resolved"], {"n": "5"})

    def test_resolve_placeholders_empty_template(self):
        info = StrUtils.resolve_placeholders("no placeholders here")
        self.assertEqual(info["fields"], [])
        self.assertEqual(info["unresolved"], [])
        self.assertEqual(info["result"], "no placeholders here")

    # -------------------------------------------------------------------------
    # Name patterns: one wildcard for the default, {tokens} for the rest
    # -------------------------------------------------------------------------

    def test_expand_wildcard_is_positional_so_affixes_compose(self):
        """Unlike find_str_and_format's mode-flag asterisk, this one is a slot:
        a prefix and a suffix land in a single pass, and a blank is the bare
        default."""
        for text, expected in (
            ("", "{name}"),
            ("   ", "{name}"),
            ("*", "{name}"),
            ("*_export", "{name}_export"),
            ("WIP_*", "WIP_{name}"),
            ("WIP_*_export", "WIP_{name}_export"),
            ("asset", "asset"),
        ):
            with self.subTest(text=text):
                self.assertEqual(StrUtils.expand_wildcard(text), expected)

    def test_expand_wildcard_honors_a_custom_key_and_token(self):
        self.assertEqual(
            StrUtils.expand_wildcard("v_%", key="stem", wildcard="%"), "v_{stem}"
        )

    def test_to_legal_filename_removes_only_what_an_os_rejects(self):
        """The permissive counterpart to to_legal_name: a dash, a dot and a
        version token all survive."""
        self.assertEqual(StrUtils.to_legal_filename("asset-v2.hero"), "asset-v2.hero")
        self.assertEqual(StrUtils.to_legal_filename("a:b?.fbx"), "ab.fbx")
        self.assertEqual(StrUtils.to_legal_filename("a|b", replacement="_"), "a_b")

    def test_to_legal_filename_reports_each_illegal_char_once(self):
        legal, found = StrUtils.to_legal_filename("a:b:c?d", report=True)
        self.assertEqual(legal, "abcd")
        self.assertEqual(found, [":", "?"])

    def test_name_pattern_context_supplies_the_universal_tokens(self):
        ctx = StrUtils.name_pattern_context(name="myScene")
        self.assertEqual(set(StrUtils.NAME_PATTERN_TOKENS) - set(ctx), set())
        self.assertRegex(ctx["date"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertRegex(ctx["time"], r"^\d{2}-\d{2}-\d{2}$")
        self.assertEqual(ctx["name"], "myScene")

    def test_name_pattern_context_lets_the_caller_override_a_token(self):
        self.assertEqual(StrUtils.name_pattern_context(date="fixed")["date"], "fixed")

    def test_resolve_name_pattern_composes_wildcard_and_placeholders(self):
        ctx = {"name": "myScene", "folder": "hero"}
        for pattern, expected in (
            ("", "myScene"),
            ("*", "myScene"),
            ("WIP_*_export", "WIP_myScene_export"),
            ("{folder}_*", "hero_myScene"),
            ("asset", "asset"),
        ):
            with self.subTest(pattern=pattern):
                self.assertEqual(
                    StrUtils.resolve_name_pattern(pattern, ctx)["name"], expected
                )

    def test_resolve_name_pattern_reports_rather_than_logs(self):
        """Diagnostics come back as data so each caller reports at its own
        severity, through its own logger."""
        result = StrUtils.resolve_name_pattern("{nope}_a?b", {"name": "x"})
        self.assertEqual(result["name"], "{nope}_ab")
        self.assertEqual(result["unresolved"], ["nope"])
        self.assertEqual(result["dropped"], ["?"])
        self.assertIsNone(result["error"])

    def test_resolve_name_pattern_falls_back_when_nothing_survives(self):
        """A pattern that resolves to NOTHING is not a name — a lone '?' drops to
        empty, and a caller joining that onto a directory would write a file that
        is only an extension."""
        result = StrUtils.resolve_name_pattern("?", {"name": "myScene"})
        self.assertEqual(result["name"], "myScene")
        self.assertEqual(result["dropped"], ["?"])

    def test_resolve_name_pattern_survives_a_positional_field(self):
        """A stray brace pair is a typo in a filename field, not a crash."""
        self.assertEqual(
            StrUtils.resolve_name_pattern("{}", {"name": "myScene"})["name"], "{0}"
        )

    def test_resolve_name_pattern_survives_a_malformed_pattern(self):
        result = StrUtils.resolve_name_pattern("{bad", {"name": "x"})
        self.assertEqual(result["name"], "{bad")
        self.assertTrue(result["error"])

    def test_resolve_name_pattern_legalizes_a_malformed_pattern_too(self):
        """A stray brace does not exempt the rest of the pattern: ``{bad?`` came
        back unsanitized with nothing reported dropped, and Windows refused the
        file at the write."""
        result = StrUtils.resolve_name_pattern("{bad?", {"name": "x"})
        self.assertTrue(result["error"])
        self.assertEqual(result["name"], "{bad")
        self.assertEqual(result["dropped"], ["?"])
        self.assertEqual(result["template"].format(), result["name"])

    def test_resolve_name_pattern_hands_back_the_form_a_preview_resolves(self):
        """'expanded' is what a tooltip renders, so the preview and the export
        resolve the same string."""
        result = StrUtils.resolve_name_pattern("WIP_*", {"name": "myScene"})
        self.assertEqual(result["expanded"], "WIP_{name}")

    def test_resolve_name_pattern_keeps_a_later_stage_s_placeholder_intact(self):
        """A version counter resolves against a folder AFTER the name is known, so
        it has to come through verbatim -- format spec and all (the ':' in
        {n:03d} is illegal in a filename and used to be dropped) -- and must not
        read as an unresolved token."""
        result = StrUtils.resolve_name_pattern(
            "*_v{n:03d}", {"name": "myScene"}, keep=("n",)
        )
        self.assertEqual(result["name"], "myScene_v{n:03d}")
        self.assertEqual(result["kept"], ["n"])
        self.assertEqual(result["unresolved"], [])
        self.assertEqual(result["dropped"], [])
        self.assertEqual(result["template"].format(n=4), "myScene_v004")

    def test_resolve_name_pattern_still_legalizes_around_a_kept_placeholder(self):
        result = StrUtils.resolve_name_pattern(
            "a?{n}:b{nope}", {"name": "x"}, keep=("n",)
        )
        self.assertEqual(result["name"], "a{n}b{nope}")
        self.assertEqual(result["dropped"], ["?", ":"])
        self.assertEqual(result["unresolved"], ["nope"])

    def test_resolve_name_pattern_template_escapes_a_brace_a_value_carries(self):
        """A scene named 'a{b}' must not turn into a format field downstream."""
        result = StrUtils.resolve_name_pattern("*_{n}", {"name": "a{b}"}, keep=("n",))
        self.assertEqual(result["template"], "a{{b}}_{n}")
        self.assertEqual(result["template"].format(n=7), "a{b}_7")

    def test_resolve_name_pattern_without_a_kept_field_is_unchanged(self):
        """keep is opt-in: a pattern naming no kept field resolves exactly as
        before, and its template formats straight back to the name."""
        for keep in ((), ("n",)):
            with self.subTest(keep=keep):
                result = StrUtils.resolve_name_pattern(
                    "WIP_*_{nope}", {"name": "s"}, keep=keep
                )
                self.assertEqual(result["name"], "WIP_s_{nope}")
                self.assertEqual(result["kept"], [])
                self.assertEqual(result["unresolved"], ["nope"])
                self.assertEqual(result["template"].format(), "WIP_s_{nope}")

    # -------------------------------------------------------------------------
    # Inline regex modifier -- {token:PATTERN->REPLACEMENT}
    # -------------------------------------------------------------------------

    def test_split_regex_modifier_only_claims_a_spec_with_a_delimiter(self):
        """A modifier and an ordinary format spec share the spec slot, so the
        delimiter is what tells them apart -- otherwise {n:03d} would be read as
        a regex and every counter would break."""
        self.assertEqual(StrUtils.split_regex_modifier("_bar.*->"), ("_bar.*", ""))
        self.assertEqual(StrUtils.split_regex_modifier("a=>b"), ("a", "b"))
        self.assertIsNone(StrUtils.split_regex_modifier("03d"))
        self.assertIsNone(StrUtils.split_regex_modifier(""))

    def test_split_regex_modifier_does_not_split_on_alternation(self):
        """`|` is regex ALTERNATION, not a delimiter: the retired RegEx field
        split on it, which made `(foo|bar)->baz` unwritable."""
        self.assertEqual(
            StrUtils.split_regex_modifier("(foo|bar)->baz"), ("(foo|bar)", "baz")
        )

    def test_apply_regex_modifier_returns_the_error_rather_than_raising(self):
        """The text is typed by a user mid-edit, where half a regex is a
        keystroke -- not a reason to abort an export."""
        value, error = StrUtils.apply_regex_modifier("asset", "(->")
        self.assertEqual(value, "asset")
        self.assertIn("invalid regex", error)

    def test_resolve_name_pattern_applies_an_inline_regex_modifier(self):
        ctx = {"name": "test_scene_bar_old", "folder": "assets"}
        for pattern, expected in (
            ("{name:_bar.*->}", "test_scene"),
            ("{name:(foo|scene)->asset}", "test_asset_bar_old"),
            ("WIP_{name:^test_->}", "WIP_scene_bar_old"),
            ("{folder:^a->A}", "Assets"),
        ):
            with self.subTest(pattern=pattern):
                self.assertEqual(
                    StrUtils.resolve_name_pattern(pattern, ctx)["name"], expected
                )

    def test_resolve_name_pattern_modifier_composes_with_a_kept_counter(self):
        """The two spec grammars must coexist in ONE pattern: a modifier on the
        name, a format spec on the counter a later stage fills."""
        result = StrUtils.resolve_name_pattern(
            "{name:_bar.*->}_v{n:03d}", {"name": "test_scene_bar_old"}, keep=("n",)
        )
        self.assertEqual(result["name"], "test_scene_v{n:03d}")
        self.assertEqual(result["template"].format(n=4), "test_scene_v004")

    def test_resolve_name_pattern_reports_an_invalid_modifier(self):
        result = StrUtils.resolve_name_pattern("{name:(->}", {"name": "asset"})
        self.assertEqual(result["name"], "asset")
        self.assertEqual(len(result["regex_errors"]), 1)
        self.assertIn("invalid regex", result["regex_errors"][0][1])

    def test_attach_modifier_gives_a_bare_token_the_spec(self):
        self.assertEqual(
            StrUtils.attach_modifier("WIP_{scene}_v{n:03d}", "scene", "_bar.*->"),
            "WIP_{scene:_bar.*->}_v{n:03d}",
        )

    def test_attach_modifier_leaves_an_explicit_spec_alone(self):
        """What the user wrote inline outranks a folded default -- otherwise a
        migration would overwrite the rule it is meant to preserve."""
        self.assertEqual(
            StrUtils.attach_modifier("{scene:^a->b}", "scene", "_bar.*->"),
            "{scene:^a->b}",
        )

    def test_attach_modifier_touches_no_other_token(self):
        self.assertEqual(
            StrUtils.attach_modifier("{folder}_{scene}", "scene", "x->y"),
            "{folder}_{scene:x->y}",
        )

    def test_attach_modifier_preserves_escaped_braces(self):
        self.assertEqual(
            StrUtils.attach_modifier("{{lit}}_{scene}", "scene", "x->y"),
            "{{lit}}_{scene:x->y}",
        )

    def test_expand_wildcard_leaves_a_star_inside_a_token_alone(self):
        r"""REGRESSION: the wildcard is literal-text sugar. Expanding a `*` inside
        a token rewrote the regex quantifier in an inline modifier --
        `{name:_bar.*->}` became `{name:_bar.{name}->}` -- silently breaking
        every pattern using `.*`, `\d*` or `[a-z]*`."""
        self.assertEqual(StrUtils.expand_wildcard("{name:_bar.*->}"), "{name:_bar.*->}")
        self.assertEqual(
            StrUtils.expand_wildcard(r"WIP_*_{name:_v\d*->}"),
            r"WIP_{name}_{name:_v\d*->}",
        )
        # the literal-text wildcard still expands, and escaped braces survive
        self.assertEqual(StrUtils.expand_wildcard("{{lit}}_*"), "{{lit}}_{name}")

    def test_resolve_name_pattern_malformed_template_formats_back_verbatim(self):
        result = StrUtils.resolve_name_pattern("{bad_{n}", {"name": "x"}, keep=("n",))
        self.assertTrue(result["error"])
        self.assertEqual(result["kept"], [])
        self.assertEqual(result["template"].format(), result["name"])

    # -------------------------------------------------------------------------
    # Regression tests (audit fixes)
    # -------------------------------------------------------------------------

    def test_insert_negative_occurrence_inserts_at_last(self):
        """insert with a negative occurrence must locate the Nth match from the
        right and insert there. Previously it replaced the delimiter with spaces
        (a no-op only when the delimiter itself was a space) so any non-space
        delimiter silently no-oped."""
        self.assertEqual(
            StrUtils.insert("a.b.c.d", "X", ".", occurrence=-1), "a.b.c.Xd"
        )
        # -2 -> second-from-last dot (position 3), insert after it.
        self.assertEqual(
            StrUtils.insert("a.b.c.d", "X", ".", occurrence=-2), "a.b.Xc.d"
        )
        # before=True places the insert ahead of the matched delimiter.
        self.assertEqual(
            StrUtils.insert("a.b.c.d", "X", ".", occurrence=-1, before=True),
            "a.b.cX.d",
        )

    def test_insert_positive_occurrence_by_position(self):
        """Positive occurrence is 1-based and selects the Nth match from the left."""
        self.assertEqual(StrUtils.insert("a.b.c.d", "X", ".", occurrence=1), "a.Xb.c.d")
        self.assertEqual(StrUtils.insert("a.b.c.d", "X", ".", occurrence=2), "a.b.Xc.d")
        # Out-of-range occurrence returns the source unchanged.
        self.assertEqual(StrUtils.insert("a.b.c.d", "X", ".", occurrence=9), "a.b.c.d")

    def test_set_case_none_returns_string_unchanged(self):
        """set_case(case=None) is the documented 'no transform': the string comes
        back unchanged instead of raising TypeError from getattr(string, None)."""
        self.assertEqual(StrUtils.set_case("fooBar", case=None), "fooBar")
        self.assertEqual(
            StrUtils.set_case(["fooBar", "baz"], case=None), ["fooBar", "baz"]
        )

    def test_find_str_and_format_replace_prefix_drops_matched_prefix(self):
        """Case-sensitive replace_prefix must drop the matched prefix, matching the
        ignore_case branch's behavior (previously it re-embedded the old prefix)."""
        self.assertEqual(
            StrUtils.find_str_and_format(["oldSuffix"], to="new*", fltr="old*"),
            ["newSuffix"],
        )
        # Parity with the ignore_case path on the same input.
        self.assertEqual(
            StrUtils.find_str_and_format(
                ["oldSuffix"], to="new*", fltr="old*", ignore_case=True
            ),
            ["newSuffix"],
        )

    def test_find_str_and_format_no_filter_prepends_like_it_appends(self):
        """With no filter text to drop, replace_prefix falls back to a plain
        prepend -- the mirror of replace_suffix, as this method's Note promises.
        It used to return the string untouched on that side only."""
        self.assertEqual(
            StrUtils.find_str_and_format(["body"], to="GEO_*"), ["GEO_body"]
        )
        self.assertEqual(
            StrUtils.find_str_and_format(["body"], to="*_GEO"), ["body_GEO"]
        )

    def test_get_matching_hierarchy_items_multichar_string_delimiter(self):
        """A multi-char delimiter string (each char a delimiter) must split the
        target the same way it splits the items; previously the target was left
        unsplit so nothing matched."""
        items = ["a.b.c", "a.b", "a"]
        self.assertEqual(
            StrUtils.get_matching_hierarchy_items(
                items, "a.b", downstream=True, delimiters=".|"
            ),
            ["a.b.c"],
        )
        # The equivalent list form yields the same result.
        self.assertEqual(
            StrUtils.get_matching_hierarchy_items(
                items, "a.b", downstream=True, delimiters=[".", "|"]
            ),
            ["a.b.c"],
        )

    # ------------------------------------------------------------ to_legal_name
    def test_to_legal_name_replaces_every_non_alphanumeric(self):
        """One character in, one out -- the switchboard's objectName rule."""
        self.assertEqual(
            StrUtils.to_legal_name("Convert Textures (2K)"), "Convert_Textures__2K_"
        )
        self.assertEqual(StrUtils.to_legal_name("plain"), "plain")
        self.assertEqual(StrUtils.to_legal_name(""), "")

    def test_to_legal_name_is_positional_where_sanitize_collapses(self):
        """The distinction that makes it a separate rule, not a `sanitize` call.

        `sanitize` lowercases, collapses runs of the replacement char and
        strips trailing ones. Reusing it here would map two DIFFERENT
        definition names onto one objectName, and the objectName is the key a
        headless reader (`ExportProfile.widget_key`) looks the widget up by --
        so the collision would silently hand one widget's value to the other.
        """
        self.assertNotEqual(
            StrUtils.to_legal_name("a  b"), StrUtils.to_legal_name("a b")
        )
        self.assertEqual(StrUtils.to_legal_name("a  b"), "a__b")
        self.assertEqual(StrUtils.sanitize("a  b"), StrUtils.sanitize("a b"))
        # Case and trailing separators survive here and do not in sanitize.
        self.assertEqual(StrUtils.to_legal_name("Name "), "Name_")
        self.assertEqual(StrUtils.to_legal_name("MiXeD"), "MiXeD")

    # ----------------------------------------------------------- legal names
    def test_is_legal_name_is_the_pattern_every_carrier_keeps(self):
        for name in ("Shot_01", "_x", "A", "Fade__In", "Wipe_Out_", "007"):
            self.assertTrue(StrUtils.is_legal_name(name), name)
        for name in ("", "Step 4.1", "a-b", "é", "a b", None, 5):
            self.assertFalse(StrUtils.is_legal_name(name), repr(name))

    def test_name_error_explains_and_never_repairs(self):
        """The refusal names every offending character once, in order, and a
        legal name is accepted exactly as typed (nothing to report)."""
        self.assertIsNone(StrUtils.name_error("Fade__In"))
        error = StrUtils.name_error("Step 4.1-b.c")
        self.assertIn("'Step 4.1-b.c' has a space, '.', '-'", error)
        self.assertIn(StrUtils.LEGAL_NAME_RULE, error)
        self.assertEqual(error.count("'.'"), 1)
        self.assertEqual(StrUtils.name_error(""), "Names cannot be empty.")
        self.assertEqual(
            StrUtils.name_error("a b", subject="shot names", reason="because x"),
            "'a b' has a space: shot names use letters, digits and '_' only, "
            "because x.",
        )

    def test_to_legal_name_output_is_always_legal(self):
        """The converter and the checker describe ONE rule."""
        for name in ("Convert Textures (2K)", "a  b", "x-y.z", "é!"):
            self.assertTrue(StrUtils.is_legal_name(StrUtils.to_legal_name(name)))

    def test_legal_name_matcher_is_the_inverse_of_to_legal_name(self):
        """Every original that converts to a legal name matches its pattern,
        and a different spelling of the letters does not."""
        for original in ("my ui", "my_ui", "my-ui", "my.ui"):
            legal = StrUtils.to_legal_name(original)
            self.assertEqual(legal, "my_ui")
            self.assertIsNotNone(StrUtils.legal_name_matcher(legal).fullmatch(original))
        self.assertIsNone(StrUtils.legal_name_matcher("my_ui").fullmatch("myxui"))
        self.assertIsNone(StrUtils.legal_name_matcher("my_ui").fullmatch("my ui2"))

    def test_the_shot_store_enforces_this_rule(self):
        """``ShotStore.NAME_PATTERN`` is this rule, not a second copy of it."""
        from pythontk import ShotStore

        self.assertEqual(ShotStore.NAME_PATTERN, StrUtils.LEGAL_NAME_PATTERN)
        self.assertEqual(ShotStore.NAME_RULE, StrUtils.LEGAL_NAME_RULE)
        store = ShotStore()
        self.assertIn("has a space", store.name_error("Step 4"))
        self.assertIsNone(store.name_error("Step_4"))

    def test_export_profile_reads_the_rule_from_here(self):
        """`ExportProfile.legal_name` is a pass-through, not a second copy.

        uitk's `Switchboard.convert_to_legal_name` calls this too, so
        the widget the switchboard builds and the key the reader derives agree
        by construction rather than by two implementations staying in step.
        """
        from pythontk import ExportProfile

        for name in ("Convert Textures (2K)", "a  b", "MiXeD", "", "x-y.z"):
            self.assertEqual(
                ExportProfile.legal_name(name), StrUtils.to_legal_name(name)
            )


class CommonNameTest(unittest.TestCase):
    """``StrUtils.common_name`` -- a default name for what a set of items is."""

    STRIP = ["_GRP", "_LOC", "_GEO", "_MAT"]

    def _name(self, paths, **kw):
        return StrUtils.common_name(paths, strip=self.STRIP, **kw)

    def test_one_item_is_its_own_name(self):
        self.assertEqual(self._name(["|grp|chair_GEO"]), "chair")
        self.assertEqual(self._name(["ns:chair"]), "chair")

    def test_several_share_their_leading_tokens(self):
        self.assertEqual(self._name(["|a|chair_leg_GEO", "|b|chair_seat_GEO"]), "chair")

    def test_otherwise_the_group_that_holds_them(self):
        """The production shape: TABLE + MAT under SOLDERING_TABLE_LOC."""
        paths = [
            "|TEMP|SOLDERING_TABLE_ORIG|SOLDERING_TABLE_LOC|TABLE",
            "|TEMP|SOLDERING_TABLE_ORIG|SOLDERING_TABLE_LOC|MAT",
        ]
        self.assertEqual(self._name(paths), "SOLDERING_TABLE")

    def test_otherwise_the_first_item(self):
        self.assertEqual(self._name(["|a|TABLE", "|b|MAT"]), "TABLE")

    def test_an_affix_alone_is_kept(self):
        self.assertEqual(self._name(["|MAT"]), "MAT")

    def test_capped_on_a_token_boundary_and_legal(self):
        name = self._name(["|a_very_long_asset_name_for_the_hero_prop"], max_length=16)
        self.assertEqual(name, "a_very_long")
        self.assertEqual(self._name(["|odd name-1"]), "odd_name_1")
        self.assertEqual(StrUtils.common_name([]), "")

    def test_a_candidate_with_no_legal_character_falls_back(self):
        """Bug: a candidate written wholly outside the legal set (a group
        named in another script, or in emoji) legalised to "" and the call
        answered "" though its items had legal names.
        Fixed: 2026-10-04
        """
        chair = "\U0001fa91"  # a group named with the chair emoji: nothing legal
        self.assertEqual(
            self._name([f"|{chair}|seat_GEO", f"|{chair}|leg_GEO"]), "seat"
        )
        self.assertEqual(self._name([chair, "chair_GEO"]), "chair")
        self.assertEqual(self._name([chair]), "", "nothing legal to say")

    def test_numbered_duplicates_share_their_stem(self):
        """Blender numbers a duplicate ``Cube.001``: the tokens a legal name
        keeps are what the items share, not ``_``-runs alone."""
        self.assertEqual(self._name(["Cube.001", "Cube.002"]), "Cube")
        self.assertEqual(self._name(["|a|door-left", "|b|door-right"]), "door")


class StrUtilsLayoutTest(unittest.TestCase):
    """The facade split by job keeps every public method on StrUtils itself."""

    def test_public_methods_stay_on_the_facade(self):
        # The resolver registers flat names (ptk.<method>) from the class's own
        # body, so a public method living only on an internal base drops out.
        bases = [b for b in StrUtils.__mro__[1:] if b.__name__.startswith("_Str")]
        self.assertTrue(bases)
        for base in bases:
            on_base = {n for n in vars(base) if not n.startswith("_")}
            self.assertEqual(on_base - set(vars(StrUtils)), set(), base.__name__)


if __name__ == "__main__":
    unittest.main(exit=False)

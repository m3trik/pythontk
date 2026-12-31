#!/usr/bin/python
# coding=utf-8
"""
Unit tests for pythontk LoggingMixin and LoggerExt.

Run with:
    python -m pytest test_logging_mixin.py -v
    python test_logging_mixin.py
"""

import io
import logging
import tempfile
import os
import unittest

from pythontk.core_utils.logging_mixin import (
    LoggingMixin,
    LoggerExt,
    LevelAwareFormatter,
    DefaultTextLogHandler,
    TableMixin,
)

from conftest import BaseTestCase


class LoggerExtTest(BaseTestCase):
    """Tests for LoggerExt class."""

    def setUp(self):
        """Create a fresh logger for each test."""
        super().setUp()
        self.logger = logging.Logger("test_logger", logging.DEBUG)
        self.logger.handlers = []  # Clear any handlers

    def tearDown(self):
        """Clean up handlers."""
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
        super().tearDown()

    def test_patch_adds_custom_methods(self):
        """Test that patch adds custom methods to logger."""
        LoggerExt.patch(self.logger)

        self.assertTrue(hasattr(self.logger, "success"))
        self.assertTrue(hasattr(self.logger, "result"))
        self.assertTrue(hasattr(self.logger, "notice"))
        self.assertTrue(hasattr(self.logger, "log_box"))
        self.assertTrue(hasattr(self.logger, "log_divider"))

    def test_patch_idempotent(self):
        """Test that patching twice doesn't cause issues."""
        LoggerExt.patch(self.logger)
        LoggerExt.patch(self.logger)

        self.assertTrue(self.logger._logger_ext_patched)

    def test_custom_log_levels_registered(self):
        """Test that custom log levels are registered."""
        LoggerExt.patch(self.logger)

        self.assertEqual(logging.getLevelName(LoggerExt.SUCCESS), "SUCCESS")
        self.assertEqual(logging.getLevelName(LoggerExt.RESULT), "RESULT")
        self.assertEqual(logging.getLevelName(LoggerExt.NOTICE), "NOTICE")

    def test_setlevel_clears_custom_level_cache(self):
        """Lowering the level re-enables custom levels (SUCCESS/RESULT/NOTICE).

        Regression: these loggers are built via Logger() (not getLogger), so
        they are absent from manager.loggerDict and the stdlib setLevel's
        manager._clear_cache() never clears their per-logger isEnabledFor
        cache. Once isEnabledFor(SUCCESS) was cached False (while the level
        was above SUCCESS), success() stayed silently disabled even after the
        level was lowered. _set_level now clears the logger's own cache.
        Fixed: 2026-06-27
        """
        LoggerExt.patch(self.logger)
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setLevel(logging.DEBUG)
        self.logger.addHandler(handler)

        # Raise above SUCCESS and poison the isEnabledFor cache for level 25.
        self.logger.setLevel(logging.ERROR)  # 40 > SUCCESS (25)
        self.assertFalse(self.logger.isEnabledFor(LoggerExt.SUCCESS))
        self.logger.success("suppressed at ERROR")
        self.assertEqual(stream.getvalue(), "")

        # Lower below SUCCESS — the custom level must re-enable, not stay stuck.
        self.logger.setLevel(logging.INFO)  # 20 < SUCCESS (25)
        self.assertTrue(self.logger.isEnabledFor(LoggerExt.SUCCESS))
        self.logger.success("now visible")
        self.assertIn("now visible", stream.getvalue())

    def test_percent_format_args_always_substituted(self):
        """Positional args are %-format args — never styling.

        Regression: a heuristic treated args matching a preset/color name
        ("default", "bold", "error", …) as styling and silently skipped the
        ``%s`` substitution."""
        LoggerExt.patch(self.logger)
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        self.logger.addHandler(handler)
        self.logger.setLevel("INFO")

        self.logger.info("mode was %s", "default")
        self.logger.info("level was %s", "error")
        handler.flush()
        output = stream.getvalue()

        self.assertIn("mode was default", output)
        self.assertIn("level was error", output)
        self.assertNotIn("%s", output)

    def test_set_level_with_string(self):
        """Test setting log level with string."""
        LoggerExt.patch(self.logger)
        self.logger.setLevel("DEBUG")
        self.assertEqual(self.logger.level, logging.DEBUG)

    def test_set_level_with_int(self):
        """Test setting log level with integer."""
        LoggerExt.patch(self.logger)
        self.logger.setLevel(logging.WARNING)
        self.assertEqual(self.logger.level, logging.WARNING)

    def test_success_log(self):
        """Test success log method."""
        LoggerExt.patch(self.logger)
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setLevel(LoggerExt.SUCCESS)
        self.logger.addHandler(handler)
        self.logger.setLevel(LoggerExt.SUCCESS)

        self.logger.success("Test message")

        output = stream.getvalue()
        self.assertIn("Test message", output)

    def test_log_prefix_suffix(self):
        """Test log prefix and suffix."""
        LoggerExt.patch(self.logger)
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setLevel(logging.INFO)
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

        self.logger.set_log_prefix("[PREFIX] ")
        self.logger.set_log_suffix(" [SUFFIX]")
        self.logger.info("Test message")

        output = stream.getvalue()
        self.assertIn("[PREFIX]", output)
        self.assertIn("[SUFFIX]", output)

    def test_add_stream_handler(self):
        """Test adding a stream handler for a new target stream.

        (patch() already attached the default stderr handler; a repeat
        add_stream_handler() for the SAME stream is deduplicated — see
        test_add_stream_handler_deduplicates_same_stream.)
        """
        LoggerExt.patch(self.logger)
        initial_count = len(self.logger.handlers)
        self.logger.add_stream_handler(stream=io.StringIO())

        self.assertGreater(len(self.logger.handlers), initial_count)

    def test_a_file_handler_with_no_name_never_writes_into_the_cwd(self):
        """The default ``logfile.log`` landed in whatever folder the process
        was in -- a DCC's install dir, a user's project."""
        import logging as _logging

        from pythontk.core_utils.user_config import UserConfig

        logger = _logging.getLogger("ptk_test_default_log_file")
        LoggerExt.patch(logger)
        self.addCleanup(lambda: [h.close() for h in logger.handlers])
        self.addCleanup(logger.handlers.clear)
        logger.add_file_handler()
        (handler,) = [h for h in logger.handlers if isinstance(h, _logging.FileHandler)]
        target = os.path.normcase(handler.baseFilename)
        logs = os.path.normcase(str(UserConfig.cache_dir("logs")))
        self.assertEqual(
            target, os.path.join(logs, "ptk_test_default_log_file.log"), target
        )
        self.assertNotEqual(
            os.path.dirname(target), os.path.normcase(os.getcwd()), target
        )

    def test_add_file_handler(self):
        """Test adding file handler."""
        LoggerExt.patch(self.logger)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            filepath = f.name

        try:
            initial_count = len(self.logger.handlers)
            self.logger.add_file_handler(filename=filepath)

            self.assertGreater(len(self.logger.handlers), initial_count)
        finally:
            # Close handlers before deleting file
            for handler in self.logger.handlers[:]:
                handler.close()
                self.logger.removeHandler(handler)
            os.unlink(filepath)

    def test_hide_logger_name(self):
        """Test hiding logger name in output."""
        LoggerExt.patch(self.logger)
        self.logger.hide_logger_name(True)
        self.assertTrue(self.logger._hide_logger_name)

    def test_log_link_params_accept_text_and_action_keys(self):
        """Query params must accept any key — including ``text`` and
        ``action``. Regression: a copy-action link
        (``log_link("copy", "copy", text=payload)``) raised
        ``TypeError: got multiple values for argument 'text'`` because the
        label/verb parameters were not positional-only.
        """
        LoggerExt.patch(self.logger)
        link = self.logger.log_link("copy", "copy", text="a b", action="x")
        self.assertIn('href="action://copy?', link)
        self.assertIn("text=a+b", link)
        self.assertIn("action=x", link)
        self.assertIn(">copy</a>", link)
        # Between parameters the "&" is escaped inside the attribute, so a
        # rich-text viewer hands the handler every parameter, not the first.
        self.assertIn('?a=1&amp;b=2"', self.logger.log_link("x", "act", a=1, b=2))

    def test_a_linked_message_reads_as_markup_or_as_plain_text(self):
        """A check's message is plain text whose only markup is log links: its
        paths carry ``<UDIM>`` and its labels ``&``. Read as markup, the text is
        escaped and each link kept (or, for a sink that cannot follow one, shown
        as its label); read as plain text, each link is its label.
        REGRESSION (2026-11-27): the check-failure dialog escaped the whole
        message and printed the links' tags; the log pane dropped ``<UDIM>``."""
        LoggerExt.patch(self.logger)
        link = self.logger.log_link("R&D_Shape", "reveal", node="|grp|R&D_Shape")
        message = f"Object: {link} -> C:/tex/wood_<UDIM>.png"
        self.assertEqual(
            LoggerExt.linked_html(message),
            f"Object: {link} -&gt; C:/tex/wood_&lt;UDIM&gt;.png",
        )
        self.assertEqual(
            LoggerExt.linked_html(message, follow=False),
            "Object: R&amp;D_Shape -&gt; C:/tex/wood_&lt;UDIM&gt;.png",
        )
        self.assertEqual(
            LoggerExt.linked_text(message),
            "Object: R&D_Shape -> C:/tex/wood_<UDIM>.png",
        )
        self.assertEqual(LoggerExt.linked_text("a <b> & c"), "a <b> & c")

    def test_a_plain_sink_shows_the_visible_text_of_escaped_markup(self):
        """A stream handler strips the tags AND decodes the entity references:
        an escaped ``&lt;UDIM&gt;`` is the text ``<UDIM>``, never its entities.
        A bare ``&`` that is no reference stays as written."""
        self.logger.handlers = []
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(LevelAwareFormatter(logger=self.logger, strip_html=True))
        self.logger.addHandler(handler)
        self.logger.error("wood_&lt;UDIM&gt;.png &amp; R&D &notes")
        self.assertIn("wood_<UDIM>.png & R&D &notes", stream.getvalue())

    def test_spam_prevention_enabled(self):
        """Test spam prevention is enabled by default."""
        LoggerExt.patch(self.logger)
        self.assertTrue(self.logger._spam_prevention_enabled)

    def test_clear_error_cache(self):
        """Test clearing error cache."""
        LoggerExt.patch(self.logger)
        self.logger._error_cache = {"key": (0, 1)}
        self.logger.clear_error_cache()
        self.assertEqual(self.logger._error_cache, {})

    def test_set_spam_prevention(self):
        """Test setting spam prevention."""
        LoggerExt.patch(self.logger)
        self.logger.set_spam_prevention(enabled=False, cache_duration=60)

        self.assertFalse(self.logger._spam_prevention_enabled)
        self.assertEqual(self.logger._cache_duration, 60)


class LoggingMixinTest(BaseTestCase):
    """Tests for LoggingMixin class."""

    def test_logger_property(self):
        """Test that logger property returns a Logger."""

        class TestClass(LoggingMixin):
            pass

        self.assertIsInstance(TestClass.logger, logging.Logger)

    def test_logger_has_correct_name(self):
        """Test that logger has correct name."""

        class TestClass(LoggingMixin):
            pass

        logger = TestClass.logger
        self.assertIn("TestClass", logger.name)

    def test_class_logger_property(self):
        """Test that class_logger property returns a Logger."""

        class TestClass(LoggingMixin):
            pass

        self.assertIsInstance(TestClass.class_logger, logging.Logger)

    def test_logging_property_returns_module(self):
        """Test that logging property returns the logging module."""

        class TestClass(LoggingMixin):
            pass

        self.assertEqual(TestClass.logging, logging)

    def test_set_log_level(self):
        """Test setting log level on class."""

        class TestClass(LoggingMixin):
            pass

        TestClass.set_log_level("DEBUG")
        self.assertEqual(TestClass.logger.level, logging.DEBUG)

    def test_set_log_level_with_string(self):
        """Test setting log level with string."""

        class TestClass(LoggingMixin):
            pass

        TestClass.set_log_level("WARNING")
        self.assertEqual(TestClass.logger.level, logging.WARNING)

    def test_logger_is_patched(self):
        """Test that logger is patched with custom methods."""

        class TestClass(LoggingMixin):
            pass

        logger = TestClass.logger
        self.assertTrue(hasattr(logger, "success"))
        self.assertTrue(hasattr(logger, "result"))
        self.assertTrue(hasattr(logger, "notice"))

    def test_logger_propagate_is_false(self):
        """Test that logger propagate is False."""

        class TestClass(LoggingMixin):
            pass

        self.assertFalse(TestClass.logger.propagate)

    def test_separate_loggers_per_class(self):
        """Test that different classes get different loggers."""

        class TestClassA(LoggingMixin):
            pass

        class TestClassB(LoggingMixin):
            pass

        self.assertIsNot(TestClassA.logger, TestClassB.logger)
        self.assertIn("TestClassA", TestClassA.logger.name)
        self.assertIn("TestClassB", TestClassB.logger.name)

    def test_use_logger_routes_instance_records_to_the_adopted_logger(self):
        """use_logger overrides ONE instance's logger; None reverts it.

        A reusable component embedded in a host tool (e.g. a PresetManager
        inside a panel) logs to its class-shared logger, invisible to the
        host's sinks. Adoption must be instance-scoped: the sibling instance
        and the class logger stay untouched.
        """

        class Component(LoggingMixin):
            pass

        host = logging.Logger("host_logger", logging.DEBUG)
        stream = io.StringIO()
        host.addHandler(logging.StreamHandler(stream))

        adopted = Component()
        sibling = Component()
        adopted.use_logger(host)

        self.assertIs(adopted.logger, host)
        self.assertIs(sibling.logger, Component.logger)

        adopted.logger.warning("panel-bound line")
        self.assertIn("panel-bound line", stream.getvalue())

        adopted.use_logger(None)
        self.assertIs(adopted.logger, Component.logger)


class DefaultTextLogHandlerTest(BaseTestCase):
    """Tests for DefaultTextLogHandler."""

    def test_init(self):
        """Test handler initialization."""
        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget)

        self.assertEqual(handler.widget, widget)
        self.assertTrue(handler.use_html)
        self.assertFalse(handler.monospace)

    def test_get_color(self):
        """Test color mapping for log levels."""
        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget)

        self.assertEqual(handler.get_color("DEBUG"), "#888888")
        self.assertEqual(handler.get_color("ERROR"), "#D4908F")
        self.assertEqual(handler.get_color("SUCCESS"), "#9CC69B")

    def test_get_color_unknown_level(self):
        """Test color for unknown level."""
        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget)

        self.assertEqual(handler.get_color("UNKNOWN"), "#FFFFFF")


class LogBoxTest(BaseTestCase):
    """Tests for _log_box and TextLayout.truncate."""

    def setUp(self):
        super().setUp()
        self.logger = logging.Logger("test_box", logging.DEBUG)
        self.logger.handlers = []
        LoggerExt.patch(self.logger)
        # Capture raw output via a stream handler
        self.stream = io.StringIO()
        handler = logging.StreamHandler(self.stream)
        handler.setLevel(logging.DEBUG)
        self.logger.addHandler(handler)

    def tearDown(self):
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
        super().tearDown()

    def test_truncate_short_text_unchanged(self):
        """Text shorter than limit is returned unchanged."""
        self.assertEqual(LoggerExt._layout.truncate("hello", 10), "hello")

    def test_truncate_long_text(self):
        """Text exceeding limit is truncated with ellipsis."""
        result = LoggerExt._layout.truncate("abcdefghij", 6)
        self.assertTrue(result.endswith("…"))
        self.assertLessEqual(LoggerExt._layout.display_width(result), 6)

    def test_truncate_exact_fit(self):
        """Text exactly at the limit is returned unchanged."""
        self.assertEqual(LoggerExt._layout.truncate("abcde", 5), "abcde")

    def test_log_box_single_emit(self):
        """log_box emits exactly one write to the stream (single string).

        Bug: Previously each box line was a separate _log_raw call, causing
        paragraph-level spacing in QTextEdit widgets.
        Fixed: 2026-03-08
        """
        self.logger.log_box("TITLE", ["item1", "item2"])
        output = self.stream.getvalue()
        # Should contain box-drawing chars with newlines between them
        # but only ONE trailing newline from _log_raw (not N separate writes)
        lines = output.strip().split("\n")
        self.assertEqual(lines[0][0], "╔")
        self.assertEqual(lines[-1][0], "╚")
        # 5 lines: top, title, separator, item1, item2... wait, that's 6:
        # top, title, sep, item1, item2, bottom
        self.assertEqual(len(lines), 6)

    def test_raw_lines_stop_where_logging_is_switched_off(self):
        """``logging.disable`` silences the process; a box or a group used to be written all the same."""
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.logger.log_box("TITLE", ["item"])
        self.logger.log_raw("line")
        self.assertEqual(self.stream.getvalue(), "")

    def test_log_box_takes_a_bare_string_as_one_item(self):
        """``items`` is iterated, so a bare string used to render one box row
        per CHARACTER.

        It raised ``TypeError`` before the split-lines rewrite, which at least
        told the caller. A string is unambiguous here, and the package's own
        ``CoreUtils.listify`` idiom is to accept scalar-or-list, so take it as
        one row.
        """
        self.logger.log_box("TITLE", "one message")
        lines = self.stream.getvalue().strip().split("\n")
        # top, title, separator, the single item, bottom
        self.assertEqual(len(lines), 5, "\n".join(lines))
        self.assertIn("one message", lines[3])

    def test_log_box_no_items(self):
        """Box with title only has 3 lines: top, title, bottom."""
        self.logger.log_box("TITLE")
        output = self.stream.getvalue().strip()
        lines = output.split("\n")
        self.assertEqual(len(lines), 3)

    def test_log_box_max_width_truncates(self):
        """Items wider than max_width are truncated with ellipsis."""
        long_item = "a" * 80
        self.logger.log_box("T", [long_item], max_width=30)
        output = self.stream.getvalue().strip()
        for line in output.split("\n"):
            self.assertLessEqual(
                LoggerExt._layout.display_width(line),
                30,
                f"Line exceeds max_width: {line!r}",
            )

    def test_log_box_max_width_from_attribute(self):
        """log_box reads self.box_width when max_width is not passed."""
        self.logger.box_width = 30
        long_item = "a" * 80
        self.logger.log_box("T", [long_item])
        output = self.stream.getvalue().strip()
        for line in output.split("\n"):
            self.assertLessEqual(LoggerExt._layout.display_width(line), 30)

    def test_log_box_returns_width(self):
        """log_box returns the computed box width."""
        width = self.logger.log_box("HELLO")
        # "HELLO" = 5 chars + 2 padding + 2 borders = 9
        self.assertEqual(width, 9)

    def test_log_box_shrinks_after_wrap(self):
        """Box shrinks to the longest wrapped line, not max_width.

        Bug: A single long line forced the box to max_width even though
        wrapped fragments were much shorter.
        Fixed: 2026-04-10
        """
        # Three 15-char words (total 47). max_content at max_width=50 is 46.
        # Wrapping produces: "aaa..a bbb..b" (31) and "ccc..c" (15).
        # Longest = 31, so box = 31 + 4 = 35, well under 50.
        long_item = "a" * 15 + " " + "b" * 15 + " " + "c" * 15
        width = self.logger.log_box("OK", [long_item], max_width=50)
        self.assertLess(width, 50)

    def test_log_box_solid_background(self):
        """bg= wraps each line in a span carrying background-color so HTML
        handlers render a contiguous solid block. Accepts both level names
        and raw CSS colors."""
        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget, use_html=True, monospace=True)
        handler.setLevel(logging.DEBUG)
        self.logger.handlers = [handler]

        # Level-name form
        self.logger.log_box("TITLE", ["item"], bg="ERROR")
        # Raw CSS color form
        self.logger.log_box("TITLE2", ["item"], bg="#222", level="SUCCESS")

        self.assertEqual(len(widget.messages), 2)

        first = widget.messages[0]
        # Level "ERROR" resolved to its hex
        self.assertIn("background-color:#D4908F", first)
        # Per-line wrapping: one span per box row.
        # With items, rows are: top, title, sep, item, bottom = 5
        self.assertEqual(first.count("<span style="), 5 + 1)  # +1 monospace wrapper

        second = widget.messages[1]
        # Raw color passed through unchanged
        self.assertIn("background-color:#222", second)
        # Combined with text color from level
        self.assertIn("color:#9CC69B", second)

    def test_log_box_clamps_to_terminal_width(self):
        """When a stream handler is attached to a TTY, log_box clamps to the
        live terminal width so the box is not broken by autowrap.

        This was previously broken: a 60-col terminal would still get a
        100-col box and every line would visually wrap."""
        from unittest.mock import MagicMock, patch
        import os as _os

        # Replace stream with a TTY-pretending mock
        self.logger.handlers = []
        fake_stream = MagicMock()
        fake_stream.isatty.return_value = True
        fake_stream.fileno.return_value = 1
        handler = logging.StreamHandler(fake_stream)
        handler.setLevel(logging.DEBUG)
        self.logger.addHandler(handler)

        fake_size = _os.terminal_size((40, 24))
        with patch("os.get_terminal_size", return_value=fake_size):
            long_item = "a" * 80
            width = self.logger.log_box("T", [long_item])

        # Box must fit the (narrower) reported terminal width
        self.assertLessEqual(width, 40)

    def test_log_box_ignores_non_tty_stream(self):
        """File/StringIO streams are not TTYs, so terminal-size probing is
        skipped and the existing fallback chain (max_width / box_width /
        DEFAULT_BOX_WIDTH) still applies."""
        # The test's setUp already uses StringIO, which reports isatty()=False.
        # Without max_width or box_width, this should fall back to
        # DEFAULT_BOX_WIDTH (100). A long item must therefore wrap to <=100.
        self.logger.log_box("T", ["x" * 200])
        output = self.stream.getvalue().strip()
        for line in output.split("\n"):
            self.assertLessEqual(LoggerExt._layout.display_width(line), 100)

    def test_log_box_strips_html_for_levelaware_stream(self):
        """Default stream/file handlers attach ``LevelAwareFormatter(strip_html=True)``.
        Raw output (log_box, log_divider) must respect that and not leak
        ``<span>`` / ``<a>`` markup into the terminal or log file.

        Regression: previously ``_log_raw`` only honored ``StripHtmlFormatter``,
        so level-colored or bg= boxes printed visible HTML to consoles."""
        self.logger.handlers = []
        handler = logging.StreamHandler(self.stream)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(LevelAwareFormatter(logger=self.logger, strip_html=True))
        self.logger.addHandler(handler)

        self.logger.log_box("TITLE", ["item"], bg="ERROR", level="ERROR")
        output = self.stream.getvalue()
        self.assertNotIn("<span", output)
        self.assertNotIn("background-color", output)
        self.assertIn("TITLE", output)
        self.assertIn("item", output)

    def test_log_box_widget_handler_single_append(self):
        """Widget handler receives exactly one append call for the whole box.

        Bug: Multiple append() calls caused paragraph spacing in QTextEdit.
        Fixed: 2026-03-08
        """
        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget, use_html=False)
        handler.setLevel(logging.DEBUG)
        # Replace stream handler with widget handler
        self.logger.handlers = [handler]

        self.logger.log_box("TITLE", ["item1"])

        self.assertEqual(
            len(widget.messages),
            1,
            f"Expected 1 append call, got {len(widget.messages)}",
        )


class MockTextWidget:
    """Mock text widget for testing."""

    def __init__(self):
        self.messages = []

    def append(self, text):
        self.messages.append(text)


class LogGroupTest(BaseTestCase):
    """Tests for _log_group: bold title + bar-prefixed indented items.

    Routes through a stream handler so we can assert on the stripped
    plain-text output that downstream consoles/files see, plus a mock
    text widget to confirm the HTML emitted to Qt widgets keeps the
    structure (single QTextBlock per group → continuous left rule).
    """

    BAR = "▎"  # U+258E LEFT ONE QUARTER BLOCK

    def setUp(self):
        super().setUp()
        self.logger = logging.Logger("test_group", logging.DEBUG)
        self.logger.handlers = []
        LoggerExt.patch(self.logger)
        self.stream = io.StringIO()
        handler = logging.StreamHandler(self.stream)
        handler.setLevel(logging.DEBUG)
        # log_group always wraps items in <span> for color; only handlers
        # configured to strip HTML produce the plain-text form that
        # console/file consumers see. Match that here so the assertions
        # check real-world output rather than raw HTML.
        handler.setFormatter(LevelAwareFormatter(logger=self.logger, strip_html=True))
        self.logger.addHandler(handler)

    def tearDown(self):
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
        super().tearDown()

    def test_log_group_prefixes_items_with_bar(self):
        """Each item line is prefixed with the U+258E bar character."""
        self.logger.log_group("Header:", ["a.png", "b.png", "c.png"])
        lines = self.stream.getvalue().split("\n")
        item_lines = [ln for ln in lines if "png" in ln]
        self.assertEqual(len(item_lines), 3)
        for ln in item_lines:
            self.assertTrue(
                ln.lstrip().startswith(self.BAR),
                f"Expected line to start with bar after strip: {ln!r}",
            )

    def test_log_group_indent_positions_item(self):
        """Default indent=2 → bar at col 0, item text at col 2."""
        self.logger.log_group("Header:", ["item"])
        lines = self.stream.getvalue().split("\n")
        item_line = next(ln for ln in lines if "item" in ln)
        # Format: "<bar><space>item" → 3 chars before "item"
        self.assertEqual(item_line[0], self.BAR)
        self.assertEqual(item_line[1], " ")
        self.assertTrue(item_line[2:].startswith("item"))

    def test_log_group_emits_one_log_raw_call(self):
        """All items + title go through a single _log_raw — critical for
        the bar to render as a continuous rule in Qt (one QTextBlock).
        """
        widget = MockTextWidget()
        # Swap stream handler for a text-widget handler.
        for h in self.logger.handlers[:]:
            self.logger.removeHandler(h)
        self.logger.addHandler(DefaultTextLogHandler(widget))

        self.logger.log_group("Header:", ["a", "b", "c"])
        # Exactly one append() call — the whole group is one message.
        self.assertEqual(
            len(widget.messages),
            1,
            f"Expected 1 append (single QTextBlock), got {len(widget.messages)}: "
            f"{widget.messages!r}",
        )
        msg = widget.messages[0]
        # All three items must be in that single message.
        for token in ("a", "b", "c", "Header:"):
            self.assertIn(token, msg)

    def test_log_group_empty_items_falls_back_to_title(self):
        """An empty items list emits the title alone (no bar, no formatting)."""
        self.logger.log_group("Just a header", [])
        output = self.stream.getvalue().strip()
        self.assertEqual(output, "Just a header")
        self.assertNotIn(self.BAR, output)

    def test_log_group_leading_blank_line(self):
        """A blank line precedes each group so consecutive groups separate
        visually rather than butting together.
        """
        self.logger.log_group("First:", ["x"])
        # Output starts with "\n" before the title (the leading "\n" in html).
        out = self.stream.getvalue()
        self.assertTrue(out.startswith("\n"), f"Expected leading newline, got {out!r}")


class FileTeeAndBufferTest(BaseTestCase):
    """Tests for the optional file tee + in-memory ring buffer dump."""

    def _tmp(self):
        fd, path = tempfile.mkstemp(suffix=".log")
        os.close(fd)
        return path

    def test_set_log_file_tees_records(self):
        """set_log_file attaches a continuous file handler; records land in it."""

        class Foo(LoggingMixin):
            pass

        path = self._tmp()
        try:
            Foo.set_log_file(path, level="DEBUG")
            Foo.logger.info("hello-tee")
            Foo.set_log_file(None)  # closes/detaches → safe to read
            with open(path, encoding="utf-8") as f:
                content = f.read()
            self.assertIn("hello-tee", content)
        finally:
            Foo.set_log_file(None)
            os.unlink(path)

    def test_a_log_file_takes_any_character_a_record_carries(self):
        """Both file sinks opened in the locale's code page -- cp1252 on
        Windows -- so a record or box carrying a glyph it lacks (a box's
        ``╔═║``, a ``✓``, an arrow) raised on write and never reached the file.
        Measured 2026-10-10: a Scene Exporter run's ``.log`` lost its
        EXPORT SUCCESSFUL box, the one line every run writes.
        Added: 2026-10-10"""
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        class Foo(LoggingMixin):
            pass

        with TempArtifacts("test_logging_mixin_utf8", policy="scoped") as temp:
            tee = os.path.join(temp.dir_path(), "tee.log")
            added = os.path.join(temp.dir_path(), "added.log")
            Foo.set_log_level("INFO")
            Foo.set_log_file(tee)
            Foo.logger.add_file_handler(filename=added, level=logging.INFO)
            try:
                Foo.logger.info("✓ café → done")
                Foo.logger.log_box("EXPORT SUCCESSFUL", ["✓ written"])
            finally:
                Foo.set_log_file(None)
                for handler in Foo.logger.handlers[:]:
                    if isinstance(handler, logging.FileHandler):
                        Foo.logger.removeHandler(handler)
                        handler.close()
            for path in (tee, added):
                with open(path, encoding="utf-8") as f:
                    content = f.read()
                self.assertIn("✓ café → done", content, path)
                self.assertIn("EXPORT SUCCESSFUL", content, path)
                self.assertIn("╔", content, path)

    def test_set_log_file_toggle_replaces_and_detaches(self):
        """Re-calling replaces the managed handler; None detaches it."""

        class Foo(LoggingMixin):
            pass

        self.assertIsNone(getattr(Foo.logger, "_managed_file_handler", None))
        p1, p2 = self._tmp(), self._tmp()
        try:
            Foo.set_log_file(p1)
            h1 = Foo.logger._managed_file_handler
            Foo.set_log_file(p2)
            h2 = Foo.logger._managed_file_handler
            self.assertIsNot(h1, h2)
            self.assertNotIn(h1, Foo.logger.handlers)
            Foo.set_log_file(None)
            self.assertIsNone(Foo.logger._managed_file_handler)
        finally:
            Foo.set_log_file(None)
            os.unlink(p1)
            os.unlink(p2)

    def test_buffer_dump_returns_text_and_writes_file(self):
        """enable_log_buffer captures records; dump_log returns + writes them."""

        class Foo(LoggingMixin):
            pass

        Foo.enable_log_buffer(capacity=10)
        Foo.logger.info("alpha")
        Foo.logger.warning("beta")

        text = Foo.dump_log()
        self.assertIn("alpha", text)
        self.assertIn("beta", text)

        path = self._tmp()
        try:
            returned = Foo.dump_log(path)
            self.assertEqual(returned, text)
            with open(path, encoding="utf-8") as f:
                self.assertIn("alpha", f.read())
        finally:
            os.unlink(path)

    def test_buffer_capacity_drops_oldest(self):
        """The ring buffer is capped: oldest records are evicted."""

        class Foo(LoggingMixin):
            pass

        Foo.enable_log_buffer(capacity=3)
        for i in range(5):
            Foo.logger.info("msg%d", i)

        text = Foo.dump_log()
        self.assertNotIn("msg0", text)
        self.assertNotIn("msg1", text)
        self.assertIn("msg4", text)

    def test_dump_log_to_stream(self):
        """dump_log writes to any object with .write()."""

        class Foo(LoggingMixin):
            pass

        Foo.enable_log_buffer()
        Foo.logger.info("streamed")
        sink = io.StringIO()
        Foo.dump_log(sink)
        self.assertIn("streamed", sink.getvalue())

    def test_dump_log_without_buffer_returns_empty(self):
        """dump_log is a safe no-op (returns '') when no buffer is enabled."""

        class Foo(LoggingMixin):
            pass

        self.assertEqual(Foo.dump_log(), "")

    def test_clear_and_disable_buffer(self):
        """clear empties but keeps capturing; disable removes the buffer."""

        class Foo(LoggingMixin):
            pass

        Foo.enable_log_buffer()
        Foo.logger.info("x")
        Foo.clear_log_buffer()
        self.assertEqual(Foo.dump_log(), "")
        Foo.disable_log_buffer()
        self.assertIsNone(getattr(Foo.logger, "_ring_buffer_handler", None))

    def test_constructor_log_file_and_buffer(self):
        """log_file= and log_buffer= constructor kwargs wire everything up."""

        class Foo(LoggingMixin):
            pass

        path = self._tmp()
        try:
            Foo(log_level="DEBUG", log_file=path, log_buffer=True)
            Foo.logger.info("ctor-msg")
            self.assertIn("ctor-msg", Foo.dump_log())
            Foo.set_log_file(None)
            with open(path, encoding="utf-8") as f:
                self.assertIn("ctor-msg", f.read())
        finally:
            Foo.set_log_file(None)
            os.unlink(path)

    def test_enable_log_buffer_resize_preserves_recent(self):
        """Re-enabling with a new capacity resizes, keeping recent records."""

        class Foo(LoggingMixin):
            pass

        Foo.enable_log_buffer(capacity=5)
        for i in range(5):
            Foo.logger.info("r%d", i)
        Foo.enable_log_buffer(capacity=2)  # shrink in place
        text = Foo.dump_log()
        self.assertIn("r4", text)
        self.assertIn("r3", text)
        self.assertNotIn("r0", text)


class LoggingMixinBugfixRegressionTest(BaseTestCase):
    """Regression tests for logging_mixin bug fixes (audit pass 2)."""

    def _fresh_logger(self):
        logger = logging.Logger("regr_logger", logging.DEBUG)
        logger.handlers = []
        LoggerExt.patch(logger)
        return logger

    def test_should_log_error_surfaces_suppressed_count_after_window(self):
        """Suppression count is emitted on the first genuine emission after the
        cache window expires — not silently discarded on the drop path.

        Bug: the ' (suppressed N similar errors)' suffix was returned only with
        should_log=False, which both callers ignore, so the count never
        reached any output.
        """
        logger = self._fresh_logger()

        # First occurrence is emitted with no suffix and seeds the cache.
        should_log, suffix = LoggerExt._should_log_error(logger, "boom")
        self.assertTrue(should_log)
        self.assertEqual(suffix, "")

        # Two more within the window are suppressed silently (empty suffix).
        for _ in range(2):
            should_log, suffix = LoggerExt._should_log_error(logger, "boom")
            self.assertFalse(should_log)
            self.assertEqual(suffix, "")

        # Cache now holds (t, 3): one emitted + two suppressed. Force the
        # window to expire by backdating the entry.
        (key,) = tuple(logger._error_cache)
        _t, count = logger._error_cache[key]
        self.assertEqual(count, 3)
        logger._error_cache[key] = (0.0, count)  # 0.0 == long-expired

        # Next genuine emission surfaces the two suppressed occurrences.
        should_log, suffix = LoggerExt._should_log_error(logger, "boom")
        self.assertTrue(should_log)
        self.assertEqual(suffix, " (suppressed 2 similar errors)")

    def test_should_log_error_singular_suppressed_count_grammar(self):
        """A single suppressed occurrence uses the singular 'error'."""
        logger = self._fresh_logger()
        LoggerExt._should_log_error(logger, "x")  # emit + seed
        LoggerExt._should_log_error(logger, "x")  # one suppressed -> count 2
        (key,) = tuple(logger._error_cache)
        _t, count = logger._error_cache[key]
        self.assertEqual(count, 2)
        logger._error_cache[key] = (0.0, count)  # expire window

        should_log, suffix = LoggerExt._should_log_error(logger, "x")
        self.assertTrue(should_log)
        self.assertEqual(suffix, " (suppressed 1 similar error)")

    def test_set_log_level_resolves_custom_level_names(self):
        """set_log_level('SUCCESS'/'PROGRESS'/...) resolves the custom level
        rather than falling back to WARNING.

        Bug: getattr(logging, 'SUCCESS', WARNING) returned WARNING (logging has
        no SUCCESS attribute; custom levels live in _nameToLevel), silently
        disabling PROGRESS/SUCCESS/RESULT/NOTICE the caller asked to enable.
        """
        for name, expected in (
            ("SUCCESS", LoggerExt.SUCCESS),
            ("PROGRESS", LoggerExt.PROGRESS),
            ("RESULT", LoggerExt.RESULT),
            ("NOTICE", LoggerExt.NOTICE),
        ):

            class TestClass(LoggingMixin):
                pass

            TestClass.set_log_level(name)
            self.assertEqual(
                TestClass.logger.level,
                expected,
                f"{name} should resolve to {expected}, got {TestClass.logger.level}",
            )
            # Handler levels must be synced too.
            for handler in TestClass.logger.handlers:
                self.assertEqual(handler.level, expected)

    def test_set_log_level_standard_names_still_work(self):
        """Standard level names are unaffected by the custom-level fix."""

        class TestClass(LoggingMixin):
            pass

        TestClass.set_log_level("DEBUG")
        self.assertEqual(TestClass.logger.level, logging.DEBUG)
        TestClass.set_log_level("ERROR")
        self.assertEqual(TestClass.logger.level, logging.ERROR)

    def test_format_table_narrow_column_truncation_no_overflow(self):
        """Row cells in proportionally-shrunk (w<=3) columns are hard-cut to
        fit, not overflowed by the `val[:w-3]+'...'` under-run.

        Bug: for w==2 the row path produced `val[:-1]+'...'` (longer than the
        original), and `{:<w}` never truncates, so the cell overflowed and the
        table misaligned. The header path already guarded with `if w > 3`.
        """
        from pythontk.core_utils.logging_mixin import TableMixin

        mixin = TableMixin()
        headers = ["h1", "h2", "h3", "h4"]
        data = [["x" * 10, "x" * 10, "x" * 10, "x" * 10]]
        out = mixin.format_table(data, headers, max_width=20)
        lines = out.split("\n")

        header_len = len(lines[0])
        for ln in lines:
            self.assertLessEqual(
                len(ln),
                header_len,
                f"row overflows narrow column: {ln!r} ({len(ln)} > {header_len})",
            )

    def test_format_table_wrap_continues_long_cells(self):
        """``wrap=True`` keeps a long prose cell whole across lines.

        Clipping the scene audit's Fix First column cut every instruction off
        at "...", i.e. exactly the part that said what to do.
        """
        from pythontk.core_utils.logging_mixin import TableMixin

        prose = "Relink the missing texture files before you export the scene"
        out = TableMixin().format_table(
            [["1", prose], ["2", "ok"]], ["#", "Issue"], col_max_width=20, wrap=True
        )
        header, rule, *rows = out.split("\n")
        # Every word survives, in order, and no line outgrows the header.
        issue = " ".join(r.split("|", 1)[1].strip() for r in rows[:-1])
        self.assertEqual(issue, prose)
        self.assertNotIn("...", out)
        self.assertTrue(all(len(r.rstrip()) <= len(header) for r in rows))
        # The continuation lines leave the other columns blank.
        self.assertEqual([r.split("|")[0].strip() for r in rows], ["1", "", "", "2"])

        clipped = TableMixin().format_table(
            [["1", prose]], ["#", "Issue"], col_max_width=20
        )
        self.assertIn("...", clipped)  # the default is unchanged

    def test_a_wrapped_path_breaks_at_its_separators(self):
        """A path wider than its column breaks after a folder separator, so a
        file name that fits the column stays whole. Cut at the column width, the
        scene audit's missing-file table printed ``.../gone_Rough`` over
        ``ness.png`` -- unreadable, uncopyable, and invisible to a search -- and
        where the cut landed moved with the length of the temp folder (red
        under the blendertk runner's sandbox, green without it)."""
        from pythontk.core_utils.logging_mixin import LoggerExt, TableMixin

        path = "C:/Users/artist/AppData/Local/Temp/sandbox_18d85e21eb6d97bc/gone_Roughness.png"
        lines = LoggerExt._layout.wrap_text(path, 40)
        self.assertEqual("".join(lines), path, "the path survives, in order")
        self.assertTrue(all(len(line) <= 40 for line in lines), lines)
        self.assertEqual(lines[-1], "gone_Roughness.png")
        self.assertTrue(all(line.endswith("/") for line in lines[:-1]), lines)
        # Backslashes too, and a word with no separator still hard-wraps.
        self.assertEqual(
            LoggerExt._layout.wrap_text("D:\\maps\\baked\\floor_Lightmap.exr", 20),
            ["D:\\maps\\baked\\", "floor_Lightmap.exr"],
        )
        self.assertEqual(
            LoggerExt._layout.wrap_text("x" * 25, 10), ["x" * 10] * 2 + ["x" * 5]
        )
        # A folder wider than the column never leaves a line holding only
        # the separator the next cut would have started at.
        wrapped = LoggerExt._layout.wrap_text("abcdefghij/klmnopqrstuvwxyz", 10)
        self.assertNotIn("/", wrapped)
        self.assertEqual("".join(wrapped), "abcdefghij/klmnopqrstuvwxyz")

        out = TableMixin().format_table(
            [[path, "CrateMat"]],
            ["Missing file", "Materials"],
            col_max_width=40,
            wrap=True,
        )
        self.assertIn("gone_Roughness.png", out)


class LoggingMixinQualityPassRegressionTest(BaseTestCase):
    """Regression tests for the logging_mixin quality pass (2026-07-18)."""

    def _fresh_logger(self, name="quality_logger"):
        logger = logging.Logger(name, logging.DEBUG)
        logger.handlers = []
        LoggerExt.patch(logger)
        return logger

    def test_default_text_handler_appends_synchronously_in_order(self):
        """Widget appends are synchronous and preserve record order.

        Bug: emit() deferred every append to a fresh threading.Timer thread —
        one OS thread per record, scheduler-ordered, so bursts could arrive
        out of order and nothing was delivered by the time emit() returned.
        GUI-thread marshaling is the registered custom handler's job (uitk's
        TextEditLogHandler); the default handler must be plain and ordered.
        """
        import threading

        emit_thread = threading.current_thread()
        append_threads = []

        class ThreadAwareWidget(MockTextWidget):
            def append(self, text):
                append_threads.append(threading.current_thread())
                super().append(text)

        logger = self._fresh_logger()
        widget = ThreadAwareWidget()
        handler = DefaultTextLogHandler(widget, use_html=False)
        handler.setLevel(logging.DEBUG)
        logger.handlers = [handler]

        for i in range(50):
            logger.info("msg%03d", i)

        # No sleep: all 50 must already be delivered, in emission order,
        # on the emitting thread (no per-record worker threads).
        self.assertEqual(widget.messages, [f"msg{i:03d}" for i in range(50)])
        self.assertTrue(all(t is emit_thread for t in append_threads))

    def test_patch_leaves_global_logger_class_untouched(self):
        """patch() must not install descriptors on logging.Logger itself.

        Bug: ``logger.__class__.log_timestamp = property(...)`` mutated the
        GLOBAL Logger class, so assigning ``.log_timestamp`` on any foreign,
        unpatched logger ran our setter and silently replaced that logger's
        handler formatters with LevelAwareFormatter.
        """
        logger = self._fresh_logger()
        self.assertNotIn("log_timestamp", vars(logging.Logger))
        # The property still works on the patched logger itself.
        self.assertIsNone(logger.log_timestamp)

        # A foreign, unpatched logger is unaffected by the attribute.
        foreign = logging.Logger("foreign_unpatched")
        stream = io.StringIO()
        fh = logging.StreamHandler(stream)
        marker = logging.Formatter("MARKER %(message)s")
        fh.setFormatter(marker)
        foreign.addHandler(fh)
        foreign.log_timestamp = "%H:%M:%S"  # plain attribute, no side effects
        self.assertIs(fh.formatter, marker)

    def test_log_timestamp_property_prepends_timestamp(self):
        """Behavior pin: the per-logger property keeps working after the
        global-class fix — assigning it re-renders with a timestamp prefix."""
        logger = self._fresh_logger()
        logger.handlers = []
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(LevelAwareFormatter(logger=logger, strip_html=True))
        logger.addHandler(handler)

        logger.log_timestamp = "%H:%M:%S"
        logger.info("stamped")
        out = stream.getvalue()
        self.assertRegex(out, r"^\[\d{2}:\d{2}:\d{2}\] ")
        self.assertIn("stamped", out)

    def test_add_stream_handler_deduplicates_same_stream(self):
        """Bug: file and text-widget handlers deduplicated, stream handlers
        didn't — repeated add_stream_handler() calls stacked duplicate
        console output."""
        logger = self._fresh_logger()
        # patch() already added the default stderr stream handler.
        count = len(logger.handlers)
        logger.add_stream_handler()
        logger.add_stream_handler()
        self.assertEqual(len(logger.handlers), count)

        # Distinct target stream → one (and only one) new handler.
        stream = io.StringIO()
        logger.add_stream_handler(stream=stream)
        logger.add_stream_handler(stream=stream)
        matching = [h for h in logger.handlers if getattr(h, "stream", None) is stream]
        self.assertEqual(len(matching), 1)

    def test_set_log_level_preserves_explicit_file_tee_level(self):
        """Bug: setLevel synced EVERY handler to the logger level, clobbering
        the explicitly-requested level of the managed file tee (an
        errors-only log file started receiving DEBUG floods)."""

        class Foo(LoggingMixin):
            pass

        fd, path = tempfile.mkstemp(suffix=".log")
        os.close(fd)
        try:
            Foo.set_log_file(path, level="ERROR")
            Foo.set_log_level("DEBUG")
            tee = Foo.logger._managed_file_handler
            self.assertEqual(tee.level, logging.ERROR)
            # Unpinned handlers (the default stream handler) still track.
            for other in Foo.logger.handlers:
                if other is not tee:
                    self.assertEqual(other.level, logging.DEBUG)

            # A tee attached WITHOUT an explicit level keeps tracking.
            Foo.set_log_file(path)
            Foo.set_log_level("INFO")
            self.assertEqual(Foo.logger._managed_file_handler.level, logging.INFO)
        finally:
            Foo.set_log_file(None)
            os.unlink(path)

    def test_set_log_level_preserves_explicit_buffer_level(self):
        """Same pin for the ring buffer: an explicit capture level survives
        later set_log_level calls."""

        class Foo(LoggingMixin):
            pass

        Foo.enable_log_buffer(level="WARNING")
        Foo.set_log_level("DEBUG")
        self.assertEqual(Foo.logger._ring_buffer_handler.level, logging.WARNING)
        Foo.disable_log_buffer()

    def test_custom_level_methods_accept_preset_and_color(self):
        """Bug: success/result/notice/progress passed preset=/color= straight
        into stdlib Logger.log → TypeError. They now route through
        _log_custom like info/debug/warning/error/critical."""
        logger = self._fresh_logger()
        logger.handlers = []
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(LevelAwareFormatter(logger=logger, strip_html=True))
        logger.addHandler(handler)
        logger.setLevel("DEBUG")

        logger.success("done", preset="bold")  # raised TypeError before
        logger.progress("halfway", color="INFO")
        out = stream.getvalue()
        self.assertIn("done", out)
        self.assertIn("halfway", out)
        self.assertNotIn("<span", out)  # stream output stays stripped

    def test_disabled_level_skips_styling_work(self):
        """preset=/color= HTML formatting is skipped entirely when the record's
        level is disabled (it previously ran before the enabled check)."""
        from unittest.mock import MagicMock, patch as mock_patch

        logger = self._fresh_logger()
        logger.setLevel(logging.ERROR)
        with mock_patch.object(
            LoggerExt, "format_message_as_html", MagicMock(return_value="X")
        ) as mocked:
            logger.info("hidden", preset="bold")
        self.assertEqual(mocked.call_count, 0)

    def test_log_table_emits_single_record(self):
        """Bug: log_table pushed one record per table line → paragraph
        spacing and a proportional font broke alignment in Qt widget
        handlers. It now mirrors log_box/log_group: one raw record."""

        class Foo(LoggingMixin):
            pass

        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget, use_html=False)
        handler.setLevel(logging.DEBUG)
        Foo.logger.handlers = [handler]

        Foo().log_table(
            [["alpha", 1], ["beta", 2]], headers=["name", "count"], title="Totals"
        )
        self.assertEqual(len(widget.messages), 1)
        msg = widget.messages[0]
        for token in ("Totals", "name", "count", "alpha", "beta"):
            self.assertIn(token, msg)

    def test_log_group_emits_single_record(self):
        """The mixin's log_group mirrors log_table: one raw record, so a
        widget handler renders the whole group as ONE paragraph."""

        class Foo(LoggingMixin):
            pass

        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget, use_html=False)
        handler.setLevel(logging.DEBUG)
        Foo.logger.handlers = [handler]

        Foo().log_group("Totals", ["alpha", "beta"])
        self.assertEqual(len(widget.messages), 1)
        for token in ("Totals", "alpha", "beta"):
            self.assertIn(token, widget.messages[0])

    def test_log_group_falls_back_on_an_unpatched_logger(self):
        """Bug: engines that accept a caller-supplied ``logger=`` (shader
        templates, and any future one) were handed a plain stdlib logger and
        raised ``AttributeError: 'Logger' object has no attribute
        'log_group'``. The mixin degrades to one line per item instead."""

        class Foo(LoggingMixin):
            pass

        records = []

        class _Capture(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        plain = logging.getLogger("test_log_group_plain_logger")
        plain.handlers = [_Capture()]
        plain.setLevel(logging.INFO)
        plain.propagate = False
        self.assertFalse(hasattr(plain, "log_raw"), "logger must be unpatched")

        foo = Foo()
        foo.logger = plain  # engines assign a caller-supplied logger like this
        foo.log_group("Totals", ["alpha", "beta"])

        self.assertEqual(records, ["Totals", "  alpha", "  beta"])

    def test_log_group_level_means_the_same_thing_on_both_paths(self):
        """``level`` is the group's severity, not a per-path knob: it colors
        the title on a patched logger and picks the log method on the plain
        fallback. A mismatch here would make the same call render as INFO in a
        panel and WARNING in a log file."""

        class Foo(LoggingMixin):
            pass

        # Patched path: the title carries the level's color.
        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget, use_html=True)
        handler.setLevel(logging.DEBUG)
        Foo.logger.handlers = [handler]
        Foo().log_group("Totals", ["alpha"], level="warning")
        self.assertIn(LoggerExt.get_color("WARNING"), widget.messages[0])

        # Plain path: the records come out at that level.
        levels = []

        class _Capture(logging.Handler):
            def emit(self, record):
                levels.append(record.levelname)

        plain = logging.getLogger("test_log_group_level_plain")
        plain.handlers = [_Capture()]
        plain.setLevel(logging.DEBUG)
        plain.propagate = False

        foo = Foo()
        foo.logger = plain
        foo.log_group("Totals", ["alpha"], level="warning")
        self.assertEqual(levels, ["WARNING", "WARNING"])

    def test_log_group_ignores_an_empty_item_list(self):
        """No items means nothing worth a section — emit nothing at all,
        rather than a bare orphan title."""

        class Foo(LoggingMixin):
            pass

        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget, use_html=False)
        handler.setLevel(logging.DEBUG)
        Foo.logger.handlers = [handler]

        Foo().log_group("Totals", [])
        self.assertEqual(widget.messages, [])

    def test_format_table_display_width_alignment(self):
        """Bug: format_table measured cells with len() — an emoji/CJK cell
        (display width 2, len 1) misaligned every column after it."""
        from pythontk.core_utils.logging_mixin import TableMixin

        mixin = TableMixin()
        out = mixin.format_table([["✅", "ok"], ["x", "yy"]], headers=["s", "msg"])
        widths = {LoggerExt._layout.display_width(ln) for ln in out.split("\n")}
        self.assertEqual(
            len(widths),
            1,
            f"misaligned lines (display widths {sorted(widths)}):\n{out}",
        )


class LoggingMixinReviewRegressionTest(BaseTestCase):
    """Bottom-up review of ``logging_mixin`` (2026-09-02): defects pinned
    red-first before the fix landed."""

    def setUp(self):
        super().setUp()
        self.logger = logging.Logger("test_review", logging.DEBUG)
        self.logger.handlers = []
        LoggerExt.patch(self.logger)
        self.logger.handlers = []
        self.stream = io.StringIO()
        self.handler = logging.StreamHandler(self.stream)
        self.handler.setLevel(logging.DEBUG)
        self.logger.addHandler(self.handler)

    def tearDown(self):
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
        super().tearDown()

    def test_patched_methods_report_the_callers_location(self):
        """Bug: every patched level method (``info``/``success``/
        ``error_once``/``exception``…) went through two or three wrapper
        frames inside this module before reaching ``Logger.log``, so
        ``record.funcName``/``lineno``/``pathname`` pointed at
        ``_log_custom`` in ``logging_mixin.py`` for EVERY record — any
        ``%(filename)s:%(lineno)d`` format, and every ring-buffer record,
        carried useless provenance."""
        self.handler.setFormatter(logging.Formatter("%(funcName)s %(message)s"))

        def caller_frame():
            self.logger.info("info")
            self.logger.success("success")
            self.logger.error_once("once", cache_key="review-once")
            try:
                raise ValueError("boom")
            except ValueError:
                self.logger.exception("exc")

        caller_frame()
        lines = self.stream.getvalue().splitlines()
        for tag in ("info", "success", "once", "exc"):
            line = next(ln for ln in lines if ln.endswith(" " + tag))
            self.assertTrue(
                line.startswith("caller_frame "),
                f"{tag!r} record attributed to {line.split()[0]!r}, not the caller",
            )

    def test_percent_in_prefix_or_suffix_survives_formatting(self):
        """Bug: ``set_log_prefix("50% ")`` was spliced verbatim into the
        %-style format string, so the stdlib raised ``TypeError: not enough
        arguments for format string`` on every record — the message was
        swallowed into ``handleError`` and never reached the sink."""
        self.logger.set_log_prefix("50% ")
        self.logger.set_log_suffix(" (100%)")
        self.logger.info("hello")
        output = self.stream.getvalue()
        self.assertIn("50% hello (100%)", output)

    def test_log_box_splits_embedded_newlines_and_coerces_non_strings(self):
        """Bug: an item holding a newline was measured as one long line
        and emitted as one padded row, so the box border broke in the
        middle of the row; a non-string item raised on width measurement."""
        self.logger.log_box("T\nsub", ["a\nb", 42], max_width=40)
        lines = self.stream.getvalue().strip().split("\n")
        widths = {LoggerExt._layout.display_width(ln) for ln in lines}
        self.assertEqual(len(widths), 1, f"ragged box:\n{lines}")
        for ln in lines:
            self.assertTrue(ln[0] in "╔║╟╚" and ln[-1] in "╗║╢╝", repr(ln))
        self.assertTrue(any("sub" in ln for ln in lines))
        self.assertTrue(any("42" in ln for ln in lines))

    def test_log_divider_fits_the_handler_width(self):
        """``log_divider()`` was hard-coded to 60 columns while ``log_box``
        already fits itself to ``box_width`` → the narrowest attached
        handler → ``DEFAULT_BOX_WIDTH``; a rule that ignores a 40-column
        panel wraps onto two lines. Both now share one width resolver."""

        class NarrowHandler(logging.StreamHandler):
            def available_columns(self):
                return 40

        self.logger.handlers = []
        narrow = NarrowHandler(self.stream)
        narrow.setLevel(logging.DEBUG)
        self.logger.addHandler(narrow)

        self.logger.log_divider()
        self.assertEqual(self.stream.getvalue().strip(), "─" * 40)

    def test_log_table_fits_the_handler_width(self):
        """``log_table`` capped every table at a fixed 160 columns while
        ``log_box``/``log_divider`` fit the narrowest handler, so a report's
        table wrapped in the 60-column panel its box fit."""

        class NarrowHandler(logging.StreamHandler):
            def available_columns(self):
                return 60

        class Report(LoggingMixin):
            pass

        stream = io.StringIO()
        narrow = NarrowHandler(stream)
        narrow.setLevel(logging.DEBUG)
        Report.logger.handlers = [narrow]
        self.addCleanup(setattr, Report.logger, "handlers", [])

        Report().log_table(
            [["a" * 50, "b" * 50, "c" * 50]], ["one", "two", "three"], title="Totals"
        )
        lines = stream.getvalue().strip().split("\n")
        widest = max(LoggerExt._layout.display_width(ln) for ln in lines)
        self.assertLessEqual(widest, 60, "\n".join(lines))

        # And like a box, an explicit ``box_width`` wins over the handler.
        Report.logger.box_width = 40
        stream.seek(0)
        stream.truncate()
        Report().log_table([["a" * 50, "b" * 50]], ["one", "two"])
        lines = stream.getvalue().strip().split("\n")
        widest = max(LoggerExt._layout.display_width(ln) for ln in lines)
        self.assertLessEqual(widest, 40, "\n".join(lines))

    def test_default_text_handler_asks_for_the_log_box_font_stack(self):
        """The Qt-free handler marked records up ``font-family:monospace``.
        No family has that name on Windows, so a Qt pane substituted its UI
        font (Tahoma, proportional) and a box's borders missed each other.
        It must ask for the concrete stack ``log_box`` pins its own rows to."""
        import re

        class Panel(LoggingMixin):
            pass

        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget, monospace=True)
        handler.setLevel(logging.DEBUG)
        Panel.logger.handlers = [handler]
        self.addCleanup(setattr, Panel.logger, "handlers", [])

        Panel.logger.log_box("Plain", ["row"])  # the handler's span alone
        Panel.logger.log_box("Tinted", ["row"], level="SUCCESS")  # + log_box's
        Panel.logger.warning("a regular record")
        stacks = {
            stack
            for message in widget.messages
            for stack in re.findall(r"font-family:([^;\"]+)", message)
        }
        self.assertEqual(len(stacks), 1, stacks)

    def test_default_text_handler_keeps_raw_blocks_preformatted(self):
        """With ``monospace=False`` -- its constructor default -- the handler
        appended raw records bare, so an HTML pane collapsed a ``log_group``'s
        line breaks (measured in a QTextBrowser: "Totals ▎ alpha ▎ beta" on
        ONE line) and drew boxes proportional. A raw record is a preformatted
        block: an HTML sink always gets it monospace with its whitespace kept,
        as uitk's TextEditLogHandler does; a plain-text sink gets it bare."""

        class Panel(LoggingMixin):
            pass

        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget)  # use_html=True, monospace=False
        handler.setLevel(logging.DEBUG)
        Panel.logger.handlers = [handler]
        self.addCleanup(setattr, Panel.logger, "handlers", [])

        Panel.logger.log_group("Totals", ["alpha", "beta"])
        self.assertIn("white-space:pre;", widget.messages[0])
        self.assertIn(LoggerExt.MONOSPACE_FAMILIES, widget.messages[0])

        widget.messages.clear()
        plain = DefaultTextLogHandler(widget, use_html=False)
        plain.setLevel(logging.DEBUG)
        Panel.logger.handlers = [plain]
        Panel.logger.log_divider(width=10)
        self.assertEqual(widget.messages, ["─" * 10])

        # monospace names a font, which a plain-text sink cannot use either.
        widget.messages.clear()
        plain_mono = DefaultTextLogHandler(widget, use_html=False, monospace=True)
        plain_mono.setLevel(logging.DEBUG)
        Panel.logger.handlers = [plain_mono]
        Panel.logger.log_divider(width=10)
        self.assertEqual(widget.messages, ["─" * 10])


class TextHandlerScopeTest(unittest.TestCase):
    """``set_text_handler`` looked per-logger and was process-global.

    It is attached to every logger by ``_patch_logger_methods``, so
    ``self.logger.set_text_handler(X)`` reads as configuring THIS logger. It
    assigned ``LoggerExt._text_handler`` -- a class attribute -- because it
    sat in the ``direct_methods`` map, the one for "methods that don't need
    self". Setting it on one class therefore changed it for every unrelated
    class in the process.

    It had already cost a consumer: extapps' compositor slots attach their
    handler by hand with the comment "``_set_text_handler`` would force this
    handler process-wide", bypassing the seam that exists for exactly that job.

    Per-logger now, with the class attribute kept as the process-wide DEFAULT
    so a deliberate global still works.
    """

    def setUp(self):
        from pythontk.core_utils.logging_mixin import LoggerExt

        self._prior = LoggerExt._text_handler
        self.addCleanup(setattr, LoggerExt, "_text_handler", self._prior)

    @staticmethod
    def _pair():
        from pythontk import LoggingMixin

        class Alpha(LoggingMixin):
            pass

        class Beta(LoggingMixin):
            pass

        return Alpha(), Beta()

    def test_setting_on_one_logger_leaves_another_alone(self):
        class Custom:
            pass

        a, b = self._pair()
        before = b.logger.get_text_handler()
        a.logger.set_text_handler(Custom)
        self.assertIs(a.logger.get_text_handler(), Custom)
        self.assertIs(
            b.logger.get_text_handler(),
            before,
            "an unrelated class's text handler was changed process-wide",
        )

    def test_the_class_attribute_is_still_the_process_default(self):
        """A deliberate global default must keep working -- the defect was the
        per-logger call leaking into it, not the default existing."""
        from pythontk.core_utils.logging_mixin import LoggerExt

        class GlobalDefault:
            pass

        LoggerExt._text_handler = GlobalDefault
        a, b = self._pair()
        self.assertIs(a.logger.get_text_handler(), GlobalDefault)
        self.assertIs(b.logger.get_text_handler(), GlobalDefault)

    def test_a_per_logger_handler_wins_over_the_default(self):
        from pythontk.core_utils.logging_mixin import LoggerExt

        class GlobalDefault:
            pass

        class Mine:
            pass

        LoggerExt._text_handler = GlobalDefault
        a, b = self._pair()
        a.logger.set_text_handler(Mine)
        self.assertIs(a.logger.get_text_handler(), Mine)
        self.assertIs(b.logger.get_text_handler(), GlobalDefault)

    def test_an_instance_still_resolves_to_its_class(self):
        """Documented behavior of the getter: it returns a CLASS whether a
        class or an instance was set, because _add_handler constructs it."""

        class Custom:
            pass

        a, _ = self._pair()
        a.logger.set_text_handler(Custom())
        self.assertIs(a.logger.get_text_handler(), Custom)

    def test_set_default_text_handler_is_the_deliberate_global(self):
        """The seam that replaces the accident: a host wanting one handler
        process-wide asks for it, instead of getting it from whichever panel
        happened to open first."""
        from pythontk.core_utils.logging_mixin import DefaultTextLogHandler, LoggerExt

        class Shared:
            pass

        a, b = self._pair()
        LoggerExt.set_default_text_handler(Shared)
        self.assertIs(a.logger.get_text_handler(), Shared)
        self.assertIs(b.logger.get_text_handler(), Shared)
        LoggerExt.set_default_text_handler(None)
        self.assertIs(a.logger.get_text_handler(), DefaultTextLogHandler)

    def test_the_default_is_unchanged_when_nothing_is_set(self):
        from pythontk.core_utils.logging_mixin import DefaultTextLogHandler

        a, _ = self._pair()
        self.assertIs(a.logger.get_text_handler(), DefaultTextLogHandler)


class LayoutCharacterizationTest(BaseTestCase):
    """Golden output of every block the logger lays out: boxes, dividers,
    groups and tables, character for character.

    Pinned before ``logging_mixin`` was split into a package (2026-09-26), so
    the layout's move out of ``LoggerExt`` is proven output-identical rather
    than merely still-aligned. Inputs hold only characters whose width
    ``wcwidth`` and the built-in heuristic agree on (ASCII, CJK, emoji of the
    2-column blocks, a combining mark), so the goldens hold with or without
    the optional package. NBSP -- the box's fill -- is shown as a middle dot.
    """

    NBSP_SHOWN = "\u00b7"
    RAW_OPEN = (
        "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace;"
        ' white-space:pre;">'
    )

    LINK_ITEM = (
        "see "
        + LoggerExt._log_link("pCube1_long_node_name", "select", node="|grp|pCube1")
        + " for the details of this missing object"
    )

    BOX_CASES = {
        "plain": (("Title", ["alpha", "beta gamma"]), {"max_width": 40}),
        "wraps": (("Summary", ["word " * 12, "short"]), {"max_width": 30}),
        "center": (("Centered title", ["x"]), {"align": "center", "max_width": 40}),
        "right": (
            ("Right", ["a longer item line"]),
            {"align": "right", "max_width": 40},
        ),
        "wide": (
            (
                "\uff2f\uff2b \u2705 \U0001f642",
                ["cafe\u0301 ok", "\uff2f\uff2b" * 8, "\u2705 done"],
            ),
            {"max_width": 20},
        ),
        "path": (
            ("Paths", ["D:/maps/baked/some_long_folder/floor_Lightmap_Roughness.exr"]),
            {"max_width": 30},
        ),
        "path_backslash": (
            (
                "Paths",
                ["D:\\maps\\baked\\floor_Lightmap_Roughness_with_a_long_name.exr"],
            ),
            {"max_width": 26},
        ),
        "link": (("Links", [LINK_ITEM]), {"max_width": 34}),
        "title_only": (("Only a title",), {}),
        "newlines_and_ints": (("Two\nlines", [1, 2.5, "a\nb"]), {"max_width": 30}),
        "bare_string_items": (("Bare", "one item string"), {"max_width": 30}),
        "tiny": (("Tiny box title", ["abcdefghijkl"]), {"max_width": 5}),
        "long_title_wraps": (
            ("A very long title that must wrap inside the box", ["i1", "i2"]),
            {"max_width": 24},
        ),
        "level": (("Done", ["ok"]), {"level": "SUCCESS", "max_width": 30}),
        "bg": (
            ("Alert", ["bad", "worse"]),
            {"level": "ERROR", "bg": "#222", "max_width": 30},
        ),
        "bg_level_name": (("Tinted", ["x"]), {"bg": "SUCCESS", "max_width": 30}),
        "empty_item": (("Empty", [""]), {"max_width": 30}),
        "default_width": (("Default", ["word " * 30]), {}),
    }

    TABLE_CASES = {
        "basic": (([["a", 1], ["bb", 22]], ["name", "n"]), {}),
        "title": (([["alpha", "x"], ["b", "yy"]], ["col", "v"]), {"title": "My table"}),
        "clamp_total": (
            ([["a" * 30, "b" * 30, "c" * 30]], ["h1", "h2", "h3"]),
            {"max_width": 40},
        ),
        "col_max": (([["a" * 30, "short"]], ["h1", "h2"]), {"col_max_width": 10}),
        "narrow": (
            ([["abcdef", "ghijkl", "mnopqr", "stuvwx"]], ["a", "b", "c", "d"]),
            {"max_width": 12},
        ),
        "ragged_rows": (([["only"], ["a", "b", "extra"]], ["h1", "h2"]), {}),
        "wide_chars": (
            (
                [
                    ["\u2705", "ok"],
                    ["\uff2f\uff2b", "cafe\u0301"],
                    ["\U0001f642x", "y"],
                ],
                ["s", "msg"],
            ),
            {},
        ),
        "wrap": (
            (
                [["x", "a long line of prose that wraps across rows\nsecond para"]],
                ["k", "text"],
            ),
            {"max_width": 30, "wrap": True},
        ),
        "wrap_path": (
            ([["tex", "D:/maps/baked/floor_Lightmap_Roughness.exr"]], ["k", "path"]),
            {"max_width": 24, "wrap": True},
        ),
        "markup_false": (
            ([["wood_<UDIM>.png", "<b>"]], ["file", "tag"]),
            {"markup": False, "title": "<raw> title"},
        ),
        "markup_true": (
            ([['<span style="color:red">red</span>', "x"]], ["colored", "v"]),
            {},
        ),
        "long_title": (
            ([["a", "b"]], ["h1", "h2"]),
            {"title": "A title longer than the table", "max_width": 10},
        ),
        "empty": (([], ["h"]), {}),
    }

    BOX_GOLDEN = {
        "plain": (
            14,
            (
                "╔════════════╗\n"
                "║·Title······║\n"
                "╟────────────╢\n"
                "║·alpha······║\n"
                "║·beta gamma·║\n"
                "╚════════════╝\n"
            ),
        ),
        "wraps": (
            28,
            (
                "╔══════════════════════════╗\n"
                "║·Summary··················║\n"
                "╟──────────────────────────╢\n"
                "║·word word word word word·║\n"
                "║·word word word word word·║\n"
                "║·word word ···············║\n"
                "║·short····················║\n"
                "╚══════════════════════════╝\n"
            ),
        ),
        "center": (
            18,
            (
                "╔════════════════╗\n"
                "║·Centered title·║\n"
                "╟────────────────╢\n"
                "║·x··············║\n"
                "╚════════════════╝\n"
            ),
        ),
        "right": (
            22,
            (
                "╔════════════════════╗\n"
                "║··············Right·║\n"
                "╟────────────────────╢\n"
                "║·a longer item line·║\n"
                "╚════════════════════╝\n"
            ),
        ),
        "wide": (
            20,
            (
                "╔══════════════════╗\n"
                "║·ＯＫ ✅ 🙂·······║\n"
                "╟──────────────────╢\n"
                "║·café ok··········║\n"
                "║·ＯＫＯＫＯＫＯＫ·║\n"
                "║·ＯＫＯＫＯＫＯＫ·║\n"
                "║·✅ done··········║\n"
                "╚══════════════════╝\n"
            ),
        ),
        "path": (
            30,
            (
                "╔════════════════════════════╗\n"
                "║·Paths······················║\n"
                "╟────────────────────────────╢\n"
                "║·D:/maps/baked/·············║\n"
                "║·some_long_folder/··········║\n"
                "║·floor_Lightmap_Roughness.e·║\n"
                "║·xr·························║\n"
                "╚════════════════════════════╝\n"
            ),
        ),
        "path_backslash": (
            26,
            (
                "╔════════════════════════╗\n"
                "║·Paths··················║\n"
                "╟────────────────────────╢\n"
                "║·D:\\maps\\baked\\·········║\n"
                "║·floor_Lightmap_Roughne·║\n"
                "║·ss_with_a_long_name.ex·║\n"
                "║·r······················║\n"
                "╚════════════════════════╝\n"
            ),
        ),
        "link": (
            33,
            (
                "╔═══════════════════════════════╗\n"
                "║·Links·························║\n"
                "╟───────────────────────────────╢\n"
                "║·see pCube1_long_node_name for·║\n"
                "║·the details of this missing···║\n"
                "║·object························║\n"
                "╚═══════════════════════════════╝\n"
            ),
        ),
        "title_only": (
            16,
            ("╔══════════════╗\n║·Only a title·║\n╚══════════════╝\n"),
        ),
        "newlines_and_ints": (
            9,
            (
                "╔═══════╗\n"
                "║·Two···║\n"
                "║·lines·║\n"
                "╟───────╢\n"
                "║·1·····║\n"
                "║·2.5···║\n"
                "║·a·····║\n"
                "║·b·····║\n"
                "╚═══════╝\n"
            ),
        ),
        "bare_string_items": (
            19,
            (
                "╔═════════════════╗\n"
                "║·Bare············║\n"
                "╟─────────────────╢\n"
                "║·one item string·║\n"
                "╚═════════════════╝\n"
            ),
        ),
        "tiny": (
            8,
            (
                "╔══════╗\n"
                "║·Tiny·║\n"
                "║·box··║\n"
                "║·titl·║\n"
                "║·e····║\n"
                "╟──────╢\n"
                "║·abcd·║\n"
                "║·efgh·║\n"
                "║·ijkl·║\n"
                "╚══════╝\n"
            ),
        ),
        "long_title_wraps": (
            21,
            (
                "╔═══════════════════╗\n"
                "║·A very long title·║\n"
                "║·that must wrap····║\n"
                "║·inside the box····║\n"
                "╟───────────────────╢\n"
                "║·i1················║\n"
                "║·i2················║\n"
                "╚═══════════════════╝\n"
            ),
        ),
        "level": (
            8,
            ("╔══════╗\n║·Done·║\n╟──────╢\n║·ok···║\n╚══════╝\n"),
        ),
        "bg": (
            9,
            ("╔═══════╗\n║·Alert·║\n╟───────╢\n║·bad···║\n║·worse·║\n╚═══════╝\n"),
        ),
        "bg_level_name": (
            10,
            ("╔════════╗\n║·Tinted·║\n╟────────╢\n║·x······║\n╚════════╝\n"),
        ),
        "empty_item": (
            9,
            ("╔═══════╗\n║·Empty·║\n╟───────╢\n║·······║\n╚═══════╝\n"),
        ),
        "default_width": (
            98,
            (
                "╔════════════════════════════════════════════════════════════════════════════════════════════════╗\n"
                "║·Default························································································║\n"
                "╟────────────────────────────────────────────────────────────────────────────────────────────────╢\n"
                "║·word word word word word word word word word word word word word word word word word word word·║\n"
                "║·word word word word word word word word word word word ········································║\n"
                "╚════════════════════════════════════════════════════════════════════════════════════════════════╝\n"
            ),
        ),
    }

    BOX_HTML_GOLDEN = {
        "link": (
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace; white-space:pre;\">╔═══════════════════════════════╗\n"
            "║·Links·························║\n"
            "╟───────────────────────────────╢\n"
            '║·see <a href="action://select?node=%7Cgrp%7CpCube1" style="text-decoration:underline">pCube1_long_node_name</a> for·║\n'
            "║·the details of this missing···║\n"
            "║·object························║\n"
            "╚═══════════════════════════════╝</span>"
        ),
        "level": (
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace; white-space:pre;\"><span style=\"color:#9CC69B;font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre\">╔══════╗\n"
            "║·Done·║\n"
            "╟──────╢\n"
            "║·ok···║\n"
            "╚══════╝</span></span>"
        ),
        "bg": (
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace; white-space:pre;\"><span style=\"font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre;color:#D4908F;background-color:#222\">╔═══════╗</span>\n"
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre;color:#D4908F;background-color:#222\">║·Alert·║</span>\n"
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre;color:#D4908F;background-color:#222\">╟───────╢</span>\n"
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre;color:#D4908F;background-color:#222\">║·bad···║</span>\n"
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre;color:#D4908F;background-color:#222\">║·worse·║</span>\n"
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre;color:#D4908F;background-color:#222\">╚═══════╝</span></span>"
        ),
        "bg_level_name": (
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace; white-space:pre;\"><span style=\"font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre;background-color:#9CC69B\">╔════════╗</span>\n"
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre;background-color:#9CC69B\">║·Tinted·║</span>\n"
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre;background-color:#9CC69B\">╟────────╢</span>\n"
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre;background-color:#9CC69B\">║·x······║</span>\n"
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace;white-space:pre;background-color:#9CC69B\">╚════════╝</span></span>"
        ),
    }

    TABLE_GOLDEN = {
        "basic": ("name | n \n-----+---\na    | 1 \nbb   | 22"),
        "title": ("My table\n--------\ncol   | v \n------+---\nalpha | x \nb     | yy"),
        "clamp_total": (
            "h1           | h2          | h3         \n"
            "-------------+-------------+------------\n"
            "aaaaaaaaa... | bbbbbbbb... | cccccccc..."
        ),
        "col_max": ("h1         | h2   \n-----------+------\naaaaaaa... | short"),
        "narrow": ("a | b | c | d\n--+---+---+--\na | g | m | s"),
        "ragged_rows": ("h1   | h2\n-----+---\nonly |   \na    | b "),
        "wide_chars": (
            "s    | msg \n-----+-----\n✅   | ok  \nＯＫ | café\n🙂x  | y   "
        ),
        "wrap": (
            "k | text                      \n"
            "--+---------------------------\n"
            "x | a long line of prose that \n"
            "  | wraps across rows         \n"
            "  | second para               "
        ),
        "wrap_path": (
            "k  | path               \n"
            "---+--------------------\n"
            "te | D:/maps/baked/     \n"
            "x  | floor_Lightmap_Roug\n"
            "   | hness.exr          "
        ),
        "markup_false": (
            "<raw> title\n"
            "-----------\n"
            "file            | tag\n"
            "----------------+----\n"
            "wood_<UDIM>.png | <b>"
        ),
        "markup_true": (
            'colored | v\n--------+--\n<span style="color:red">red</span>     | x'
        ),
        "long_title": ("A title...\n-------\nh1 | h2\n---+---\na  | b "),
        "empty": "",
    }

    DIVIDER_GOLDEN = [
        (
            "────────────\n"
            "========\n"
            "────────────────────────────────────────────────────────────────────────────────────────────────────\n"
            "─────────────────\n"
        ),
        [
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace; white-space:pre;\">────────────</span>",
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace; white-space:pre;\">========</span>",
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace; white-space:pre;\">────────────────────────────────────────────────────────────────────────────────────────────────────</span>",
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace; white-space:pre;\">─────────────────</span>",
        ],
    ]

    GROUP_GOLDEN = [
        ("\nGroup title\n▎ first\n▎ second ✅\n\nIndented\n▎   x\nEmpty title only\n"),
        [
            (
                "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace; white-space:pre;\">\n"
                '<span style="color:#D4B878; font-weight:bold">Group title</span>\n'
                '<span style="color:#888888">▎ first</span>\n'
                '<span style="color:#888888">▎ second ✅</span></span>'
            ),
            (
                "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace; white-space:pre;\">\n"
                '<span style="color:#FFFFFF; font-weight:bold">Indented</span>\n'
                '<span style="color:#123456">▎   x</span></span>'
            ),
            "<span style=\"font-family:'Consolas','Courier New',Monaco,monospace; white-space:pre;\">Empty title only</span>",
        ],
    ]

    LOG_TABLE_GOLDEN = [
        (
            "T\n"
            "-\n"
            "key  | value        \n"
            "-----+--------------\n"
            "a... | a long val...\n"
            "b    | v            "
        ),
    ]

    def setUp(self):
        super().setUp()
        self.logger = logging.Logger("layout_golden", logging.DEBUG)
        LoggerExt.patch(self.logger)
        for handler in self.logger.handlers[:]:  # patch()'s default stderr one
            self.logger.removeHandler(handler)
        self.stream = io.StringIO()
        plain = logging.StreamHandler(self.stream)
        plain.setLevel(logging.DEBUG)
        plain.setFormatter(LevelAwareFormatter(logger=self.logger, strip_html=True))
        self.logger.addHandler(plain)
        self.widget = MockTextWidget()
        html = DefaultTextLogHandler(self.widget, use_html=True, monospace=True)
        html.setLevel(logging.DEBUG)
        self.logger.addHandler(html)

    def tearDown(self):
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
        super().tearDown()

    def _shown(self, text):
        return text.replace(" ", self.NBSP_SHOWN)

    def test_boxes(self):
        for name, (args, kwargs) in self.BOX_CASES.items():
            with self.subTest(box=name):
                self.stream.seek(0)
                self.stream.truncate()
                self.widget.messages.clear()
                width = self.logger.log_box(*args, **kwargs)
                plain = self._shown(self.stream.getvalue())
                html = self._shown(self.widget.messages[-1])
                golden_width, golden_plain = self.BOX_GOLDEN[name]
                self.assertEqual(width, golden_width)
                self.assertEqual(plain, golden_plain)
                self.assertEqual(
                    html,
                    self.BOX_HTML_GOLDEN.get(
                        name, self.RAW_OPEN + golden_plain.rstrip("\n") + "</span>"
                    ),
                )

    def test_dividers(self):
        self.logger.log_divider(width=12)
        self.logger.log_divider(width=8, char="=")
        self.logger.log_divider()  # no handler reports a width: DEFAULT_BOX_WIDTH
        self.logger.box_width = 17
        self.logger.log_divider()
        self.assertEqual(
            [self.stream.getvalue(), self.widget.messages], self.DIVIDER_GOLDEN
        )

    def test_groups(self):
        self.logger.log_group("Group title", ["first", "second ✅"], level="WARNING")
        self.logger.log_group("Indented", ["x"], indent=4, item_color="#123456")
        self.logger.log_group("Empty title only", [])
        self.assertEqual(
            [self.stream.getvalue(), self.widget.messages], self.GROUP_GOLDEN
        )

    def test_tables(self):
        for name, (args, kwargs) in self.TABLE_CASES.items():
            with self.subTest(table=name):
                self.assertEqual(
                    TableMixin().format_table(*args, **kwargs), self.TABLE_GOLDEN[name]
                )

    def test_log_table_takes_the_box_width(self):
        class Panel(LoggingMixin):
            pass

        widget = MockTextWidget()
        handler = DefaultTextLogHandler(widget, use_html=False, monospace=True)
        handler.setLevel(logging.DEBUG)
        Panel.logger.handlers = [handler]
        Panel.logger.box_width = 20
        Panel().log_table(
            [["alpha", "a long value that clips"], ["b", "v"]],
            ["key", "value"],
            title="T",
        )
        self.assertEqual(widget.messages, self.LOG_TABLE_GOLDEN)


class RunLogTest(BaseTestCase):
    """``RunLog``: one bounded log per source, holding its newest runs."""

    def setUp(self):
        from pythontk.core_utils.logging_mixin import RunLog
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        self.RunLog = RunLog
        temp = TempArtifacts("test_run_log", policy="scoped")
        self.addCleanup(temp.cleanup)
        self.folder = temp.dir_path()
        self.logger = logging.getLogger("ptk_test_run_log")
        self.logger.setLevel(logging.ERROR)
        self.logger.propagate = False

    def test_the_file_is_named_by_its_source(self):
        """Every ``layout.ma`` of a production must not share one log, so the
        name carries a hash of the full path beside the readable stem."""
        a = os.path.join("projA", "shot1", "layout.ma")
        b = os.path.join("projA", "shot2", "layout.ma")
        name = self.RunLog.file_name
        self.assertEqual(name(a), name(a))
        self.assertNotEqual(name(a), name(b))
        self.assertRegex(name(a), r"^layout_[0-9a-f]{8}\.log$")
        self.assertRegex(
            name(os.path.join("x", "my scene ★.ma")), r"^my_scene_[0-9a-f]{8}\.log$"
        )
        self.assertEqual(name(""), "untitled.log")
        self.assertEqual(name(None, fallback="scratch"), "scratch.log")

    def test_each_run_is_bracketed_at_any_level_and_appended(self):
        """Header and footer reach the file whatever the logger's level, so a
        quiet run still records that it ran and how it ended."""
        path = os.path.join(self.folder, "a.log")
        for outcome in ("Export succeeded", "Export failed"):
            handler = self.RunLog.attach(self.logger, path, header="scene: café.ma")
            self.logger.info("filtered out at ERROR")
            self.logger.error("kept → ★")
            self.RunLog.detach(self.logger, handler, footer=outcome)
            self.assertNotIn(handler, self.logger.handlers)
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        headers = [ln for ln in lines if ln.startswith(self.RunLog.RUN_MARKER)]
        footers = [ln for ln in lines if ln.startswith(self.RunLog.END_MARKER)]
        self.assertEqual(len(headers), 2, lines)
        self.assertIn("scene: café.ma", headers[0])
        self.assertRegex(footers[0], r"Export succeeded \(\d+\.\d s\)$")
        self.assertIn("Export failed", footers[1])
        self.assertNotIn("filtered out", "\n".join(lines))
        self.assertEqual(sum("kept → ★" in ln for ln in lines), 2)

    def test_a_header_that_cannot_be_written_leaves_the_file_closed(self):
        """A lone surrogate cannot encode; the handler must close, not leak an
        open (on Windows, locked) file the next run cannot trim. The exception
        is kept, as a caller logging it with its traceback keeps it: the frame
        it holds would otherwise keep the unclosed handler alive."""
        path = os.path.join(self.folder, "bad.log")
        kept = None
        try:
            self.RunLog.attach(self.logger, path, header="\ud800")
        except UnicodeEncodeError as error:
            kept = error
        self.assertIsNotNone(kept)
        self.assertFalse(
            [h for h in self.logger.handlers if isinstance(h, logging.FileHandler)]
        )
        os.remove(path)  # PermissionError on Windows while a handle is open

    def test_capture_gives_the_file_detail_the_other_sinks_never_see(self):
        """The file records from *capture* while a panel that follows the
        logger keeps showing what it showed; detach puts both back."""
        self.logger.setLevel(logging.INFO)
        stream = io.StringIO()
        panel = logging.StreamHandler(stream)  # NOTSET: follows the logger
        self.logger.addHandler(panel)
        self.addCleanup(self.logger.removeHandler, panel)
        path = os.path.join(self.folder, "detail.log")
        handler = self.RunLog.attach(self.logger, path, capture=logging.DEBUG)
        self.logger.debug("fine detail")
        self.logger.info("the narrative")
        self.RunLog.detach(self.logger, handler, footer="done")
        with open(path, encoding="utf-8") as fh:
            content = fh.read()
        self.assertIn("fine detail", content)
        self.assertIn("the narrative", content)
        self.assertNotIn("fine detail", stream.getvalue())
        self.assertIn("the narrative", stream.getvalue())
        self.assertEqual(self.logger.level, logging.INFO)
        self.assertEqual(panel.level, logging.NOTSET)

    def test_what_a_run_warned_of_is_heard_and_no_more(self):
        class Engine(LoggingMixin):
            pass

        engine = Engine()
        engine.logger.setLevel("WARNING")
        engine.logger.warning("before")
        with engine.warned() as lost:
            engine.logger.info("read 3")
            engine.logger.warning("a bevel <hl>was</hl> applied")
            engine.logger.warning("a bevel <hl>was</hl> applied")
            engine.logger.error("a texture is missing")
        engine.logger.warning("after")
        self.assertEqual(lost, ["a bevel was applied", "a texture is missing"])

    def test_capture_leaves_a_pinned_handler_at_its_own_level(self):
        """A handler pinned below the logger (a DEBUG ring buffer) already
        records the detail; holding it at the panel's level would drop it."""
        self.logger.setLevel(logging.INFO)
        stream = io.StringIO()
        pinned = logging.StreamHandler(stream)
        pinned.setLevel(logging.DEBUG)
        pinned._pinned_level = True
        self.logger.addHandler(pinned)
        self.addCleanup(self.logger.removeHandler, pinned)
        handler = self.RunLog.attach(
            self.logger, os.path.join(self.folder, "p.log"), capture=logging.DEBUG
        )
        self.logger.debug("fine detail")
        self.RunLog.detach(self.logger, handler)
        self.assertIn("fine detail", stream.getvalue())
        self.assertEqual(pinned.level, logging.DEBUG)
        self.assertTrue(pinned._pinned_level)

    def test_trim_keeps_the_newest_whole_runs(self):
        path = os.path.join(self.folder, "big.log")
        with open(path, "w", encoding="utf-8") as fh:
            for i in range(200):
                fh.write(f"{self.RunLog.RUN_MARKER}run {i:03d}\n{'x' * 99}\n")
        self.assertFalse(self.RunLog.trim(path, max_bytes=10**6))  # under the cap
        self.assertTrue(self.RunLog.trim(path, max_bytes=4000))
        self.assertLessEqual(os.path.getsize(path), 2000)
        with open(path, encoding="utf-8") as fh:
            content = fh.read()
        self.assertTrue(content.startswith(self.RunLog.RUN_MARKER), content[:40])
        self.assertIn("run 199", content)
        self.assertNotIn("run 000", content)

    def test_sweep_removes_only_stale_logs(self):
        import time

        old = time.time() - 40 * 86400
        for name, mtime in (
            ("stale.log", old),
            ("fresh.log", None),
            ("kept.log", old),
            ("notes.txt", old),
        ):
            path = os.path.join(self.folder, name)
            open(path, "w").close()
            if mtime:
                os.utime(path, (mtime, mtime))
        removed = self.RunLog.sweep(
            self.folder, max_age_days=30, keep=[os.path.join(self.folder, "kept.log")]
        )
        self.assertEqual(removed, 1)
        self.assertEqual(
            sorted(os.listdir(self.folder)), ["fresh.log", "kept.log", "notes.txt"]
        )


class PlainTextFormatterTest(unittest.TestCase):
    """The plain-text formatters strip the MESSAGE, never its ``%`` template: an
    entity decoded there (``&percnt;``) read as a conversion, the format raised
    and the handler dropped the line (found in review)."""

    def _record(self, msg, *args):
        return logging.LogRecord("plain", logging.INFO, __file__, 1, msg, args, None)

    def _formatters(self):
        from pythontk.core_utils.logging_mixin.logger_ext import StripHtmlFormatter

        return (StripHtmlFormatter("%(message)s"), LevelAwareFormatter(strip_html=True))

    def test_an_entity_that_decodes_to_a_percent_sign_is_text(self):
        for formatter in self._formatters():
            with self.subTest(formatter=type(formatter).__name__):
                record = self._record("100&percnt; of %s", "abc")
                self.assertTrue(formatter.format(record).endswith("100% of abc"))
                self.assertEqual((record.msg, record.args), ("100&percnt; of %s", ("abc",)))

    def test_markup_in_an_argument_is_stripped_too(self):
        for formatter in self._formatters():
            with self.subTest(formatter=type(formatter).__name__):
                shown = formatter.format(self._record("moved %s", "<b>a &amp; b</b>"))
                self.assertTrue(shown.endswith("moved a & b"), shown)


if __name__ == "__main__":
    unittest.main(exit=False)

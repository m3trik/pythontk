# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.FieldRules: named values checked alone and against each other."""

import unittest

from pythontk import FieldRules


def _number(text):
    """A field read: a number, or the reason it is none."""
    try:
        return float(text)
    except (TypeError, ValueError):
        raise ValueError(f"A number, not {text!r}.")


def _at_most(low, high):
    if low > high:
        raise ValueError(f"No more than {high:g}.")


class FieldRulesTest(unittest.TestCase):
    def rules(self):
        return (
            FieldRules()
            .field("low", _number)
            .field("high", _number)
            .rule(("low", "high"), _at_most, blames="low")
        )

    def test_values_that_agree_have_no_problem(self):
        self.assertEqual(self.rules().problems({"low": "1", "high": "2"}), {})

    def test_a_field_read_refuses_its_own_value(self):
        self.assertEqual(self.rules().problems({"low": "x", "high": "2"}), {"low": "A number, not 'x'."})

    def test_a_rule_marks_only_the_field_it_blames(self):
        self.assertEqual(self.rules().problems({"low": "3", "high": "2"}), {"low": "No more than 2."})

    def test_a_rule_blames_every_field_it_reads_by_default(self):
        rules = FieldRules().field("a").field("b").rule(("a", "b"), lambda a, b: _at_most(a, b))
        self.assertEqual(rules.problems({"a": 3, "b": 2}), {"a": "No more than 2.", "b": "No more than 2."})

    def test_a_rule_waits_while_a_field_it_reads_is_refused(self):
        # The root cause shows alone: "high" is no number, so whether "low"
        # fits under it is not asked.
        self.assertEqual(self.rules().problems({"low": "3", "high": "x"}), {"high": "A number, not 'x'."})

    def test_the_first_rule_to_blame_a_field_names_its_reason(self):
        rules = self.rules().rule("low", lambda low: _at_most(low, 0), blames="low")
        self.assertEqual(rules.problems({"low": "3", "high": "2"}), {"low": "No more than 2."})

    def test_a_value_no_field_declares_is_read_as_it_is(self):
        # An expectation passed in beside the fields: the level count a group holds.
        rules = FieldRules().field("count", _number).rule(("count", "held"), _at_most, blames="count")
        self.assertEqual(rules.problems({"count": "5", "held": 3}), {"count": "No more than 3."})
        self.assertEqual(rules.problems({"count": "2", "held": 3}), {})

    def test_a_missing_value_reads_as_none(self):
        rules = FieldRules().field("a", lambda value: value if value is not None else "blank")
        self.assertEqual(rules.read({}), {"a": "blank"})

    def test_read_gives_each_fields_value(self):
        self.assertEqual(self.rules().read({"low": "1", "high": "2"}), {"low": 1.0, "high": 2.0})

    def test_read_refuses_with_the_first_problem(self):
        with self.assertRaisesRegex(ValueError, "No more than 2"):
            self.rules().read({"low": "3", "high": "2"})

    def test_read_leaves_out_values_no_field_declares(self):
        rules = FieldRules().field("a", _number).rule(("a", "held"), _at_most, blames="a")
        self.assertEqual(rules.read({"a": "1", "held": 3}), {"a": 1.0})

    def test_fields_lists_the_declared_names_in_order(self):
        self.assertEqual(self.rules().fields, ("low", "high"))

    def test_a_check_that_fails_for_another_reason_raises(self):
        # Only a ValueError says a value is wrong; anything else is a bug.
        rules = FieldRules().field("a").rule("a", lambda a: a.missing)
        with self.assertRaises(AttributeError):
            rules.problems({"a": 1})

    def test_a_blamed_field_must_be_one_the_rule_reads_or_declares(self):
        with self.assertRaises(ValueError):
            FieldRules().field("a").rule("a", lambda a: None, blames="b")

    def test_a_field_declared_twice_is_refused(self):
        with self.assertRaises(ValueError):
            FieldRules().field("a").field("a")


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/python
# coding=utf-8
"""``RigExpr``: a rig graph's expressions read from a host, carried through units, reduced."""

import ast
import math
import unittest
from unittest import mock

import numpy as np

from pythontk import CurveKey, KeyCurve, RigExpr, RigGraph, RigRefusal


class TestReduce(unittest.TestCase):
    def test_factors_a_host_wrote_cancel(self):
        """What a builder wrapped around the math (meters to centimeters, degrees to radians)
        folds away once the other side unwraps it."""
        self.assertEqual(RigExpr.reduce("(a * 0.01) / 0.01 * 100 * 0.01"), "a")
        self.assertEqual(RigExpr.from_python("degrees(radians(a))", ["a"]), "a")

    def test_a_factor_keeps_every_digit(self):
        self.assertEqual(RigExpr.from_python("radians(a)", ["a"]), f"a * {math.pi / 180.0!r}")

    def test_one_less_a_value_reads_as_a_reverse(self):
        self.assertEqual(RigExpr.reduce("a * -1.0 + 1.0"), "1.0 - a")

    def test_what_is_not_a_factor_stays(self):
        self.assertEqual(RigExpr.reduce("sin(a * 0.05) * 3 + 0"), "sin(a * 0.05) * 3.0")


class TestSplit(unittest.TestCase):
    def test_a_place_is_split_as_the_file_parts_a_matrix(self):
        """The turn, the size and the shear each host works out of a place's nine numbers are
        those the file's own node that takes a matrix apart gives, a mirrored place's too."""
        import random

        from pythontk import MaMatrix

        pick = random.Random(7)
        for _case in range(60):
            rows = [pick.uniform(-2.0, 2.0) for _number in range(9)]
            size, shear, turn, _at = MaMatrix.upright([*rows[:3], 0.0, *rows[3:6], 0.0, *rows[6:], 0.0, 0.0, 0.0, 0.0, 1.0])
            for kind, wanted in (("s", size), ("h", shear), ("r", MaMatrix.euler(turn))):
                for axis, number in zip("xyz", wanted):
                    said = RigExpr.value(RigExpr.SPLIT[f"{kind}{axis}"], dict(zip("abcdefghi", rows)))
                    self.assertAlmostEqual(said, number, 6, (kind, axis, rows))


class TestSpread(unittest.TestCase):
    """A factor goes into a sum only where that leaves fewer factors: one form, kept."""

    def test_a_factor_goes_in_where_it_saves_factors(self):
        for given, want in (
            ("(sin(a * 0.05) * 0.03 + b * 0.01) * 100", "sin(a * 0.05) * 3.0 + b"),
            ("(a * 0.01 + b * 0.01) * 100", "a + b"),
            ("(a - b * 0.5) * 2", "a * 2.0 - b"),
        ):
            with self.subTest(given):
                self.assertEqual(RigExpr.reduce(given), want)

    def test_a_factor_that_would_be_taken_more_stays_out(self):
        self.assertEqual(RigExpr.reduce("(a + b) * 100"), "(a + b) * 100.0")

    def test_a_size_every_square_under_a_root_shares_is_taken_once(self):
        """Bug/Fixed 2026-12-25: how far apart two points are, read in another unit, held the
        unit once an axis, inside the root: no one node says that."""
        for said, want in (
            ("sqrt(((a - b) * 100) ** 2 + ((c - d) * 100) ** 2)", "sqrt((a - b) ** 2.0 + (c - d) ** 2.0) * 100.0"),
            ("sqrt((a * 100 - 3) ** 2 + (c * 100) ** 2) * 0.01", "sqrt((a - 0.03) ** 2.0 + c ** 2.0)"),
            ("sqrt((a * -2) ** 2 + (c * 2) ** 2)", "sqrt((-a) ** 2.0 + c ** 2.0) * 2.0"),
            ("sqrt((a * 2) ** 2 + (c * 3) ** 2)", "sqrt((a * 2.0) ** 2.0 + (c * 3.0) ** 2.0)"),  # none they share
            ("sqrt((a * 2) ** 2 - (c * 2) ** 2)", "sqrt((a * 2.0) ** 2.0 - (c * 2.0) ** 2.0)"),
        ):
            with self.subTest(said):
                self.assertEqual(RigExpr.reduce(said), want)
                self.assertEqual(RigExpr.reduce(want), want)
                at = {"a": 1.7, "b": 0.4, "c": 0.9, "d": -0.2}
                self.assertAlmostEqual(RigExpr.value(said, at), RigExpr.value(want, at), 12)

    def test_a_factor_every_term_shares_is_taken_once(self):
        """A sum whose terms all take one factor is that sum times it: an arm's slide, ``(a +
        b) * k`` in a host's own nodes, was read through its units as ``a * k + b * k``, a
        driver of two multiplies that came back as two nodes where one had been. Fixed: 2026-12-19"""
        for given, want in (
            ("a * 2.5 + b * 2.5", "(a + b) * 2.5"),
            ("(a * 100 + b * 100) * 0.025", "(a + b) * 2.5"),
            ("a * -3.5 - b * 3.5", "(a + b) * -3.5"),
            ("a * 2.5 - b * 2.5 + c * 2.5 + 4", "(a - b + c) * 2.5 + 4.0"),
            ("a * 2.5 + b * 4", "a * 2.5 + b * 4.0"),  # no one factor: as it is
            ("a + b", "a + b"),
        ):
            with self.subTest(given=given):
                once = RigExpr.reduce(given)
                self.assertEqual(once, want)
                self.assertEqual(RigExpr.reduce(once), once)

    def test_a_second_reading_changes_nothing(self):
        for given in ("(a + b) * 100", "((a + b) * 2 + c) * 0.5", "sin(a * 0.0005) * 300.0 + b", "1.0 - a"):
            once = RigExpr.reduce(given)
            with self.subTest(given):
                self.assertEqual(RigExpr.reduce(once), once)


class TestAffine(unittest.TestCase):
    def test_one_variable_scaled_and_moved(self):
        self.assertEqual(RigExpr.affine("(a * 0.01) / 0.01 + 3"), ("a", 1.0, 3.0))
        self.assertEqual(RigExpr.affine("4 - a * 2"), ("a", -2.0, 4.0))

    def test_a_constant_and_what_reads_more(self):
        self.assertEqual(RigExpr.affine("2 * 3"), ("", 0.0, 6.0))
        self.assertIsNone(RigExpr.affine("a * b"))
        self.assertIsNone(RigExpr.affine("sin(a)"))


class TestLinear(unittest.TestCase):
    def test_a_sum_of_variables_each_by_its_factor(self):
        # a spline joint's roll: 2 * (roll + start + (end - start) * 0.25) + 180, in degrees
        factors, offset = RigExpr.linear("radians(2.0 * (roll + start + (end - start) * 0.25) + 180.0)")
        self.assertEqual(set(factors), {"roll", "start", "end"})
        for name, want in (("roll", 2.0), ("start", 1.5), ("end", 0.5)):
            self.assertAlmostEqual(factors[name], math.radians(want), 12)
        self.assertAlmostEqual(offset, math.pi, 12)

    def test_a_constant_has_no_variables(self):
        self.assertEqual(RigExpr.linear("3.0 * 2"), ({}, 6.0))

    def test_what_is_not_a_sum_of_factors_is_none(self):
        self.assertIsNone(RigExpr.linear("a * b + 1"))
        self.assertIsNone(RigExpr.linear("sin(a)"))


class TestThrough(unittest.TestCase):
    def test_a_driver_read_in_another_hosts_units(self):
        """A driver's ``radians(spin * -2.5)`` on a turn, read where turns are degrees."""
        self.assertEqual(RigExpr.through("radians(a * -2.5)", {}, (math.degrees(1.0), 0.0)), "a * -2.5")

    def test_a_factor_of_any_number_type_is_written_as_a_number(self):
        """A host's math library hands a factor as its own type (``numpy.float64``), which
        prints as a call the grammar has not: the expression says the number."""

        class Wrapped(float):
            def __repr__(self):
                return f"lib.float({float(self)!r})"

        said = RigExpr.through("a * 2", {"a": (Wrapped(4.0), Wrapped(1.0))}, (Wrapped(3.0), 0.0))
        self.assertNotIn("lib", said)
        self.assertEqual(set(RigExpr.names(said)), {"a"})

    def test_each_variable_and_the_value_through_their_own(self):
        expr = "(sin(a * 0.05) * 3 + b / 0.01) * 0.01"  # b in meters; gives meters
        self.assertEqual(RigExpr.through(expr, {"b": (100.0, 0.0)}, (100.0, 0.0)), "sin(a * 0.05) * 3.0 + b")

    def test_a_rest_put_in_and_taken_out_leaves_no_offset(self):
        """Bug: a joint's rest, told in a host's single precision both times, left 3e-05 of itself, and each
        crossing a sum to hold it. A number that is all there is stays, near none or not."""
        rest = (1.0, 17.35365)
        self.assertEqual(RigExpr.through("a - 17.35368", {}, rest, 1e-4), "a")
        for expr, near, want in (("a - 17.35368", 0.0, -3e-05), ("a - 17.35", 1e-4, 0.00365), ("-17.35368", 1e-4, -3e-05)):
            self.assertAlmostEqual(RigExpr.linear(RigExpr.through(expr, {}, rest, near))[1], want, 9, expr)
        self.assertEqual(RigExpr.through("a + 3e-05", {}, (1.0, 0.0), 1e-4), "a + 3e-05")


class TestFromPython(unittest.TestCase):
    def test_a_choice_is_a_select(self):
        self.assertEqual(RigExpr.from_python("a if a > 0 else -a", ["a"]), "select(a > 0.0, a, -a)")

    def test_what_the_grammar_lacks_is_none(self):
        self.assertIsNone(RigExpr.from_python("scene.objects['x'].location.x", []))
        self.assertIsNone(RigExpr.from_python("frame * 2", ["a"]))  # a source of its own, or nothing

    def test_a_driver_s_own_numbers_and_names_are_read(self):
        """Bug: a driver with ``pi`` in it (``sin(a * pi / 12)``), a test of two things or a
        ``round`` was one the grammar could not say, and its rig came baked. Fixed: 2026-12-22"""
        for driver, grammar in (
            ("sin(a * pi / 12)", "sin(a * 0.2617993877991494)"),
            ("a * tau", "a * 6.283185307179586"),
            ("log(a, 10)", "log(a) / log(10.0)"),
            ("log10(a)", "log(a) / 2.302585092994046"),
            ("hypot(a, b)", "sqrt(a ** 2.0 + b ** 2.0)"),
            ("fabs(a)", "abs(a)"),
            ("int(a * 2.6)", "trunc(a * 2.6)"),
            ("min(a)", "a"),
            ("a > 1 and b < 1", "a > 1.0 and b < 1.0"),
            ("a if a > 1 or not b > 1 else 0", "select(a > 1.0 or (not b > 1.0), a, 0.0)"),
            ("a and b", "select(a, b, a)"),  # Python's gives a side, not whether both hold
            ("a or b > 1", "select(a, a, b > 1.0)"),
            ("a if True else b", "a"),
            ("round(a, 2)", "round(a * 100.0) / 100.0"),
            ("round(2.46, 1)", "2.5"),
        ):
            with self.subTest(driver):
                self.assertEqual(RigExpr.from_python(driver, ["a", "b"]), RigExpr.reduce(grammar))
        self.assertEqual(RigExpr.from_python("pi * 2", ["pi"]), "pi * 2.0", "a variable called so is that variable")
        for past in ("round(a, 400)", "round(a, -400)"):  # a power of ten no number is
            self.assertIsNone(RigExpr.from_python(past, ["a"]), past)

    def test_names_read(self):
        self.assertEqual(RigExpr.names("select(a > 0, sin(b), a)"), {"a": 2, "b": 1})



class TestWords(unittest.TestCase):
    """Each word of the grammar means one thing, is spelled one way in a driver, and is
    read back as itself: the table is every word, checked against the grammar."""

    #: ``(the grammar's, a driver's)`` of each word, a call and a sign.
    SPELLED = (
        ("abs(a)", "abs(a)"),
        ("min(a, b)", "min(a, b)"),
        ("max(a, b)", "max(a, b)"),
        ("clamp(a, -1.0, 2.0)", "clamp(a, -1.0, 2.0)"),
        ("clamp(a, b, 2.0)", "min(max(a, b), 2.0)"),
        ("select(a < b, b, min(a, 2.0))", "clamp(a, b, 2.0)"),
        ("floor(a)", "floor(a)"),
        ("ceil(a)", "ceil(a)"),
        ("sqrt(c)", "sqrt(c)"),
        ("sin(a)", "sin(a)"),
        ("cos(a)", "cos(a)"),
        ("tan(a)", "tan(a)"),
        ("atan2(a, b)", "atan2(a, b)"),
        ("lerp(a, b, c)", "lerp(a, b, c)"),
        ("remap(a, 1.0, 5.0, b, 20.0)", "lerp(b, 20.0, clamp((a - 1.0) / 4.0))"),
        ("remap(a, b, c, 0.0, 1.0)", "0.0 if b == c else lerp(0.0, 1.0, clamp((a - b) / (c - b)))"),
        ("remap(a, 0.0, 1.0, b, c)", "lerp(b, c, clamp(a))"),
        ("remap(a - b, 0.0, 1.0, 2.0, c)", "lerp(2.0, c, clamp((a - b - 0.0) / 1.0))"),
        ("lerp(a, b, clamp(c, 0.0, 1.0))", "lerp(a, b, clamp(c, 0.0, 1.0))"),
        ("select(a > b, a, 2.0)", "a if a > b else 2.0"),
        ("select(a <= b, c, b)", "c if a <= b else b"),
        ("a + b", "a + b"),
        ("a - b", "a - b"),
        ("a * b", "a * b"),
        ("a / b", "a / b"),
        ("a % b", "fmod(a, b)"),
        ("c ** b", "pow(c, b)"),
        ("floor(a / b)", "floor(a / b)"),
        ("-a", "-a"),
        ("trunc(a)", "trunc(a)"),
        ("round(a)", "round(a)"),
        ("asin(a * 0.125)", "asin(a * 0.125)"),
        ("acos(a * 0.125)", "acos(a * 0.125)"),
        ("atan(a)", "atan(a)"),
        ("exp(a)", "exp(a)"),
        ("log(c)", "log(c)"),
        ("smoothstep(-8.0, 8.0, a)", "smoothstep(-8.0, 8.0, a)"),
        ("a > b and b < c", "a > b and b < c"),
        ("a > b or c > b", "a > b or c > b"),
        ("not a > b", "not a > b"),
    )
    #: Where each is held: both signs of a remainder, both sides of a range.
    AT = ({"a": -7.0, "b": 3.0, "c": 0.25}, {"a": 7.0, "b": -3.0, "c": 2.0}, {"a": 0.4, "b": 1.5, "c": 0.5}, {"a": 6.0, "b": 2.0, "c": 4.0}, {"a": -2.5, "b": 0.5, "c": 1.0})
    #: What a driver's words compute, as the host that runs one states them.
    DRIVER = {
        "abs": abs, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil, "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "tan": math.tan, "atan2": math.atan2, "fmod": math.fmod, "pow": math.pow, "lerp": lambda a, b, t: a + (b - a) * t,
        "clamp": lambda x, low=0.0, high=1.0: low if x < low else min(x, high), "trunc": math.trunc, "asin": math.asin, "acos": math.acos,
        "atan": math.atan, "exp": math.exp, "log": math.log, "round": lambda x: math.copysign(math.floor(abs(x) + 0.5), x),
        "smoothstep": lambda low, high, x: (lambda t: t * t * (3.0 - 2.0 * t))(min(max((x - low) / (high - low), 0.0), 1.0)),
    }  # fmt: skip

    def test_the_table_is_every_word(self):
        import ast

        from pythontk.core_utils.engines.rig_graph import rig_model

        trees = [ast.parse(grammar, mode="eval") for grammar, _driver in self.SPELLED]
        called = {node.func.id for tree in trees for node in ast.walk(tree) if isinstance(node, ast.Call)}
        called.add("keyed")  # a key curve's, which no driver's words say (:class:`TestKeyed`)
        self.assertEqual(called, set(rig_model.EXPR_FUNCTIONS))
        self.assertEqual(called, set(RigExpr.MEANS))
        signs = {type(node.op) for tree in trees for node in ast.walk(tree) if isinstance(node, (ast.BinOp, ast.UnaryOp))}
        stated = {kind for kind in rig_model._EXPR_NODES if issubclass(kind, (ast.operator, ast.unaryop))}
        self.assertEqual(stated - signs, {ast.FloorDiv, ast.UAdd}, "a floored quotient is a floor of one, a plus alone nothing")
        joined = {type(node.op) for tree in trees for node in ast.walk(tree) if isinstance(node, ast.BoolOp)}
        self.assertEqual(joined, {ast.And, ast.Or})

    def test_a_driver_says_each_and_it_reads_back(self):
        for grammar, driver in self.SPELLED:
            with self.subTest(grammar):
                self.assertEqual(RigExpr.to_python(grammar), driver)
                self.assertEqual(RigExpr.from_python(driver, "abc"), grammar)

    def test_a_driver_computes_what_the_word_means(self):
        for grammar, driver in self.SPELLED:
            for values in self.AT:
                with self.subTest(grammar, **values):
                    try:
                        meant = RigExpr.value(grammar, values)
                    except (ArithmeticError, ValueError):
                        continue  # no real value there (a root of a negative)
                    self.assertAlmostEqual(eval(driver, {"__builtins__": {}}, {**self.DRIVER, **values}), meant, places=12)

    def test_a_remainder_takes_its_dividends_sign(self):
        """What MEL's ``%`` and C's ``fmod`` give (measured where MEL runs: ``-7.0 % 3.0`` is -1)."""
        self.assertEqual(RigExpr.value("a % b", {"a": -7.0, "b": 3.0}), -1.0)
        self.assertEqual(RigExpr.value("a % b", {"a": 7.0, "b": -3.0}), 1.0)
        self.assertEqual(RigExpr.reduce("(-7.0) % 3.0"), "-1.0")

    def test_a_range_holds_at_its_ends(self):
        """What a host's range nodes (``remapValue``, ``setRange``) give past their input's ends."""
        held = [RigExpr.value("remap(a, 1.0, 5.0, 10.0, 20.0)", {"a": a}) for a in (0.0, 1.0, 3.0, 5.0, 6.0)]
        self.assertEqual(held, [10.0, 10.0, 15.0, 20.0, 20.0])
        self.assertEqual(RigExpr.value("remap(a, 2.0, 2.0, 10.0, 20.0)", {"a": 3.0}), 10.0, "a range of no width: its low end")

    def test_a_range_whose_ends_meet_is_its_low_end_s(self):
        """Bug, fixed 2026-12-28: a driver divided by the width of a range that has none."""
        self.assertEqual(RigExpr.to_python("remap(a, 1.0, 1.0, 10.0, 20.0)"), "10.0")
        still = RigExpr.to_python("clamp(a, remap(1, 0, 2, 0, b), 5)")  # nothing in its remap moves but the size
        clamp, lerp = (lambda x: min(max(x, 0.0), 1.0)), (lambda a, b, t: a + (b - a) * t)
        self.assertAlmostEqual(eval(still, {"clamp": clamp, "lerp": lerp, "a": 1.0, "b": 8.0, "min": min, "max": max}), 4.0)
        moving = "remap(a, b, c, 10.0, 20.0)"
        said = RigExpr.to_python(moving)
        self.assertEqual(RigExpr.from_python(said, "abc"), moving)
        words = {"lerp": RigExpr.MEANS["lerp"], "clamp": lambda x: min(max(x, 0.0), 1.0)}
        for low, high in ((1.0, 1.0), (1.0, 5.0)):
            given = {"a": 2.0, "b": low, "c": high}
            self.assertEqual(eval(said, words, given), RigExpr.value(moving, given))  # noqa: S307 -- our own text

    def test_a_word_takes_as_many_values_as_it_means(self):
        """Bug, fixed 2026-12-28: a call was held to its name alone, so one of another count
        passed the graph's own check and raised in whoever ran it."""
        for wrong in ("clamp(a)", "sin(a, 2.0)", "min(a)", "log(a, 2.0)", "select(a, 1.0)", "keyed(a * 2.0, a)"):
            with self.subTest(wrong):
                self.assertEqual(len(RigGraph.validate_expression(wrong, ["a"])), 1)
        for right in ("clamp(a, 0.0, 1.0)", "max(a, 1.0, 2.0)", "keyed(a, a)", "log(a)"):
            self.assertEqual(RigGraph.validate_expression(right, ["a"]), [])

    def test_a_half_rounds_away_from_nothing(self):
        """As each host rounds, wiring into a whole number or in a driver's ``round`` (each
        measured), never to the even one as Python's own."""
        at = (-2.5, -1.6, -0.5, -0.4, 0.4, 0.5, 1.4, 2.5)
        self.assertEqual([RigExpr.value("round(a)", {"a": a}) for a in at], [-3.0, -2.0, -1.0, 0.0, 0.0, 1.0, 1.0, 3.0])

    def test_a_floored_quotient_is_written_one_way(self):
        self.assertEqual(RigExpr.reduce("a // b"), "floor(a / b)")
        self.assertEqual(RigExpr.reduce("7.0 // 2.0"), "3.0")
        self.assertEqual(RigExpr.value("a // b", {"a": -7.0, "b": 2.0}), -4.0)

    def test_a_drivers_own_remainder_and_quotient(self):
        """Python's ``%`` takes the divisor's sign: read as what it computes, in the
        grammar's words, and a quotient floored as the floor it is."""
        self.assertEqual(RigExpr.from_python("a % b", "ab"), "a - b * floor(a / b)")
        self.assertEqual(RigExpr.from_python("a // b", "ab"), "floor(a / b)")
        for values in self.AT:
            self.assertAlmostEqual(RigExpr.value("a - b * floor(a / b)", values), values["a"] % values["b"], places=12)

    def test_a_clamp_of_one_number_is_from_nothing_to_one(self):
        self.assertEqual(RigExpr.from_python("clamp(a)", "a"), "clamp(a, 0.0, 1.0)")

    def test_the_operators_of_whole_numbers_are_arithmetic(self):
        """Bug, fixed 2026-12-24: a driver with ``~``, ``&``, ``|``, ``^`` or a shift was one
        nothing of the grammar computes, though each is sums and floors of its numbers."""
        for driver in ("~int(a)", "int(a) & 3", "6 & int(a)", "int(a) & -4", "int(a) | 5", "int(a) | -8", "int(a) ^ 9", "int(a) ^ -2", "int(a) << 2", "int(a) >> 1", "-int(a) >> 2", "~(int(a) & 5) | 2"):
            with self.subTest(driver=driver):
                said = RigExpr.from_python(driver, ["a"])
                self.assertIsNotNone(said)
                for value in range(-20, 21):
                    self.assertEqual(RigExpr.value(said, {"a": value}), eval(driver, {"a": value, "int": int}), (value, said))
        for driver in ("int(a) & int(b)", "int(a) ^ int(b)"):  # as many terms as the numbers have bits
            self.assertIsNone(RigExpr.from_python(driver, "ab"))
        self.assertIsNone(RigExpr.from_python("int(a) & 2.5", "a"))

    def test_a_word_a_host_lacks_is_restated(self):
        """A builder whose language has no ``lerp`` or ``remap`` writes what each is."""
        for grammar in ("lerp(a, b, c)", "remap(a, 1.0, 5.0, b, 20.0)", "sin(lerp(a, b, remap(c, 0.0, 1.0, a, b)))", "remap(a, b, c, 10.0, 20.0)", "remap(a, 1.0, 1.0, b, 20.0)"):
            restated = RigExpr.restated(grammar, ("lerp", "remap"))
            self.assertNotIn("lerp", restated)
            self.assertNotIn("remap", restated)
            for values in (*self.AT, {"a": 2.0, "b": 1.0, "c": 1.0}):  # the last: a range of no width
                self.assertAlmostEqual(RigExpr.value(restated, values), RigExpr.value(grammar, values), places=12)
        self.assertEqual(RigExpr.restated("lerp(a, b, c)", ()), "lerp(a, b, c)")
        self.assertNotIn("select", RigExpr.restated("remap(a, 1.0, 5.0, b, c)", ("lerp", "remap")), "ends told apart need no choice")
        self.assertEqual(RigExpr.restated("round(a)", ("round",)), "trunc(select(a < 0.0, a - 0.5, a + 0.5))")
        self.assertEqual(set(RigExpr.RESTATED), {"lerp", "remap", "round"})

    def test_a_drivers_variables_are_read_as_asked(self):
        self.assertEqual(RigExpr.to_python("a % b + a", {"a": "degrees({})"}), "fmod(degrees(a), b) + degrees(a)")


class TestSettled(unittest.TestCase):
    """What a value takes once a part of it is settled: a sum whose terms cancel, a choice
    whose test is a number."""

    def test_terms_that_cancel_leave_their_number(self):
        self.assertEqual(RigExpr.reduce("f / ((1.0 - f) + f)"), "f")
        self.assertEqual(RigExpr.reduce("(a + b) - b"), "a")
        self.assertEqual(RigExpr.reduce("(a + b * 2) - (b + a)"), "b")

    def test_a_choice_on_a_settled_test_is_its_pick(self):
        self.assertEqual(RigExpr.reduce("select(((1.0 - f) + f) > 0, f / ((1.0 - f) + f), 0)"), "f")
        self.assertEqual(RigExpr.reduce("select(0 > 1, a, b)"), "b")

    def test_a_power_of_numbers_is_its_number(self):
        self.assertEqual(RigExpr.reduce("a * 2 ** 3"), "a * 8.0")

    def test_a_value_put_for_a_variable(self):
        self.assertEqual(RigExpr.reduce(RigExpr.inlined("w1 / (w0 + w1)", {"w0": "1.0 - w1"})), "w1")
        self.assertEqual(RigExpr.inlined("a + sin(a)", {"a": "b"}), "b + sin(b)")


class TestStacked(unittest.TestCase):
    """A weighted mean of N sources as N stacked lerps: each lerp's influence from the
    weights, and the weights back from the influences."""

    @staticmethod
    def _lerped(influences, values, at):
        """Where a stack of lerps by *influences* (each evaluated at *at*) lands *values*."""
        scope = {"select": lambda c, a, b: a if c else b, **at}
        out = 0.0
        for influence, value in zip(influences, values):
            e = eval(influence, {"__builtins__": {}}, scope)
            out = out + (value - out) * e
        return out

    def test_two_driven_weights_return_as_they_were(self):
        influences = RigExpr.influences(["1.0 - f", "f"])
        self.assertEqual(influences, ["1.0", "f"])
        self.assertEqual(RigExpr.weights(influences), ["1.0 - f", "f"])

    def test_fixed_weights_are_numbers(self):
        self.assertEqual(RigExpr.influences(["1.0", "1.0", "2.0"]), ["1.0", "0.5", "0.5"])
        self.assertEqual(RigExpr.weights(["1.0", "0.5", "0.5"]), ["0.5", "0.5", "1.0"])  # their ratio

    def test_fixed_weights_come_back_as_a_person_weighs(self):
        """Bug, fixed 2026-12-24: weights of 1 and 1, as two targets are weighed, came home 0.5 and
        0.5. What a stack of lerps tells of fixed weights is their ratio alone."""
        for weights in (["1.0", "1.0"], ["1.0"] * 3, ["1.0", "0.0"], ["0.0", "1.0"], ["1.0", "0.5"], ["0.3", "0.7"], ["0.75", "1.0", "0.0"], ["0.2", "0.8"]):
            single = [repr(float(np.float32(RigExpr.value(share)))) for share in RigExpr.influences(weights)]  # as an influence is held
            self.assertEqual(RigExpr.weights(single), weights)

    def test_a_stack_that_leaves_some_of_its_own_keeps_its_numbers(self):
        self.assertEqual(RigExpr.weights(["0.5", "0.5"]), ["0.25", "0.5"])

    def test_a_running_mean_returns_its_weights(self):
        """Weights that do not sum to a number: each influence the mean so far, and its
        weights read straight off it."""
        weights = ["a", "b", "c"]
        influences = RigExpr.influences(weights)
        self.assertEqual(RigExpr.weights(influences), weights)
        for at in ({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 0.0, "b": 1.0, "c": 1.0}):
            mean = sum(at[w] * v for w, v in zip(weights, (10.0, 20.0, 40.0))) / sum(at.values())
            self.assertAlmostEqual(self._lerped(influences, (10.0, 20.0, 40.0), at), mean)

    def test_influences_a_person_drove_return_as_the_mean_they_make(self):
        """A rig made in the host with stacked lerps: the weights that land where the stack
        does, whatever drives each influence."""
        influences = ["1.0", "a", "b"]
        weights = RigExpr.weights(influences)
        at = {"a": 0.25, "b": 0.6}
        values = (10.0, 20.0, 40.0)
        held = [eval(w, {"__builtins__": {}}, dict(at)) for w in weights]
        mean = sum(h * v for h, v in zip(held, values)) / sum(held)
        self.assertAlmostEqual(self._lerped(influences, values, at), mean)


class TestKeyed(unittest.TestCase):
    """What a key curve gives at a number, a word like any other: its first argument is a
    source that is the curve."""

    CURVE = KeyCurve([CurveKey(0.0, 0.0, interpolation="linear"), CurveKey(5.0, 10.0, interpolation="linear")])

    def test_it_is_worked_out(self):
        self.assertEqual(RigExpr.value("keyed(c, a * 2) + 1", {"a": 1.0, "c": self.CURVE}), 5.0)
        self.assertEqual(RigExpr.value("keyed(c, keyed(c, a))", {"a": 1.0, "c": self.CURVE}), 4.0)

    def test_what_it_is_read_at_takes_its_unit(self):
        said = RigExpr.through("keyed(c, a) + keyed(d, b) * 0.5", {"a": (0.5, 0.0)}, (10.0, 0.0))
        self.assertEqual(RigExpr.value(said, {"a": 1.0, "b": 2.0, "c": self.CURVE, "d": self.CURVE}), 10.0 * (4.0 + 2.0))

    def test_each_is_lifted_out_once_what_is_within_it_first(self):
        expr = "keyed(d, keyed(c, a)) + keyed(c, a) * b"
        said, lifted = RigExpr.lifted(expr)
        self.assertEqual((said, lifted), ("keyed2 + keyed1 * b", {"keyed1": ["c", "a"], "keyed2": ["d", "keyed1"]}))
        self.assertEqual(RigExpr.lifted("keyed1 + keyed(c, a)")[0], "keyed1 + keyed1_")
        self.assertEqual(RigExpr.lifted("sin(a)"), ("sin(a)", {}))


class TestUndone(unittest.TestCase):
    """What single precision leaves of two numbers that undo each other is nothing."""

    def test_an_offset_and_a_factor_put_in_come_out(self):
        """Bug: a joint's rest and the size it was bound at, put into a driver on its way in and
        taken out on its way home, left 3e-7 and 0.9999999, and each came home as a node of its
        own. Fixed: 2026-12-22"""
        self.assertEqual(RigExpr.affine("(a - 6.0) + 6.00000036"), ("a", 1.0, 0.0))
        self.assertEqual(RigExpr.affine("(a * 0.6666666666666666) * 1.49999985"), ("a", 1.0, 0.0))
        self.assertEqual(RigExpr.affine("(a * -0.6666666666666666) / 0.66666673"), ("a", -1.0, 0.0))

    def test_a_number_someone_wrote_stays(self):
        self.assertEqual(RigExpr.affine("a * 0.9999999"), ("a", 0.9999999, 0.0))
        self.assertEqual(RigExpr.affine("(a + 5.0) - 4.9999"), ("a", 1.0, 5.0 - 4.9999))
        self.assertEqual(RigExpr.affine("a + 0.0000003"), ("a", 1.0, 0.0000003))


class TestScale(unittest.TestCase):
    """A long sum or a deep nesting reduces in folds that grow as it does, and text the
    grammar cannot read is no expression rather than an error."""

    @staticmethod
    def _folds(expr):
        with mock.patch.object(RigExpr, "_fold", wraps=RigExpr._fold) as fold:
            RigExpr.reduce(expr)
        return fold.call_count

    def test_a_long_sum_reduces_and_reads_again(self):
        given = " + ".join(f"a{i}" for i in range(400))
        once = RigExpr.reduce(given)
        self.assertEqual(once, given)
        self.assertEqual(RigExpr.reduce(once), once)
        self.assertEqual(RigExpr.linear(given), ({f"a{i}": 1.0 for i in range(400)}, 0.0))

    def test_each_part_is_folded_once(self):
        def nested(depth):
            expr = "x"
            for _ in range(depth):
                expr = f"sin({expr} * 0.5) * 0.5"
            return expr

        summed = lambda n: " + ".join(f"a{i} * {i + 2}" for i in range(n))  # noqa: E731
        self.assertLessEqual(self._folds(summed(100)), 2.5 * self._folds(summed(50)))
        self.assertLessEqual(self._folds(nested(12)), 2.5 * self._folds(nested(6)))

    def test_what_an_expression_says_often_is_folded_once(self):
        """Bug, fixed 2026-12-30: a turn told in one expression says the size of its axes at every place it
        needs it, in ever longer words, and each was folded again: 83,000 folds for one of 12,000 letters."""
        took, folded = [], RigExpr._folded.__func__
        for deep in (3, 6, 9):
            text = "a"
            for _ in range(deep):  # twice what the one before says
                text = f"sqrt(({text}) * b + 1.0) / (({text}) * 2.0 + c)"
            with mock.patch.object(RigExpr, "_folded", classmethod(lambda cls, node: folds.append(node) or folded(cls, node))):
                folds = []
                said = RigExpr.reduce(text)
            took.append(len(folds))
            here = {"a": 0.5, "b": 1.5, "c": 2.0}
            self.assertAlmostEqual(RigExpr.value(said, here), RigExpr.value(text, here))
        self.assertEqual(took[2] - took[1], took[1] - took[0])  # as many for each it is deeper

    def test_a_power_with_no_real_value_stays_as_written(self):
        self.assertEqual(RigExpr.reduce("(-8) ** 0.5"), "(-8.0) ** 0.5")

    def test_a_negative_base_keeps_its_parentheses(self):
        """Bug: a power of a negative number was written ``-2.0 ** a``, which reads as
        ``-(2.0 ** a)``. Fixed: 2026-12-19"""
        self.assertEqual(RigExpr.reduce("(-2) ** a"), "(-2.0) ** a")
        self.assertEqual(RigExpr.reduce("(-2) ** 2"), "4.0")

    def test_text_the_grammar_cannot_read_is_none(self):
        for text in ("a\0", " + ".join(["a"] * 3000)):
            with self.subTest(size=len(text)):
                self.assertIsNone(RigExpr.from_python(text, ["a"]))


class TestCounts(unittest.TestCase):
    """What a formula's number is by what it is made of: 1 or 0, a whole number, or any."""

    def test_each_formula_says_what_it_holds(self):
        for expr, held, counts in (
            ("a > 1", {}, "truth"),
            ("(a > 1) * 1.0", {}, "truth"),
            ("floor(a) + 1", {}, "whole"),
            ("round(a) * 2", {}, "whole"),
            ("3 if a else 4", {}, "whole"),
            ("a + 1", {}, ""),
            ("a + 1", {"a": "whole"}, "whole"),
            ("a", {"a": "truth"}, "truth"),
            ("round(a) * 0.5", {}, ""),
            ("round(a) / 2", {}, ""),
        ):
            with self.subTest(expr, held=held):
                self.assertEqual(RigExpr.counts(expr, held), counts)


class TestInUnit(unittest.TestCase):
    """What a record gives, told in another unit: a light half as strong, a weight the shader
    holds as a half of. Added: 2026-12-22"""

    def test_each_op_gives_the_number_in_the_other_unit(self):
        gives = (0.5, 0.25)
        self.assertEqual(RigExpr.in_unit("linear", {"scale": 2.0, "offset": 1.0}, gives), {"scale": 1.0, "offset": 0.75})
        self.assertEqual(RigExpr.linear(RigExpr.in_unit("expr", {"expr": "a * 2 + 1"}, gives)["expr"])[1:], RigExpr.linear("a + 0.75")[1:])
        told = {"points": [[0.0, 0.0, 0.0, 45.0], [10.0, 4.0]], "post": "linear"}
        said = RigExpr.in_unit("curve", told, gives)
        self.assertEqual([key[:2] for key in said["points"]], [[0.0, 0.25], [10.0, 2.25]])
        self.assertAlmostEqual(math.tan(math.radians(said["points"][0][3])), 0.5)
        self.assertEqual(said["post"], "linear")
        self.assertEqual(told["points"][1], [10.0, 4.0], "what was told stays")

    def test_a_curve_over_a_driver_in_another_unit(self):
        """Its keys move along the driver, its slopes over it, and one that runs the other way
        there says what it did past its last key of its first."""
        told = {"points": [[0.0, 1.0, 10.0, 45.0], [10.0, 2.0, 30.0, 0.0]], "interp": "bezier", "post": "linear"}
        said = RigExpr.over_unit(told, (-2.0, 3.0))
        for got, want in zip(said["points"], ([-17.0, 2.0, 0.0, 30.0], [3.0, 1.0, 45.0, 10.0])):
            self.assertEqual(got[:2], want[:2])
            for angle, was in zip(got[2:], want[2:]):
                self.assertAlmostEqual(math.tan(math.radians(angle)), math.tan(math.radians(was)) / -2.0)
        self.assertEqual({key: v for key, v in said.items() if key != "points"}, {"interp": "bezier", "pre": "linear"})
        self.assertEqual(RigExpr.over_unit(told, (1.0, 0.0)), told)

    def test_its_own_unit_is_as_it_was(self):
        self.assertEqual(RigExpr.in_unit("set", {"any": 1}, (1.0, 0.0)), {"any": 1})
        with self.assertRaises(ValueError):
            RigExpr.in_unit("set", {"any": 1}, (2.0, 0.0))


class TestMean(unittest.TestCase):
    """What a host that takes the mean of all it weighs is told one that adds each as it is
    given, and back: the weights of a constraint over many bones, and those of a matrix sum.
    Added: 2026-12-23"""

    CASES = {
        "a switch": ["n == 1", "n == 2", "n == 3"],
        "still": ["0.3", "0.6", "0"],
        "a fade": ["1 - t", "t"],
        "any two": ["u", "v * 0.5"],
        "a switch and a number": ["n == 1", "0.5"],
        "one": ["t"],
        "none": ["0", "0"],
    }

    def test_the_sum_by_it_is_the_mean_and_the_rest_what_is_left_of_none(self):
        for name, weights in self.CASES.items():
            by, rest = RigExpr.mean_by(weights)
            self.assertTrue(RigExpr.is_mean(weights, by, rest), name)
            for n, t, u, v in ((0, 0.0, 0.0, 0.0), (1, 0.25, 0.0, 1.0), (2, 1.0, 0.7, 0.4), (3, 0.5, 1.0, 0.0), (7, 0.9, 0.2, 0.2)):
                held = {"n": n, "t": t, "u": u, "v": v}
                total = sum(RigExpr.value(weight, held) for weight in weights)
                with self.subTest(name, **held):
                    self.assertAlmostEqual(total * RigExpr.value(by, held), float(total > 0.0))
                    self.assertAlmostEqual(RigExpr.value(rest, held), float(not total))

    def test_weights_that_are_one_already_are_added_as_they_are(self):
        self.assertEqual(RigExpr.mean_by(["1 - t", "t"]), ("1.0", "0.0"))
        self.assertEqual(RigExpr.mean_by(["n == 1", "n == 2"])[0], "1.0")

    def test_what_a_person_made_otherwise_is_told_by_what_it_gives(self):
        for name, weights, by, rest in (
            ("halves of a dial", ["select(a > 0.5, 1.0, 0.0)", "select(a > 0.5, 0.0, 1.0)"], "1.0", "0.0"),
            ("a dial of ten", ["1 - a * 0.1", "a * 0.1"], "1.0", "0.0"),
            ("a dial of ten, divided after", ["10 - a", "a"], "0.1", "0.0"),
            ("tests a host words another way", ["select(a == 1, 1, 0)", "select(a == 2, 1, 0)"], "1.0", "select(a == 1, 0, select(a == 2, 0, 1))"),
        ):
            with self.subTest(name):
                self.assertTrue(RigExpr.is_mean(weights, by, rest))

    def test_a_number_a_host_keeps_from_none_to_all_goes_past_that_or_does_not(self):
        """One app holds an influence and a weight to 0..1 itself and another nothing: what a driver
        gives one past that stood otherwise in the second. Added: 2026-12-24"""
        for expr, ranges, past in (
            ("t * 2", {"t": (0.0, 1.0)}, True),
            ("t * 2", {"t": (0.0, 0.5)}, False),
            ("1 - t", {"t": (0.0, 1.0)}, False),
            ("1 - t", {}, True),
            ("t * 3 - 1", {"t": (0.4, 0.6)}, False),
            ("clamp(t * 2, 0, 1)", {}, False),
            ("select(n == 2, 1, 0)", {}, False),
            ("select(u + v > 0, v / (u + v), 0)", {}, False),  # a part of a whole, none of it below none
            ("select(u + v > 0, v / (u + v), 0)", {"u": (-1.0, 1.0)}, True),
        ):
            with self.subTest(expr, ranges=ranges):
                self.assertEqual(RigExpr.leaves(expr, ranges), past)

    def test_a_clamp_a_host_makes_by_itself_is_none_of_the_expression(self):
        self.assertEqual(RigExpr.unheld("clamp(t * 2.0 - 0.4, 0.0, 1.0)"), "t * 2.0 - 0.4")
        for expr in ("clamp(t, 0.0, 2.0)", "clamp(t, 0.0, 1.0) * 0.5", "t"):
            self.assertEqual(RigExpr.reduce(RigExpr.unheld(expr)), RigExpr.reduce(expr))

    def test_what_a_host_holds_between_two_ends_is_said_so(self):
        """Added: 2026-12-30, for a property a driver takes past its ends, one of which may be none."""
        none = float("inf")
        for low, high, held in ((0.0, 1.0, "clamp(t, 0.0, 1.0)"), (0, none, "max(t, 0.0)"), (-none, 3, "min(t, 3.0)"), (-none, none, "t")):
            self.assertEqual(RigExpr.held("t", low, high), held)
        for low, high, same in ((0.0, 1.0, True), (-1.0, none, True), (0.5, 1.0, False)):
            self.assertEqual(RigExpr.held("clamp(t, 0.0, 1.0)", low, high) == "clamp(t, 0.0, 1.0)", same)

    def test_a_piece_one_side_works_out_is_split_off_where_the_whole_works_it_out_anyway(self):
        said = "sqrt(a + b) * c + (sqrt(a + b) * 2.0 + sin(c) * 3.0 if d > 0.0 else 0.0)"
        text, parts = RigExpr.parted(said, 40)
        self.assertLessEqual(max(map(len, (text, *parts.values()))), 40)
        for name, piece in reversed(parts.items()):
            text = RigExpr.inlined(text, {name: f"({piece})"})
        self.assertEqual(ast.dump(ast.parse(text)), ast.dump(ast.parse(said)))
        with self.assertRaises(RigRefusal):  # it would fail where nothing asks for it
            RigExpr.parted("d + (sqrt(a + b) * 2.0 + sqrt(b + c) * 3.0 if d > 0.0 else 0.0)", 40)

    def test_a_part_that_says_a_form_is_said_by_its_name(self):
        """However it is spelled; a word that only looks like one is left."""
        for text, said in (
            ("2*min( a , b )+a", "2 * a + a"),
            ("min(a, b)", "a"),
            ("min(a, c) + ab", "min(a, c) + ab"),
            ("no expression(", "no expression("),
        ):
            self.assertEqual(RigExpr.swapped(text, "min(a, b)", "a"), said)

    def test_the_one_size_three_make_is_told_in_their_unit_once(self):
        """Three sizes read in one unit give the one they make in it, which is still known for that; three
        read in units of their own are worked out as any math."""
        said = RigExpr.mean_size("a", "b", "c")
        for expr in (f"{said} * 0.5 + 0.1", f"abs({said})"):
            with self.subTest(expr=expr):
                same = RigExpr.through(expr, dict.fromkeys("abc", (100.0, 0.0)), (100.0, 0.0))
                self.assertEqual((RigExpr.mean_sizes(expr), RigExpr.mean_sizes(same)), ([("a", "b", "c")], [("a", "b", "c")]))
                apart = RigExpr.through(expr, {"a": (100.0, 0.0), "b": (2.0, 0.0), "c": (1.0, 0.5)}, (100.0, 0.0))
                self.assertEqual(RigExpr.mean_sizes(apart), [])
                for sizes in ((1.0, 2.0, 4.0), (-1.0, 0.5, 2.0), (0.0, 1.0, 1.0)):
                    told = 100.0 * RigExpr.value(expr, dict(zip("abc", sizes)))
                    self.assertAlmostEqual(RigExpr.value(same, {name: 100.0 * size for name, size in zip("abc", sizes)}), told, 6)
                    self.assertAlmostEqual(RigExpr.value(apart, {"a": 100.0 * sizes[0], "b": 2.0 * sizes[1], "c": sizes[2] + 0.5}), told, 6)

    def test_what_leaves_some_or_goes_over_is_none(self):
        for weights, by, rest in (
            (["0.5", "0.6"], "1.0", "0.0"),
            (["t"], "1.0", "0.0"),
            (["t"], "1.0", "1.0 - t"),
            (["t", "-t"], "1.0", "1.0"),
            (["t", "0.5"], "1.0", "0.5 - t"),
            (["select(a == 1, 1, 0)", "select(a == 2, 1, 0)"], "1.0", "select(a > 2, 1, 0)"),
            (["u", "v"], "1.0 / (u + v)", "0.0"),
        ):
            with self.subTest(weights):
                self.assertFalse(RigExpr.is_mean(weights, by, rest))


if __name__ == "__main__":
    unittest.main()

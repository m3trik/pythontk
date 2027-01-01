# !/usr/bin/python
# coding=utf-8
"""The rig graph's ``program`` form (``RigProgram``): its grammar's check and its
reference run, which each app's build of a program is measured against."""

import ast
import copy
import itertools
import json
import math
import os
import pickle
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from pythontk import MaMatrix
from pythontk.core_utils.engines.rig_graph.rig_program import RigProgram, Vec
from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify


class RigProgramTest(unittest.TestCase):
    def test_a_program_runs_its_statements(self):
        text = "\n".join(
            (
                "s: float = 0.0",
                "i: int = 0",
                "while i < 10:",
                "    i = i + 1",
                "    if i == 2:",
                "        continue",
                "    if i > 4:",
                "        break",
                "    s = s + i",
                "a: Vec = Vec(1, 0, 0)",
                "b: Vec = Vec(0, 2, 0)",
                "c: Vec = a ^ b",
                "n: int = 2.9",
                "v: Vec = 3",
                "O[0] = s",
                "O[1] = c.z",
                "O[2] = a * Vec(4, 5, 6)",
                "O[3] = -7 / 2",
                "O[4] = -7 % 3",
                "O[5] = n",
                "O[6] = v.y",
                "O[7] = I[0] if I[0] > 0 else -I[0]",
            )
        )
        self.assertEqual(RigProgram.validate(text), [])
        self.assertEqual(
            RigProgram.run(text, {0: -1.5}),
            {0: 8.0, 1: 2.0, 2: 4.0, 3: -3.0, 4: -1.0, 5: 2.0, 6: 3.0, 7: 1.5},
            "a loop's break and continue, a vector's cross and dot product, an int's division "
            "toward zero, a remainder that keeps its sign, and a set that converts to its local's type",
        )

    #: A grid of two axes: rows by x (0, 1, 3), columns by y (0, 2).
    GRID = {"axes": [[0.0, 1.0, 3.0], [0.0, 2.0]], "values": [[0.0, 2.0], [1.0, 5.0], [7.0, 9.0]]}

    def test_a_table_is_read_straight_between_its_points_and_held_at_its_edges(self):
        """2026-12-20: a measured curve a program needs (HumanIK's give near full reach)
        rides the record as a table, read by ``lookup(k, ...)``: multilinear over table k,
        each axis held at its first and last points."""
        read = lambda x, y: RigProgram.run("O[0] = lookup(0, I[0], I[1])", {0: x, 1: y}, tables=[self.GRID])[0]  # noqa: E731
        self.assertEqual(read(1.0, 2.0), 5.0)
        self.assertAlmostEqual(read(0.5, 1.0), 0.25 * (0.0 + 2.0 + 1.0 + 5.0))
        self.assertAlmostEqual(read(2.0, 0.0), 4.0)
        self.assertEqual(read(-1.0, 9.0), 2.0)  # held at x 0 and y 2
        self.assertEqual(read(4.0, -3.0), 7.0)
        self.assertEqual(RigProgram.lookup(self.GRID, 2.0, 1.0), read(2.0, 1.0))

    def test_a_table_read_is_stated_in_the_words_every_builder_has(self):
        """A builder with no table of its own builds a read as the expression
        :meth:`RigProgram.lookup_expression` states: the table's values weighted by
        ``linstep`` ramps, equal to :meth:`RigProgram.lookup` everywhere, edges included."""
        import random

        rng = random.Random(7)
        table = {"axes": [[0.0, 0.5, 2.0], [1.0], [-1.0, 0.0, 1.0, 3.0]],
                 "values": [[[rng.uniform(-2, 2) for _ in range(4)]] for _ in range(3)]}  # fmt: skip
        table["values"][1][0][2] = 0.0  # a value of none is no term
        said = RigProgram.lookup_expression(table, ["x", "y", "z"])
        program = f"x: float = I[0]\ny: float = I[1]\nz: float = I[2]\nO[0] = {said}"
        self.assertEqual(RigProgram.validate(program), [])
        for _ in range(200):
            at = [rng.uniform(-1.0, 3.0), rng.uniform(0.0, 2.0), rng.uniform(-2.0, 4.0)]
            got = RigProgram.run(program, dict(enumerate(at)))[0]
            self.assertAlmostEqual(got, RigProgram.lookup(table, *at), places=9)
        for at in ([0.5, 1.0, 1.0], [-5.0, 9.0, 9.0], [2.0, 1.0, -1.0]):
            self.assertAlmostEqual(RigProgram.run(program, dict(enumerate(at)))[0], RigProgram.lookup(table, *at), places=12)
        self.assertEqual(RigProgram.lookup_expression({"axes": [[0.0, 1.0]], "values": [0.0, 0.0]}, ["x"]), "0.0")

    def test_a_table_is_stated_in_fewer_parts_than_it_has_values(self):
        """Three values weighted at once are one dot product: a builder makes a node, or a
        term, of each part, and HumanIK's measured curve holds 740 values."""
        points = {"axes": [[float(i) for i in range(20)], [float(j) for j in range(37)]], "values": [[1.0 + i * 0.7 - j * 0.3 for j in range(37)] for i in range(20)]}
        series = {"domain": [[0.0, 2.0], [-1.0, 1.0]], "terms": [[1.0 / (1 + i + j) for j in range(15)] for i in range(7)]}
        for table, many, at in ((points, 740, (7.3, 21.8)), (series, 105, (0.4, 0.3))):
            with self.subTest(values=many):
                said = RigProgram.lookup_expression(table, ["x", "y"])
                parts = list(ast.walk(ast.parse(said)))
                weighed = [node for node in parts if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult))]
                weighed += [node for node in parts if isinstance(node, ast.Call) and node.func.id == "dot"]
                self.assertLess(len({ast.dump(node) for node in weighed}), many)
                got = RigProgram.run(f"x: float = I[0]\ny: float = I[1]\nO[0] = {said}", {0: at[0], 1: at[1]})[0]
                self.assertAlmostEqual(got, RigProgram.lookup(table, *at), places=9)

    def test_a_series_is_read_as_its_chebyshev_sum_and_stated_so(self):
        """2026-12-20 (humanik_design.md 2 d): a measured surface too smooth for points to
        hold small (HumanIK's hips reaching part way) rides as a series ``{"domain",
        "terms"}``: ``sum c[i][j] T_i(u) T_j(v)``, each axis mapped onto -1..1 over its
        domain and held at its ends; a read of it equals the sum, its slice at an axis the
        read with that axis held, and the expression a builder writes the read
        (:meth:`RigProgram.lookup_expression`), edges included."""
        import random

        rng = random.Random(5)
        terms = [[rng.uniform(-1, 1) for _ in range(4)] for _ in range(3)]
        table = {"domain": [[0.0, 2.0], [-1.0, 3.0]], "terms": terms}

        def summed(x, y):
            u, v = (min(1.0, max(-1.0, (2.0 * a - (lo + hi)) / (hi - lo))) for a, (lo, hi) in zip((x, y), table["domain"]))
            return sum(terms[i][j] * math.cos(i * math.acos(u)) * math.cos(j * math.acos(v)) for i in range(3) for j in range(4))

        said = RigProgram.lookup_expression(table, ["x", "y"])
        program = f"x: float = I[0]\ny: float = I[1]\nO[0] = {said}\nO[1] = lookup(0, x, y)"
        self.assertEqual(RigProgram.validate(program, [table]), [])
        for at in [(rng.uniform(-0.5, 2.5), rng.uniform(-2.0, 4.0)) for _ in range(100)] + [(0.0, -1.0), (2.0, 3.0), (5.0, -9.0)]:
            with self.subTest(at=at):
                self.assertAlmostEqual(RigProgram.lookup(table, *at), summed(*at), places=12)
                got = RigProgram.run(program, dict(enumerate(at)), tables=[table])
                self.assertAlmostEqual(got[0], summed(*at), places=9)
                self.assertAlmostEqual(got[1], summed(*at), places=12)
                self.assertAlmostEqual(RigProgram.lookup(RigProgram.sliced(table, {0: at[0]}), at[1]), summed(*at), places=12)
                self.assertAlmostEqual(RigProgram.lookup(RigProgram.sliced(table, {1: at[1]}), at[0]), summed(*at), places=12)
        with self.assertRaises(ValueError):
            RigProgram.sliced(table, {0: 1.0, 1: 1.0})  # every axis: no table left

    def test_a_table_is_named_by_a_whole_number_written_out(self):
        for text in ("k: int = 0\nO[0] = lookup(k, I[0], I[1])", "O[0] = lookup(0.5, I[0], I[1])", "O[0] = lookup(-1, I[0])", "O[0] = lookup(0)"):
            with self.subTest(text=text):
                self.assertTrue(RigProgram.validate(text))
        self.assertEqual(RigProgram.validate("O[0] = lookup(0, I[0], I[1])"), [])
        self.assertEqual(RigProgram.validate("O[0] = lookup(0, I[0], I[1])", tables=[self.GRID]), [])
        self.assertTrue(RigProgram.validate("O[0] = lookup(1, I[0], I[1])", tables=[self.GRID]))
        self.assertTrue(RigProgram.validate("O[0] = lookup(0, I[0])", tables=[self.GRID]))
        self.assertIsNone(RigProgram.run("O[0] = lookup(0, I[0], I[1])", {0: 1.0, 1: 1.0}))  # no table given

    def test_a_loop_without_end_is_no_run(self):
        self.assertIsNone(RigProgram.run("a: int = 0\nwhile 1 < 2:\n    a = a + 1\nO[0] = a", {}, turns=100))

    def test_what_is_no_program_is_refused(self):
        for text in (
            "import os",
            "O[0] = __import__('os')",
            "x = 1",
            "x: str = 1",
            "a: float = I[0].real",
            "O[0] = 'a'",
            "O[0] = open(1)",
            "for i in I:\n    pass",
            "def f():\n    pass",
            "k: int = 0\nO[k] = 1",
            "O[0] = (lambda: 1)()",
            "O[0] = [1][0]",
            "O[0] = True",
        ):
            with self.subTest(text=text):
                self.assertTrue(RigProgram.validate(text), f"{text!r} is no program")

    def test_each_type_declares_a_local(self):
        """A local of every type the form lists is a program; its type is no name it reads."""
        for kind, value in (("float", "1.0"), ("int", "1"), ("Vec", "Vec(1.0)"), ("bool", "I[0] > 0")):
            with self.subTest(kind=kind):
                text = f"x: {kind} = {value}\nO[0] = 1.0 if x else 0.0"
                self.assertEqual(RigProgram.validate(text), [])
        self.assertTrue(RigProgram.validate("O[0] = 1.0 if bool else 0.0"), "a type read as a value is no program")

    def test_a_local_cannot_reach_the_run_s_own_names(self):
        text = "_turn: int = 3\nwhile _turn > 0:\n    _turn = _turn - 1\n_as_float: float = 2.0\nO[0] = _turn + _as_float"
        self.assertEqual(RigProgram.run(text, {}), {0: 2.0})

    def test_each_defined_word_is_stated_over_the_others(self):
        for word, (params, expression) in RigProgram.DEFINED.items():
            with self.subTest(word):
                tree = ast.parse(expression, mode="eval")
                names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
                called = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call)}
                self.assertLessEqual(names - called, set(params))
                self.assertLessEqual(called, set(RigProgram.CALLS))
                self.assertNotIn(word, self._reached(word))

    @staticmethod
    def _reached(word, seen=None):
        """The defined words *word* reaches through its definition."""
        seen = set() if seen is None else seen
        for node in ast.walk(ast.parse(RigProgram.DEFINED[word][1], mode="eval")):
            if isinstance(node, ast.Call) and node.func.id in RigProgram.DEFINED and node.func.id not in seen:
                seen.add(node.func.id)
                RigProgramTest._reached(node.func.id, seen)
        return seen

    def test_a_defined_word_means_what_its_name_says(self):
        value = RigProgram.value
        for x in (-7.5, -1.0, -0.25, 0.0, 0.3, 2.0, 41.0):
            with self.subTest(x=x):
                self.assertEqual(value("radians(a)", {"a": x}), math.radians(x))
                self.assertEqual(value("degrees(a)", {"a": x}), math.degrees(x))
                self.assertEqual(value("trunc(a)", {"a": x}), float(math.trunc(x)))
                self.assertEqual(value("sign(a)", {"a": x}), float((x > 0) - (x < 0)))
                self.assertEqual(value("min(a, b)", {"a": x, "b": 0.3}), min(x, 0.3))
                self.assertEqual(value("max(a, b)", {"a": x, "b": 0.3}), max(x, 0.3))
                self.assertEqual(value("clamp(a, -1.0, 1.0)", {"a": x}), min(max(x, -1.0), 1.0))
                self.assertEqual(value("fmod(a, b)", {"a": x, "b": 0.7}), math.fmod(x, 0.7))
                self.assertAlmostEqual(value("hypot(a, b)", {"a": x, "b": 3.0}), math.hypot(x, 3.0), places=12)
                if x > 0:
                    self.assertEqual(value("log(a)", {"a": x}), math.log(x))
                    self.assertEqual(value("log10(a)", {"a": x}), math.log10(x))
        turned = value("rot(v, axis, turn)", {"v": Vec(1, 0, 0), "axis": Vec(0, 0, 4), "turn": math.pi / 2})
        self.assertEqual([round(part, 12) for part in turned], [0.0, 1.0, 0.0])
        self.assertAlmostEqual(value("angle(a, b)", {"a": Vec(2, 0, 0), "b": Vec(0, 0, 3)}), math.pi / 2, places=12)
        self.assertEqual(value("unit(v)", {"v": Vec(0, 0, 0)}), Vec(0, 0, 0))
        self.assertIsNone(value("a < b", {"a": Vec(0, 0, 1), "b": Vec(0, 1, 0)}))

    def test_one_expression_s_reference_value(self):
        self.assertEqual(RigProgram.value("a / b", {"a": 7, "b": 2}), 3)
        self.assertEqual(RigProgram.value("a / b", {"a": 7.0, "b": 2}), 3.5)
        self.assertIs(RigProgram.value("a and b", {"a": 2.0, "b": 3.0}), True)
        self.assertEqual(RigProgram.value("a ^ b", {"a": Vec(1, 0, 0), "b": Vec(0, 1, 0)}), Vec(0, 0, 1))
        self.assertIsNone(RigProgram.value("asin(a)", {"a": 2.0}))
        self.assertIsNone(RigProgram.value("a / b", {"a": 1.0, "b": 0.0}))


    def test_the_articulated_solver_runs_as_its_source_evaluates_it(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "articulated_solver.json")
        with open(path, encoding="utf-8") as file:
            solver = json.load(file)
        for case in solver["cases"]:
            with self.subTest(frame=case["frame"]):
                got = RigProgram.run(solver["program"], {int(k): v for k, v in case["inputs"].items()}, case["frame"], case["time"])
                self.assertEqual({str(k): v for k, v in got.items()}, case["want"])

class TurnedTest(unittest.TestCase):
    """2026-12-20: a joint whose bone rests turned from its zero (a HumanIK finger resting
    straight on its 2 degree orient) is driven from that rest: each turn a program writes
    whole is restated through a fixed turn, in the program's own words."""

    @staticmethod
    def rotation(angles, order):
        from pythontk.file_utils.ma_file.ma_math import MaMatrix

        return MaMatrix.rotation([math.radians(a) for a in angles], order)

    def test_each_turn_a_program_writes_whole_is_restated_through_a_fixed_turn(self):
        from pythontk.file_utils.ma_file.ma_math import MaMatrix

        text = "\n".join(("f1: float = I[0] * 2.0", "O[0] = I[1]", "if I[0] > 0.0:", "    O[1] = f1", "else:", "    O[1] = 0.0", "O[2] = -I[1]", "O[3] = I[0]"))
        after = self.rotation((0.0, -2.0, 0.0), 0)
        for order in range(6):
            turned = RigProgram.turned(text, [((0, 1, 2), order, after)])
            self.assertEqual(RigProgram.validate(turned), [])
            for given in ({0: 10.0, 1: 35.0}, {0: -5.0, 1: -120.0}, {0: 0.0, 1: 0.0}):
                with self.subTest(order=order, given=given):
                    was, now = RigProgram.run(text, given), RigProgram.run(turned, given)
                    want = MaMatrix.mul(self.rotation([was[k] for k in (0, 1, 2)], order), after)
                    got = self.rotation([now[k] for k in (0, 1, 2)], order)
                    self.assertLess(RigVerify.worst(abs(a - b) for a, b in zip(want, got)), 1e-9)
                    self.assertEqual(now[3], was[3])

    def test_a_program_that_ends_early_is_turned_where_it_ends(self):
        """2026-12-21: the turn was written after the last line alone, so a run a ``return``
        ended before it gave no turn at all."""
        from pythontk.file_utils.ma_file.ma_math import MaMatrix

        after = self.rotation((0.0, -2.0, 0.0), 0)
        for text in (
            "O[0] = I[0]\nO[1] = 0.0\nO[2] = 5.0\nif I[0] > 0.0:\n    O[2] = 9.0\n    return\nO[1] = 7.0",
            "O[0] = I[0]\nO[1] = 0.0\nO[2] = 5.0\nif I[0] > 0.0: return\nO[1] = 7.0",
            "O[0] = I[0]\nO[1] = 0.0\nO[2] = 5.0\nreturn",
        ):
            turned = RigProgram.turned(text, [((0, 1, 2), 0, after)])
            self.assertEqual(RigProgram.validate(turned), [])
            for given in ({0: 10.0}, {0: -5.0}):
                with self.subTest(text=text, given=given):
                    was, now = RigProgram.run(text, given), RigProgram.run(turned, given)
                    want = MaMatrix.mul(self.rotation([was[k] for k in (0, 1, 2)], 0), after)
                    got = self.rotation([now[k] for k in (0, 1, 2)], 0)
                    self.assertLess(RigVerify.worst(abs(a - b) for a, b in zip(want, got)), 1e-9)

    def test_outputs_set_on_one_line_are_all_turned(self):
        """Bug, fixed 2026-12-28: an output was found at the start of a line alone, so one set
        after another there, or behind its test, was lost."""
        from pythontk.file_utils.ma_file.ma_math import MaMatrix

        after = self.rotation((0.0, -90.0, 0.0), 0)
        for text in ("O[0] = I[0]; O[1] = I[1]; O[2] = 0.0", "O[1] = I[1]\nO[2] = 0.0\nif I[0] > 0.0: O[0] = I[0]"):
            with self.subTest(text):
                was, now = RigProgram.run(text, {0: 20.0, 1: 40.0}), RigProgram.run(RigProgram.turned(text, [((0, 1, 2), 0, after)]), {0: 20.0, 1: 40.0})
                want = MaMatrix.mul(self.rotation([was[k] for k in (0, 1, 2)], 0), after)
                self.assertLess(RigVerify.worst(abs(a - b) for a, b in zip(want, self.rotation([now[k] for k in (0, 1, 2)], 0))), 1e-9)

    def test_a_program_left_unturned_is_the_same_text(self):
        text = "O[0] = I[0]"
        self.assertEqual(RigProgram.turned(text, []), text)


class PicksTest(unittest.TestCase):
    """A turn has more than one spelling, and a host's is told by its rule (``wrapped``, of
    angles, is held to measured turns in ``test_ma_measured``)."""

    def test_near_is_told_on_past_a_round_where_the_node_s_own_angle_is(self):
        run = lambda *given: RigProgram.run(RigProgram.PICKS["r", "near"], dict(enumerate(given))).values()  # noqa: E731
        for out, want in zip(run(10.0, 20.0, -30.0, 370.0, 20.0, 325.0), (370.0, 20.0, 330.0)):
            self.assertAlmostEqual(out, want)

    def test_a_quaternion_wrapped_has_no_negative_w(self):
        given = {0: 0.1, 1: -0.2, 2: 0.3, 3: -0.9}
        self.assertEqual(RigProgram.run(RigProgram.PICKS["q", "wrapped"], given), {0: -0.1, 1: 0.2, 2: -0.3, 3: 0.9})

    def test_a_program_reads_a_file_s_own_units(self):
        """An input a file holds as twice the number less one is read back out of that."""
        text = RigProgram.in_units("O[0] = I[0] + I[1]", {"I0": (2.0, -1.0)})
        self.assertEqual(RigProgram.run(text, {0: 5.0, 1: 10.0}), {0: 13.0})

    def test_whole_numbers_are_worked_out_before_a_unit_is_taken_in(self):
        """Bug, fixed 2026-12-28: a factor of whole numbers was taken into the unit as a float's
        (``7 / 2`` as 3.5, which a program works out as 3)."""
        for text in ("O[0] = I[0] * (7 / 2)", "O[0] = I[0] + 1 / 2", "O[0] = I[0] * (-7 / 2) - 7 % 4", "O[0] = (I[0] - 5 / 3 * 2) * 2.5", "k: int = 7\nO[0] = I[0] * (k / 2)"):
            with self.subTest(text):
                was, now = RigProgram.run(text, {0: 3.0}), RigProgram.run(RigProgram.in_units(text, {"I0": (100.0, 2.0)}), {0: 302.0})
                self.assertAlmostEqual(now[0], was[0])

    def test_a_unit_that_undoes_a_number_of_the_program_s_leaves_none(self):
        """Bug, fixed 2026-12-24: an expression with a loop came home with its units' factors
        written in, one more each lap."""
        self.assertEqual(RigProgram.in_units("O[0] = I[0] * 100.0 + I[1]", {"I0": (100.0, 0.0), "I1": (100.0, 0.0)}), "O[0] = I[0] + I[1] / 100.0")


class RestatedTest(unittest.TestCase):
    """A primitive stated over the others, for a builder whose host has no like of it."""

    def test_each_is_a_primitive_stated_over_other_words(self):
        for word, (params, expression) in RigProgram.RESTATED.items():
            with self.subTest(word=word):
                self.assertIn(word, RigProgram.PRIMITIVES)
                called = {part.func.id for part in ast.walk(ast.parse(expression, mode="eval")) if isinstance(part, ast.Call)}
                self.assertNotIn(word, called)
                self.assertEqual(RigProgram.kind(expression, dict.fromkeys(params, "float")), RigProgram.kind(f"{word}({', '.join(params)})", dict.fromkeys(params, "float")))

    def test_each_equals_its_word_to_a_floats_last_places(self):
        samples = (0.25, 0.9, 1.0, 2.0, 3.5, 10.0, 1234.5)
        for word, (params, expression) in RigProgram.RESTATED.items():
            for values in itertools.product(samples, repeat=len(params)):
                if len(values) == 2 and values[1] == 1.0:
                    continue  # no logarithm to the base one
                held = dict(zip(params, values))
                want = RigProgram.value(f"{word}({', '.join(params)})", held)
                got = RigProgram.value(expression, held)
                self.assertTrue(math.isclose(want, got, rel_tol=1e-12, abs_tol=1e-12), (word, values, want, got))


class StaticTypeTest(unittest.TestCase):
    """Each value's type is its text's, settled before anything runs and as MEL settles
    it, so the run, the MEL written and a node tree give the same numbers."""

    def test_a_division_s_form_is_its_operands_types(self):
        """An int divides an int toward zero and ``%`` of two keeps the dividend's sign;
        anything with a float divides as floats. An input is a float, ``clamp`` and
        ``fmod`` give floats, a choice of an int and a float is a float."""
        for text, want in (
            ("O[0] = min(3, 4.5) / 2", 1.5),
            ("O[0] = min(4.5, 3) / 2", 1.5),
            ("O[0] = max(3, 1.5) / 2", 1.5),
            ("O[0] = clamp(0, 10, 7) / 2", 3.5),
            ("O[0] = (3 if I[0] > 0 else 2.5) / 2", 1.5),
            ("O[0] = 7 % 3 / 2", 0.0),
            ("a: int = 7 % 3\nO[0] = a / 2", 0.0),
            ("O[0] = I[0] / 2", 3.5),
            ("O[0] = -7 / 2", -3.0),
            ("O[0] = -7 % 3", -1.0),
            ("O[0] = -7.5 % 2", -1.5),
            ("O[0] = fmod(7, 2) / 2", 0.5),
        ):
            with self.subTest(text=text):
                self.assertEqual(RigProgram.run(text, {0: 7}), {0: want})

    def test_an_int_stays_an_int_and_a_float_a_float(self):
        value = RigProgram.value
        self.assertIs(type(value("a % b", {"a": 7, "b": 3})), int)
        self.assertEqual(value("a % b", {"a": -7, "b": 3}), -1)
        self.assertEqual(value("a / b", {"a": -7, "b": 2}), -3)
        self.assertEqual(value("a / b", {"a": 2147483647, "b": 1}), 2147483647)
        self.assertIs(type(value("abs(a)", {"a": -3})), int)
        self.assertIs(type(value("min(a, b)", {"a": 3, "b": 4.5})), float)
        self.assertIs(type(value("clamp(a, b, c)", {"a": 3, "b": 0, "c": 10})), float)
        self.assertIs(type(value("+a", {"a": True})), int)

    def test_a_type_is_asked_of_the_text(self):
        """What a writer or a node builder asks rather than states again."""
        for expression, kinds, want in (
            ("a / b", {"a": "int", "b": "int"}, "int"),
            ("a / b", {"a": "int", "b": "float"}, "float"),
            ("a % b", {"a": "int", "b": "int"}, "int"),
            ("I[0] / 2", {}, "float"),
            ("frame", {}, "float"),
            ("min(a, b)", {"a": "int", "b": "float"}, "float"),
            ("clamp(a, a, a)", {"a": "int"}, "float"),
            ("a * b", {"a": "Vec", "b": "Vec"}, "float"),
            ("a ^ b", {"a": "Vec", "b": "float"}, "Vec"),
            ("a.x", {"a": "Vec"}, "float"),
            ("a < b", {"a": "int", "b": "float"}, "bool"),
            ("-a", {"a": "bool"}, "int"),
            ("a ^ b", {"a": "int", "b": "int"}, None),
            ("a < b", {"a": "Vec", "b": "Vec"}, None),
            ("a.x", {"a": "float"}, None),
            ("sin(a, b)", {"a": "float", "b": "float"}, None),
        ):
            with self.subTest(expression=expression, kinds=kinds):
                self.assertEqual(RigProgram.kind(expression, kinds), want)

    def test_the_run_gives_each_value_its_stated_type(self):
        """Every operator and word on every type its holes may hold: where the run gives a
        value it is of the type the text states, and where the text states none, none."""
        samples = {"float": (-2.5, 0.5), "int": (-7, 3), "bool": (True,), "Vec": (Vec(0.5, -2, 3),), "Rot": (RigProgram.Rot(1, 2, -3, 0.5),)}
        named = {bool: "bool", int: "int", float: "float", Vec: "Vec", RigProgram.Rot: "Rot"}
        shapes = ["a.x", "-a", "+a", "not a", "a and b", "b if a else c"]
        shapes += [f"a {sign} b" for sign in ("+", "-", "*", "/", "%", "^", "<", "<=", "==", "!=")]
        shapes += [f"{word}({', '.join('abc'[:n])})" for word in RigProgram.CALLS for n in (1, 2, 3)]
        for shape in shapes:
            holes = sorted({n.id for n in ast.walk(ast.parse(shape, mode="eval")) if isinstance(n, ast.Name) and n.id in ("a", "b", "c")})
            for kinds in itertools.product(samples, repeat=len(holes)):
                want = RigProgram.kind(shape, dict(zip(holes, kinds)))
                for values in itertools.product(*(samples[k] for k in kinds)):
                    got = RigProgram.value(shape, dict(zip(holes, values)))
                    if want is None or got is not None:
                        with self.subTest(shape=shape, values=values):
                            self.assertEqual(None if got is None else named[type(got)], want)

    def test_a_logarithm_is_exact(self):
        for k in range(-12, 23):
            x = 10.0**k
            with self.subTest(x=x):
                self.assertEqual(RigProgram.value("log10(a)", {"a": x}), math.log10(x))
                self.assertEqual(RigProgram.value("log(a)", {"a": x}), math.log(x))

    def test_an_int_is_a_32_bit_one(self):
        """An int wraps as MEL's and a node tree's do, so no loop grows one without end."""
        text = "x: int = 3\ni: int = 0\nwhile i < 24:\n    x = x * x\n    i = i + 1\nO[0] = x\nO[1] = 2147483647 + 1\nO[2] = -2147483648 - 1"
        wrapped = pow(3, 1 << 24, 1 << 32)
        wrapped -= (1 << 32) if wrapped >= 1 << 31 else 0
        self.assertEqual(RigProgram.run(text, {}), {0: float(wrapped), 1: -2147483648.0, 2: 2147483647.0})


class CheckTest(unittest.TestCase):
    """What the run or a builder cannot take is refused by the check, which says why
    rather than raising."""

    def test_what_the_run_or_a_builder_cannot_take_is_refused(self):
        for text in (
            "break",
            "O[0] = 1\ncontinue",
            "x: float = y\ny: float = 1.0",
            "if I[0] > 0:\n    x: float = 1.0\nO[0] = x",
            "x: int = 1\nx: Vec = Vec(1)",
            "x: float = 1.0\nO[0] = x.y",
            "O[0] = sin(1, 2)",
            "v: Vec = Vec(1, 2)",
            "x: float = sin",
            "O[0] = 3 ^ 5",
            "O[1] = O[0]",
            "while I[0] > 0:\n    pass\nelse:\n    pass",
            "sin = 1",
            "O = 1",
            "I = 2",
            "frame = 1",
            "v: Vec = Vec(1)\nO[0] = v",
            "x: float = Vec(1)",
            "v: Vec = Vec(1)\nO[0] = 1.0 if v < v else 0.0",
        ):
            with self.subTest(text=text):
                self.assertTrue(RigProgram.validate(text), f"{text!r} is no program")

    def test_a_local_is_read_where_its_declaration_holds(self):
        """Declared in a loop's body, a local is read in the rest of it, and declared again
        as the same type each turn."""
        text = "s: float = 0.0\ni: int = 0\nwhile i < 3:\n    t: float = I[0] * i\n    t: float = t + 1.0\n    s = s + t\n    i = i + 1\nO[0] = s"
        self.assertEqual(RigProgram.validate(text), [])
        self.assertEqual(RigProgram.run(text, {0: 2.0}), {0: 9.0})

    def test_the_check_says_why_rather_than_raise(self):
        for text in ("O[0] = " + " + ".join(["1"] * 20000), "O[0] = 1\0", "O[0] = " + "(" * 500 + "1" + ")" * 500):
            with self.subTest(size=len(text)):
                said = RigProgram.validate(text)
                self.assertIsInstance(said, list)
                self.assertTrue(said)

    def test_text_outside_the_form_never_runs(self):
        """A program can come from a scene file: what is no program is refused before any
        of it runs, and a value whose locals are not all given is none."""
        with self.assertRaises(ValueError):
            RigProgram.value("().__class__", {})
        with self.assertRaises(ValueError):
            RigProgram.run("O[0] = [c for c in ().__class__.__bases__]", {})
        with self.assertRaises(ValueError):
            RigProgram.run("x = 1", {})
        self.assertIsNone(RigProgram.value("a + c", {"a": 1.0}))
        self.assertIsNone(RigProgram.value("frame", {}))


class TurnTest(unittest.TestCase):
    """``Rot``: a turn as one value, its words each stated in the form, the run's numbers
    those ``MaMatrix`` gives the same turn (row *r* where axis *r* turns to, the left turn
    first)."""

    AXES = (Vec(1, 0, 0), Vec(0, 1, 0), Vec(0, 0, 1))

    def setUp(self):
        rng = random.Random(3)
        self.turns = [[rng.uniform(-math.pi, math.pi) for _ in range(3)] for _ in range(20)] + [[0.0, 0.0, 0.0], [math.pi, 0.0, 0.0], [0.4, math.pi / 2, 0.0]]

    @staticmethod
    def value(expression, **held):
        return RigProgram.value(expression, held)

    def same(self, turn, m, places=9):
        for r, axis in enumerate(self.AXES):
            for a, b in zip(self.value("v * r", v=axis, r=turn), m[4 * r :]):
                self.assertAlmostEqual(a, b, places)

    def test_a_turn_turns_a_vector_and_follows_another(self):
        for one, two in zip(self.turns, self.turns[1:]):
            a, b = (self.value("euler(v)", v=Vec(*angles)) for angles in (one, two))
            A, B = MaMatrix.rotation(one), MaMatrix.rotation(two)
            self.same(a, A)
            self.same(self.value("a * b", a=a, b=b), MaMatrix.mul(A, B))
            self.same(self.value("inverse(a)", a=a), MaMatrix.inverse(A))
            self.same(self.value("Rot(a.x, a.y, a.z, a.w)", a=a), A)
            self.same(self.value("quat(Vec(a.x, a.y, a.z) * 3, a.w * 3)", a=a), A)  # made whole
            self.same(self.value("slerp(a, b, 0.3)", a=a, b=b), MaMatrix.from_quaternion(MaMatrix.slerp(MaMatrix.spun(one), MaMatrix.spun(two), 0.3)))
            self.same(self.value("blend(a, b, 0.7, 0.3)", a=a, b=b), MaMatrix.blend([(0.7, A), (0.3, B)]))
            self.same(self.value("euler(angles(x, y, z, 1e-09))", x=Vec(*A[0:3]), y=Vec(*A[4:7]), z=Vec(*A[8:11])), A, 7)

    def test_a_turn_of_no_length_is_none_and_opposed_directions_turn_about_x(self):
        whole = MaMatrix.IDENTITY
        self.same(self.value("Rot(0, 0, 0, 0)"), whole)
        self.same(self.value("about(v, 2.0)", v=Vec(0)), whole)
        for u, v in ((Vec(1, 2, 3), Vec(-2, -4, -6)), (Vec(0), Vec(1, 0, 0)), (Vec(1, 2, 3), Vec(3, 1, 0)), (Vec(1, 2, 3), Vec(2, 4, 6))):
            self.same(self.value("between(u, v)", u=u, v=v), MaMatrix.between(u, v))
        self.same(self.value("about(v, 0.5)", v=Vec(0, 0, 7)), MaMatrix.rotation([0, 0, 0.5]))

    def test_a_program_holds_one_as_it_holds_a_vector(self):
        text = "r: Rot = Rot(I[0], I[1], I[2], I[3])\ni: int = 0\nwhile i < 3:\n    r = r * r if I[4] > 0 else r\n    i = i + 1\nv: Vec = Vec(0, 1, 0) * r\nO[0] = v.z\nO[1] = r.w * r.w"
        self.assertEqual(RigProgram.validate(text), [])
        got = RigProgram.run(text, {0: math.sin(0.05), 1: 0.0, 2: 0.0, 3: math.cos(0.05), 4: 1.0})
        self.assertAlmostEqual(got[0], math.sin(0.8), 12)
        self.assertAlmostEqual(got[1], math.cos(0.4) ** 2, 12)

    def test_what_a_turn_has_no_value_for_is_a_fault(self):
        """Which of its two spellings holds a turn is told nowhere: nothing compares it,
        negates it or takes it as a truth."""
        for text in ("a + b", "a - b", "a * 2.0", "2.0 * a", "a * v", "a / 2.0", "a ^ b", "-a", "not a", "a and b", "a == b", "a if a else b", "a if 1 else v", "v.w", "mag(a)", "Rot(1, 2, 3)", "Rot(v, 1)", "quat(v, v)", "Vec(a)"):
            with self.subTest(text=text):
                self.assertIsNone(RigProgram.kind(text, {"a": "Rot", "b": "Rot", "v": "Vec"}))
        for line in ("x: float = r", "x: Vec = r", "x: bool = r", "r = 1.0", "r = Vec(1)", "if r:\n    pass", "while r:\n    pass", "O[0] = r"):
            with self.subTest(line=line):
                self.assertTrue(RigProgram.validate(f"r: Rot = Rot(0, 0, 0, 1)\n{line}"))

    def test_a_local_may_take_a_word_s_name(self):
        """A program saved before a word was one may hold a local of its name; a word is told
        by its call."""
        text = "blend: float = I[0]\nangles: Vec = Vec(blend, 2, 3)\nmin: float = min(blend, angles.y)\nO[0] = blend + min"
        self.assertEqual(RigProgram.validate(text), [])
        self.assertEqual(RigProgram.run(text, {0: 3.0}), {0: 5.0})

    def test_a_program_spelled_out_holds_no_turn_and_gives_the_same(self):
        """For a host with vectors alone (MEL): a turn as its quaternion's parts, its words and
        a table read as the form states them."""
        text = (
            "a: Rot = euler(Vec(I[0], I[1], I[2]))\nb: Rot = Rot(I[3], I[4], I[5], 0.5)\n"
            "v: Vec = Vec(1, 2, 3) * (a * inverse(b))\nc: Rot = slerp(a, b, lookup(0, I[6]))\n"
            "i: int = 0\nwhile (v * c).x > i:\n    c = c * about(v, 0.1)\n    i = i + 1\n    if i > 5:\n        continue\n    v = v * between(v, Vec(I[0], 1, 0))\n"
            "if alike(a, b) > 0:\n    a = b\nelse:\n    b = blend(a, b, 0.5, 0.25) if I[6] > 0 else a\n"
            "x: Vec = angles(Vec(1, 0, 0) * a, Vec(0, 1, 0) * a, Vec(0, 0, 1) * a, 1e-9)\n"
            "O[0] = v.x\nO[1] = v.y\nO[2] = x.z\nO[3] = c.w * c.w\nO[4] = b.x * b.x\nO[5] = i"
        ).replace("(v * c).x", "dot(v * c, Vec(1, 0, 0))")
        tables = [{"axes": [[0.0, 1.0, 3.0]], "values": [0.0, 0.25, 1.0]}]
        self.assertEqual(RigProgram.validate(text, tables), [])
        plain = RigProgram.spelled_out(text, ("mag", "unit", "dot", "min", "linstep"), tables)
        self.assertEqual(RigProgram.validate(plain, []), [])
        for word in ("Rot", "lookup", "slerp", "alike", "angles", "about", "hypot"):
            self.assertNotIn(word, plain)
        rng = random.Random(5)
        for _ in range(20):
            given = {k: rng.uniform(-2, 2) for k in range(7)}
            want, got = RigProgram.run(text, given, tables=tables), RigProgram.run(plain, given)
            for k, value in want.items():
                self.assertAlmostEqual(got[k], value, 9)
        self.assertEqual(RigProgram.spelled_out("O[0] = mag(Vec(I[0]))", ("mag",)), "O[0] = mag(Vec(I[0]))")

    def test_what_a_test_guards_is_worked_out_behind_it(self):
        """Bug, fixed 2026-12-28: what a word is given was worked out ahead of the statement,
        past the test it stood behind, so a quotient by nothing the program never reached
        stopped it."""
        for text in (
            "O[0] = min(1.0 / I[0], 5.0) if I[0] != 0.0 else 7.0",
            "O[0] = 2.0 if I[0] != 0.0 and min(1.0 / I[0], 5.0) > 0.2 else 1.0",
            "O[0] = 2.0 if I[0] == 0.0 or min(1.0 / I[0], 5.0) > 0.2 else 1.0",
            "O[0] = 1.0 if 0.0 < I[0] < min(1.0 / I[0], 5.0) < 3.0 else 2.0",
            "r: Rot = about(Vec(0, 0, 1), 1.0 / I[0]) if I[0] != 0.0 else Rot(0, 0, 0, 1)\nv: Vec = Vec(1, 0, 0) * r\nO[0] = v.y",
            "v: Vec = unit(Vec(1.0 / I[0], 1, 0)) if I[0] != 0.0 else Vec(1, 2, 3)\nO[0] = v.y",
        ):
            plain = RigProgram.spelled_out(text, ())
            self.assertEqual(RigProgram.validate(plain), [], plain)
            for given in (0.0, 0.5, -4.0, 9.0):
                with self.subTest(text, given=given):
                    self.assertAlmostEqual(RigProgram.run(plain, {0: given})[0], RigProgram.run(text, {0: given})[0], 9)


class RunStateTest(unittest.TestCase):
    def test_an_edit_to_a_word_holds_from_the_next_run(self):
        before = RigProgram.run("O[0] = sign(5.0)", {})
        with mock.patch.dict(RigProgram.DEFINED, {"sign": (("a",), "2.0")}):
            edited = RigProgram.run("O[0] = sign(5.0)", {})
        self.assertEqual((before, edited, RigProgram.run("O[0] = sign(5.0)", {})), ({0: 1.0}, {0: 2.0}, {0: 1.0}))

    def test_runs_in_threads_keep_their_own_programs(self):
        texts = [f"x: float = I[0] + {k}.0\nO[0] = x" for k in range(400)]
        with ThreadPoolExecutor(8) as pool:
            got = list(pool.map(lambda k: RigProgram.run(texts[k], {0: 0.5}), range(400)))
        self.assertEqual(got, [{0: k + 0.5} for k in range(400)])

    def test_a_vector_copies_and_pickles(self):
        v = Vec(1, 2, 3)
        for copied in (copy.copy(v), copy.deepcopy(v), pickle.loads(pickle.dumps(v))):
            self.assertEqual(copied, v)
            self.assertIs(type(copied), Vec)


if __name__ == "__main__":
    unittest.main()

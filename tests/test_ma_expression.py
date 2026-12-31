# !/usr/bin/python
# coding=utf-8
"""An ``expression`` node's MEL as the rig graph's ``program`` form (``MaExpression``),
and the form written back as MEL that reads as the same program."""

import ast
import math
import unittest
from unittest import mock

from pythontk.core_utils.engines.rig_graph.rig_program import RigProgram, _RigProgramInternal
from pythontk.core_utils.engines.rig_graph.rig_program_writer import RigProgramWriter
from pythontk.file_utils.ma_file.ma_expression import MaExpression

LOOPS = """
float $gain = clamp(0, 1, .I[0]);
vector $aim = <<.I[1], .I[2], 1>>;
vector $at = <<0, 0, 0>>;
int $steps = 0;
int $i;
for ($i = 0; $i < 32; $i++) {
    if (mag($aim - $at) <= 0.001) break;
    if ($i == 3) continue;
    $at += ($aim - $at) * 0.5;
    $steps++;
}
vector $side = $aim ^ <<0, 1, 0>>;
.O[0] = $at.x * $gain;
.O[1] = $steps / 3;
.O[2] = $side * $side > 1e-12 ? atan2($side.y, $side.x) : -1.5;
.O[3] = sind(30) + frame * 0;
"""


class MaExpressionTest(unittest.TestCase):
    def test_mel_reads_as_the_program_form(self):
        expression = MaExpression("float $a = .I[0] * 2; if ($a > 1) { .O[0] = $a; } else { .O[0] = -$a; }")
        self.assertEqual(expression.program, "a: float = I[0] * 2\nif a > 1:\n    O[0] = a\nelse:\n    O[0] = -a")
        self.assertEqual(expression.run({0: 0.25}, 0.0, 0.0), {0: -0.5})

    def test_a_last_statement_with_no_semicolon_is_read(self):
        """Bug: Maya takes ``ball.tx = frame * 2`` as typed, and keeps it so; the reader refused
        it, and what it moved stood still. Fixed: 2026-12-22"""
        for text in (".O[0] = frame * 2", ".O[0] = frame * 2;", ".O[1] = 3; .O[0] = frame * 2", "if (frame > 0) .O[0] = frame * 2; else .O[0] = 1"):
            with self.subTest(text):
                self.assertEqual(MaExpression(text).run({}, 6.0, 0.25)[0], 12.0)
        self.assertIsNone(MaExpression.read(".O[0] = 1 .O[1] = 2"))
        self.assertIsNone(MaExpression.read(".O[0] ="))

    def test_a_text_is_read_as_a_program_once(self):
        """Bug, fixed 2026-12-30: it was read as its lines were put together, to be checked, and anew as it was
        kept, to run it."""
        with mock.patch.object(_RigProgramInternal, "_reading", side_effect=_RigProgramInternal._reading) as read:
            MaExpression(".O[0] = (.I[0] + .I[1]) * 2;").run({0: 1.0, 1: 2.0}, 1.0, 0.0)
        self.assertEqual(len({call.args[1] for call in read.call_args_list if call.args[3] == "program"}), 1)

    def test_a_for_loop_s_continue_still_runs_its_step(self):
        expression = MaExpression("int $i; float $s; for ($i = 0; $i < 6; $i++) { if ($i == 2) continue; $s += $i; } .O[0] = $s;")
        self.assertEqual(expression.run({}, 0.0, 0.0), {0: 13.0})

    def test_the_program_writes_back_as_mel_that_reads_as_itself(self):
        expression = MaExpression(LOOPS)
        again = MaExpression(MaExpression.mel(expression.program))
        self.assertEqual(again.program, expression.program)
        for inputs in ({0: 0.5, 1: 3.0, 2: 4.0}, {0: 2.0, 1: -1.0, 2: 0.25}, {0: 0.0, 1: 0.0, 2: 0.0}):
            with self.subTest(inputs=inputs):
                self.assertEqual(again.run(inputs, 12.0, 0.5), expression.run(inputs, 12.0, 0.5))

    def test_a_minus_over_a_minus_is_no_decrement(self):
        """2026-12-21: ``-(-a)`` was written ``--$a``, which MEL refuses; the turn a program
        reads off a matrix negates so in half the rotate orders."""
        self.assertIn("-(-$a)", MaExpression.mel("a: float = I[0]\nO[0] = -(-a)"))
        for order in range(6):
            with self.subTest(order=order):
                w = RigProgramWriter()
                turn = w.rotation([f"radians(I[{k}])" for k in range(3)], order)
                for k, angle in enumerate(w.euler(turn, order)):
                    w.out(k, f"degrees({angle})")
                program = "\n".join(w.lines)
                mel = MaExpression.mel(program)
                self.assertNotIn("--", mel)
                given = {0: 20.0, 1: -35.0, 2: 50.0}
                got = MaExpression(mel).run(given, 1.0, 0.0)
                for k, value in given.items():
                    self.assertAlmostEqual(got[k], value, 6)

    def test_a_turn_and_a_table_are_written_in_mel_s_own_words(self):
        """MEL has no quaternion and no table: what the program holds in one is spelled out,
        and a table it is not given is refused rather than called by a word MEL has not."""
        program = "a: Rot = euler(Vec(I[0], I[1], I[2]))\na = slerp(a, about(Vec(0, 1, 0), 2.0), lookup(0, I[0]))\nv: Vec = Vec(1, 2, 3) * a\nO[0] = v.x\nO[1] = v.y"
        tables = [{"axes": [[0.0, 1.0]], "values": [0.25, 0.75]}]
        mel = MaExpression.mel(program, tables)
        for given in ({0: 0.3, 1: -1.0, 2: 2.0}, {0: 2.0, 1: 0.5, 2: -3.0}):
            want, got = RigProgram.run(program, given, tables=tables), MaExpression(mel).run(given, 0.0, 0.0)
            for k, value in want.items():
                self.assertAlmostEqual(got[k], value, 9)
        with self.assertRaises(ValueError):
            MaExpression.mel(program)

    def test_each_side_binds_as_its_own_language_does(self):
        # Measured as MEL runs (2025): its ^ binds looser than its arithmetic and comparisons,
        # tighter than && and ||, and runs left to right (a + b ^ c is (a + b) ^ c).
        def read(mel: str) -> str:  # what d is, as Python's own tree says it
            program = MaExpression(f"vector $a; vector $b; vector $c; vector $d = {mel};").program
            return ast.dump(ast.parse(program).body[-1].value)

        for mel, meant in (
            ("$a ^ $b + $a", "a ^ (b + a)"),
            ("$a + $b ^ $c", "(a + b) ^ c"),
            ("2.0 * $a ^ $b * 3.0", "(2.0 * a) ^ (b * 3.0)"),
            ("$a ^ $b ^ $c", "(a ^ b) ^ c"),
        ):
            with self.subTest(mel=mel):
                self.assertEqual(read(mel), ast.dump(ast.parse(meant, mode="eval").body))
        program = "a: Vec = Vec(1, 0, 0)\nb: Vec = Vec(0, 1, 0)\nc: Vec = Vec(0, 0, 1)\n"
        mel = MaExpression.mel(program + "d: Vec = a + (b ^ c)\ne: int = (a ^ b) == c\nf: Vec = a ^ (b ^ c)\nO[0] = d.x + e + f.z")
        self.assertIn("vector $d = $a + ($b ^ $c);", mel)
        self.assertIn("int $e = ($a ^ $b) == $c;", mel)
        self.assertIn("vector $f = $a ^ ($b ^ $c);", mel)
        again = MaExpression(mel)
        self.assertEqual(again.run({}, 0.0, 0.0), {0: 2.0 + 1.0 + 0.0})  # d.x, e, f.z

    def test_a_choice_inside_a_larger_value_is_cast_to_its_own_type(self):
        """2026-12-22, asked of Maya 2025: MEL gives a choice no type, so a call refuses one
        (``clamp(0, 9, $c ? $a : $b)``) and a product reads it wrong (``($c ? $u : $w) * $w``
        plays the length of the parts' products). A returned solver so set nothing at all."""
        program = (
            "c: int = I[0] > 1\na: float = I[0]\nu: Vec = Vec(1, 2, 3)\nw: Vec = Vec(2, 0, 1)\n"
            "O[0] = clamp(a + (a * (u * w) if c else a) * 2.0, 0.0, 9.0)\n"
            "O[1] = (u if c else w) * w\n"
            "O[2] = clamp((1 if c else 0), 0.0, 9.0)\n"
            "v: Vec = Vec((a if c else 0.0), 0, 0)\nO[3] = v.x\n"
            "O[4] = a if c else (2.0 if a else 3.0)"
        )
        mel = MaExpression.mel(program)
        self.assertIn("clamp(0.0, 9.0, $a + (float)($c ? $a * ($u * $w) : $a) * 2.0)", mel)
        self.assertIn("(vector)($c ? $u : $w) * $w", mel)
        self.assertIn("clamp(0.0, 9.0, (int)($c ? 1 : 0))", mel)
        self.assertIn("<<(float)($c ? $a : 0.0), 0, 0>>;", mel)
        self.assertIn(".O[4] = $c ? $a : ($a ? 2.0 : 3.0);", mel)  # a statement's whole value is typed by what it sets
        again = MaExpression(mel)
        self.assertNotIn("float(", again.program)  # the cast is MEL's own need: it is read back off
        self.assertEqual(MaExpression.mel(again.program), mel)
        self.assertEqual(again.run({0: 2.0}, 0.0, 0.0), {0: 9.0, 1: 5.0, 2: 1.0, 3: 2.0, 4: 2.0})

    def test_a_word_mel_has_no_like_of_is_written_as_it_is_restated(self):
        """MEL has a ``log`` and a ``log10`` and no logarithm to a base."""
        mel = MaExpression.mel("O[0] = logbase(I[0] + 1.0, I[1]) + log(I[0])")
        self.assertNotIn("logbase", mel)
        self.assertIn("log(.I[0] + 1.0) / log(.I[1])", mel)
        again = MaExpression(mel)
        self.assertEqual(again.run({0: 7.0, 1: 2.0}, 0.0, 0.0), {0: math.log(8.0) / math.log(2.0) + math.log(7.0)})

    def test_a_local_takes_the_type_the_form_gives_what_it_is_first_set_to(self):
        """One typing, the form's own (``RigProgram.kind``): a truth is an int in MEL."""
        held = MaExpression("$a = 3; $b = $a / 2; $c = $a > 1; $d = $a * 0.5; $e = <<1, 2, 3>> * $a; .O[0] = $b + $c + $d + $e.x;")
        kinds = {node.target.id: node.annotation.id for node in ast.walk(ast.parse(held.program)) if isinstance(node, ast.AnnAssign)}
        self.assertEqual(kinds, {"a": "int", "b": "int", "c": "int", "d": "float", "e": "Vec"})
        self.assertEqual(held.run({}, 0.0, 0.0), {0: 1 + 1 + 1.5 + 3.0})

    def test_whole_numbers_divide_as_maya_divides_them(self):
        """Measured in 2025 with ``a`` at 4: a whole number by a whole number is one, and MEL's
        ``abs``, ``max`` and ``min`` give a float of whole ones too (bug: 2026-12-23)."""
        rows = {
            "-1/2 * a": 0.0, "a + (1+1)/4": 4.0, "a * (3/(1+1))": 4.0, "abs(-1)/2 * a": 2.0, "max(1,2)/4 + a": 4.5, "-7/2 + a": 1.0,
            "7%4/2 + a": 5.0, "(a > 0)/2 + a": 4.0, "(1?1:2)/2 + a": 4.0, "floor(3)/2 + a": 5.5, "a*3/2": 6.0,
        }  # fmt: skip
        for text, want in rows.items():
            with self.subTest(text=text):
                held = MaExpression(f".O[0] = {text.replace('a ', '.I[0] ').replace(' a', ' .I[0]').replace('a*', '.I[0]*')};")
                self.assertEqual(held.run({0: 4.0}, 0.0, 0.0), {0: want})
                again = MaExpression(MaExpression.mel(held.program))
                self.assertEqual(again.program, held.program)

    def test_a_whole_number_of_the_form_stays_one_in_mel(self):
        self.assertIn("(int)(max(3, 2)) / 2", MaExpression.mel("O[0] = max(3, 2) / 2"))
        self.assertIn("= max(.I[0], 2.0) / 2", MaExpression.mel("O[0] = max(I[0], 2.0) / 2"))

    def test_a_branch_that_only_works_out_numbers_is_a_choice(self):
        """Bug: an ``if`` was read as a program and a ``? :`` as math, so an expression with an
        ``if`` came home spelled the other way, and was read as something else on
        the next trip. Fixed: 2026-12-24"""
        for text in (
            "float $x = .I[0]; if ($x > 0) { $x = $x * 0.5; } else { $x = $x * 0.25; } .O[0] = $x * 100 + .I[1]; .O[1] = .I[1];",
            "float $x = .I[0]; if ($x > 1) $x = $x * 0.5; .O[0] = $x;",
            "if (.I[0] > 1) .O[0] = 3; else if (.I[0] > 0) .O[0] = .I[1]; else .O[0] = 2;",
            "float $x = 1; if (.I[0] > 0) { float $y = $x + .I[1]; $x += $y; if (.I[1] > 0) $x -= 4; } .O[0] = $x;",
            ".O[0] = .I[0]; if (.I[1] > 0) .O[0] = 5; .O[1] = .I[1] * 2;",
        ):
            held = MaExpression.read(text)
            folded = held.outputs()
            for first, second in ((-3.0, -1.0), (-0.5, 2.0), (0.5, -2.0), (1.5, 0.25), (4.0, 3.0)):
                with self.subTest(text, inputs=(first, second)):
                    said = {k: eval(ast.unparse(one), {"_i0": first, "_i1": second}) for k, one in folded.items()}
                    self.assertEqual(said, held.run({0: first, 1: second}, 1.0, 0.0))

    def test_a_variable_named_as_a_function_is_not_what_it_calls(self):
        """Bug, fixed 2026-12-24: ``max($max, b)`` was read as no plain math."""
        said = MaExpression("float $max = .I[0];\n.O[0] = max($max, .I[1]);\n").outputs()
        self.assertEqual(ast.unparse(said[0]), "max(_i0, _i1)")

    def test_an_output_is_read_once_it_is_set(self):
        """Bug: Maya says ``a.ty = a.tx + 1``, where the expression has set ``a.tx``, as
        ``.O[1] = .O[0] + 1`` (measured in 2025), and no such expression was read: what it moved
        came baked. Fixed: 2026-12-24"""
        for text, inputs, out in (
            (".O[0] = .I[0] * 2; .O[1] = .O[0] + 1;", {0: 3.0}, {0: 6.0, 1: 7.0}),
            (".O[0] = .I[0]; if (.I[1] > 0) .O[0] = 5; .O[1] = .O[0] * 2;", {0: 3.0, 1: 1.0}, {0: 5.0, 1: 10.0}),
            ("float $out0 = 9; if (.I[0] > 0) .O[0] = 1; else .O[0] = 2; .O[0] += $out0;", {0: 3.0}, {0: 10.0}),
            ("float $a, $b; $a = $b = .I[0]; .O[0] = .O[1] = $a + $b;", {0: 3.0}, {0: 6.0, 1: 6.0}),
            ("int $i; float $a = $i = .I[0]; .O[0] = $a;", {0: 2.5}, {0: 2.0}),
            (".O[0] = 0; for ($i = 0; $i < 3; $i++) .O[0] += .I[0]; .O[1] = .O[0];", {0: 2.0}, {0: 6.0, 1: 6.0}),
        ):
            with self.subTest(text):
                held = MaExpression.read(text)
                self.assertIsNotNone(held)
                self.assertEqual(held.run(inputs, 1.0, 0.0), out)
                again = MaExpression.read(MaExpression.mel(held.program))
                self.assertEqual(again.program, held.program)

    def test_an_output_read_before_it_is_set_is_no_program(self):
        """It reads what it was when the expression last ran: a sum that grows as Maya plays."""
        for text in (".O[0] += 1;", ".O[1] = .O[0]; .O[0] = 3;", "if (.I[0] > 0) .O[0] = 1; .O[1] = .O[0];", "while (.I[0] > 1) .O[0] = 1; .O[1] = .O[0];"):
            with self.subTest(text):
                self.assertIsNone(MaExpression.read(text))

    def test_a_formula_long_as_it_stands_is_still_math(self):
        """Bug: any formula past a set size was a program's, one that writes nothing out too, so
        the math a scene came home with was read as something else on its next trip.
        Fixed: 2026-12-24"""
        long = " + ".join(f"{k + 1} * sin(.I[0] * {k + 1})" for k in range(120))
        for text in (f".O[0] = {long};", f"float $x = {long}; .O[0] = $x * 2;"):
            with self.subTest(text[:20]):
                held = MaExpression.read(text)
                folded = held.outputs()
                self.assertIsNotNone(folded)
                said = eval(ast.unparse(folded[0]), {"_i0": 0.3, "sin": math.sin})
                self.assertAlmostEqual(said, held.run({0: 0.3}, 1.0, 0.0)[0], 6)

    def test_what_a_choice_does_not_say_stays_a_program(self):
        for text in (
            "if (.I[0] > 1) .O[0] = 3;",  # below 1 it keeps what it was
            "int $i = .I[0]; .O[0] = $i;",
            "float $x = 0; int $i; for ($i = 0; $i < 3; $i++) $x += .I[0]; .O[0] = $x;",
            "float $x = .I[0]; if ($x > 0) $x = 5 / 2; .O[0] = $x;",
            "float $x = .I[0]; " + "$x = $x * $x + $x;" * 12 + " .O[0] = $x;",
        ):
            with self.subTest(text):
                held = MaExpression.read(text)
                self.assertIsNotNone(held)
                self.assertIsNone(held.outputs())

    def test_mel_that_asks_for_more_is_no_program(self):
        for text in ('print "x"; .O[0] = 1;', ".O[0] = rand(1);", "$a = `ls`;"):
            with self.subTest(text=text):
                self.assertIsNone(MaExpression.read(text))


if __name__ == "__main__":
    unittest.main()

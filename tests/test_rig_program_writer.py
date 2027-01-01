# !/usr/bin/python
# coding=utf-8
"""``RigProgramWriter``: each turn and quaternion it writes, run as a program, equals
``MaMatrix``'s on the same numbers, on every branch either takes."""

import math
import random
import unittest

from pythontk import MaMatrix, RigProgram
from pythontk.core_utils.engines.rig_graph.rig_program_writer import RigProgramWriter


class TestRigProgramWriter(unittest.TestCase):
    def test_what_is_said_ahead_runs_first_whatever_holds_where_it_is_written(self):
        w = RigProgramWriter()
        with w.when("I[0] > 0.5"):
            with w.ahead():
                twice = w.let("float", "I[1] * 2.0")
            w.out(0, twice)
        w.out(1, twice)
        self.assertEqual(w.text().splitlines()[0], f"{twice}: float = I[1] * 2.0")
        self.assertEqual(RigProgram.run(w.text(), {0: 0.0, 1: 3.0})[1], 6.0)
        self.assertEqual(RigProgram.run(w.text(), {0: 1.0, 1: 3.0})[0], 6.0)

    def setUp(self):
        self.rng = random.Random(11)

    def angles(self):
        return [self.rng.uniform(-math.pi, math.pi) for _ in range(3)]

    @staticmethod
    def ran(w, inputs):
        errors = RigProgram.validate(w.text())
        if errors:
            raise AssertionError(errors)
        out = RigProgram.run(w.text(), dict(enumerate(inputs)))
        return [out[k] for k in sorted(out)]

    @staticmethod
    def put(w, m, first=0):
        """Outputs *first*... the nine numbers of turn *m*."""
        for r in range(3):
            for c in range(3):
                w.out(first + 3 * r + c, m.at(r, c))

    def given(self, w, first=0):
        """A turn read from inputs *first*...: Euler angles in order xyz."""
        return w.rotation([f"I[{first + a}]" for a in range(3)], 0)

    def same(self, got, m, places=10):
        want = [m[r * 4 + c] for r in range(3) for c in range(3)]
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, places=places)

    def test_rotation_and_its_angles_in_every_order(self):
        for order in range(6):
            for _ in range(20):
                r = self.angles()
                w = RigProgramWriter()
                m = w.rotation([f"I[{a}]" for a in range(3)], order)
                self.put(w, m)
                x, y, z = w.euler(m, order)
                for k, name in enumerate((x, y, z)):
                    w.out(9 + k, name)
                got = self.ran(w, r)
                self.same(got[:9], MaMatrix.rotation(r, order))
                for a, b in zip(got[9:], MaMatrix.euler(MaMatrix.rotation(r, order), order)):
                    self.assertAlmostEqual(a, b, places=9)

    def test_angles_where_two_axes_meet(self):
        """The flat branch: a quarter turn about the middle axis."""
        for order in range(6):
            middle = "xyz".index(RigProgramWriter.ORDERS[order][1])
            r = [0.3, 0.3, 0.3]
            r[middle] = math.pi / 2
            w = RigProgramWriter()
            m = w.rotation([f"I[{a}]" for a in range(3)], order)
            for k, name in enumerate(w.euler(m, order)):
                w.out(k, name)
            got = self.ran(w, r)
            for a, b in zip(got, MaMatrix.euler(MaMatrix.rotation(r, order), order)):
                self.assertAlmostEqual(a, b, places=9)
            back = MaMatrix.rotation(got, order)
            self.same([back[r_ * 4 + c] for r_ in range(3) for c in range(3)], MaMatrix.rotation(r, order), places=9)

    def test_products_turned_points_and_inverses(self):
        for _ in range(20):
            a, b, v = self.angles(), self.angles(), [self.rng.uniform(-5, 5) for _ in range(3)]
            constant = MaMatrix.rotation(self.angles())
            w = RigProgramWriter()
            ma, mb, mc = self.given(w, 0), self.given(w, 3), w.constant(constant)
            point = w.let("Vec", "Vec(I[6], I[7], I[8])")
            self.put(w, w.mul(ma, mb), 0)
            self.put(w, w.mul(mc, ma), 9)
            self.put(w, w.mul(ma, mc), 18)
            self.put(w, w.transposed(ma), 27)
            turned, by_constant = w.let("Vec", w.apply(point, ma)), w.let("Vec", w.apply(point, mc))
            for k, part in enumerate((f"{turned}.x", f"{turned}.y", f"{turned}.z", f"{by_constant}.x", f"{by_constant}.y", f"{by_constant}.z")):
                w.out(36 + k, part)
            got = self.ran(w, a + b + v)
            A, B = MaMatrix.rotation(a), MaMatrix.rotation(b)
            self.same(got[0:9], MaMatrix.mul(A, B))
            self.same(got[9:18], MaMatrix.mul(constant, A))
            self.same(got[18:27], MaMatrix.mul(A, constant))
            self.same(got[27:36], MaMatrix.inverse(A))
            for x, y in zip(got[36:42], [*MaMatrix.vector(v, A), *MaMatrix.vector(v, constant)]):
                self.assertAlmostEqual(x, y, places=10)

    def test_a_turned_point_is_one_term_of_what_holds_it(self):
        """2026-12-20: a turned point is an expression another can subtract or scale
        whole: ``a - apply(v, m)`` took only its first term away (the hips reaching by
        turn alone stood 12.5 cm off HumanIK's own solve, twice their seat's height)."""
        a, v = self.angles(), [self.rng.uniform(-5, 5) for _ in range(3)]
        w = RigProgramWriter()
        m = self.given(w, 0)
        point = w.let("Vec", "Vec(I[3], I[4], I[5])")
        left = w.let("Vec", f"Vec(1.0, 2.0, 3.0) - {w.apply(point, m)}")
        twice = w.let("Vec", f"{w.apply(point, m)} * 2.0")
        for k, part in enumerate((f"{left}.x", f"{left}.y", f"{left}.z", f"{twice}.x", f"{twice}.y", f"{twice}.z")):
            w.out(k, part)
        got = self.ran(w, a + v)
        turned = MaMatrix.vector(v, MaMatrix.rotation(a))
        for x, y in zip(got, [1.0 - turned[0], 2.0 - turned[1], 3.0 - turned[2], *(2.0 * c for c in turned)]):
            self.assertAlmostEqual(x, y, places=10)

    def test_quaternions_both_ways_on_every_branch(self):
        """The trace's branch and each of the three largest diagonals."""
        cases = [self.angles() for _ in range(10)] + [[math.pi, 0.1, 0.0], [0.1, math.pi, 0.0], [0.0, 0.1, math.pi], [math.pi, 0.0, 0.0]]
        for r in cases:
            w = RigProgramWriter()
            v, s = w.quaternion(self.given(w))
            for k, part in enumerate((f"{v}.x", f"{v}.y", f"{v}.z", s)):
                w.out(k, part)
            self.put(w, w.from_quaternion(v, s), 4)
            got = self.ran(w, r)
            for a, b in zip(got[:4], MaMatrix.quaternion(MaMatrix.rotation(r))):
                self.assertAlmostEqual(a, b, places=10)
            self.same(got[4:], MaMatrix.rotation(r))

    def test_about_between_slerp_and_blend(self):
        for case in range(24):
            a, b = self.angles(), self.angles()
            u = [self.rng.uniform(-1, 1) for _ in range(3)]
            d = [self.rng.uniform(-1, 1) for _ in range(3)]
            if case == 0:
                d = [-2.0 * x for x in u]  # opposed: about X
            if case == 1:
                b = list(a)  # alike: the straight blend
            t, angle = self.rng.uniform(0, 1), self.rng.uniform(-3, 3)
            w = RigProgramWriter()
            ma, mb = self.given(w, 0), self.given(w, 3)
            pu, pd = w.let("Vec", "Vec(I[6], I[7], I[8])"), w.let("Vec", "Vec(I[9], I[10], I[11])")
            axis = w.let("Vec", f"unit({pu})")
            self.put(w, w.about(axis, "I[13]"), 0)
            self.put(w, w.between(pu, pd), 9)
            self.put(w, w.slerp(ma, mb, "I[12]"), 18)
            self.put(w, w.blend([("1.0 - I[12]", ma), ("I[12]", mb)]), 27)
            got = self.ran(w, a + b + u + d + [t, angle])
            A, B = MaMatrix.rotation(a), MaMatrix.rotation(b)
            n = math.sqrt(sum(x * x for x in u))
            unit = [x / n for x in u]
            half = 0.5 * angle
            self.same(got[0:9], MaMatrix.from_quaternion([*(x * math.sin(half) for x in unit), math.cos(half)]))
            self.same(got[9:18], MaMatrix.between(u, d))
            self.same(got[18:27], MaMatrix.from_quaternion(MaMatrix.slerp(MaMatrix.spun(a), MaMatrix.spun(b), t)))
            self.same(got[27:36], MaMatrix.blend([(1.0 - t, A), (t, B)]))

    def test_a_blend_of_three(self):
        turns, weights = [self.angles() for _ in range(3)], (0.5, 0.2, 0.3)
        w = RigProgramWriter()
        self.put(w, w.blend([(repr(weight), self.given(w, 3 * k)) for k, weight in enumerate(weights)]))
        self.same(self.ran(w, sum(turns, [])), MaMatrix.blend([(weight, MaMatrix.rotation(r)) for weight, r in zip(weights, turns)]))

    def test_a_turn_is_one_value_and_each_step_of_it_one_statement(self):
        """What a program does with turns is said in turns: no row of one is written out, and
        a constant that turns nothing is not written at all."""
        w = RigProgramWriter()
        one, still = self.given(w), w.constant(MaMatrix.IDENTITY)
        fixed = w.constant(MaMatrix.rotation([0.1, 0.2, 0.3]))
        point = w.let("Vec", "Vec(I[3], 0, 0)")
        made = w.mul(w.mul(still, w.mul(fixed, one)), w.transposed(w.about(point, "I[4]")))
        self.assertEqual(w.apply(point, still), point)
        self.assertEqual(len(w.lines), 5)
        self.assertRegex(w.lines[-1], r"^r\d+: Rot = r\d+ \* inverse\(r\d+\)$")
        self.assertNotIn("Vec", w.lines[-3])
        self.assertIsNotNone(made.turn)

    def test_axes_that_are_no_turn_s_are_rows(self):
        """Scaled and sheared axes, against a turn on either side and each other."""
        axes = [1.0, 0.5, 0.0, 0, 0.0, 2.0, 0.25, 0, 0.0, 0.0, -3.0, 0, 0, 0, 0, 1]
        for _ in range(5):
            a, v = self.angles(), [self.rng.uniform(-5, 5) for _ in range(3)]
            w = RigProgramWriter()
            turn, fixed = self.given(w, 0), w.constant(axes)
            rows, point = w.held(fixed), w.let("Vec", "Vec(I[3], I[4], I[5])")
            self.put(w, w.mul(fixed, turn), 0)
            self.put(w, w.mul(rows, turn), 9)
            self.put(w, w.mul(turn, fixed), 18)
            self.put(w, w.mul(turn, rows), 27)
            turned = w.let("Vec", w.apply(point, fixed))
            for k, axis in enumerate("xyz"):
                w.out(36 + k, f"{turned}.{axis}")
            got, A = self.ran(w, a + v), MaMatrix.rotation(a)
            for k, m in enumerate((MaMatrix.mul(axes, A), MaMatrix.mul(axes, A), MaMatrix.mul(A, axes), MaMatrix.mul(A, axes))):
                self.same(got[9 * k :][:9], m)
            for x, y in zip(got[36:], MaMatrix.vector(v, axes)):
                self.assertAlmostEqual(x, y, places=10)

    def test_a_loop_and_a_branch(self):
        w = RigProgramWriter()
        total = w.let("float", "0.0")
        with w.turns(5) as i:
            with w.when(f"{i} > 1"):
                w.set(total, f"{total} + I[0]")
            with w.otherwise():
                w.set(total, f"{total} - 1.0")
        w.out(0, total)
        self.assertEqual(self.ran(w, [2.0]), [4.0])


if __name__ == "__main__":
    unittest.main()

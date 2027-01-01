# coding=utf-8
"""What a ``transform/matrix`` expression says, both ways (``RigMatrix``)."""

import unittest

import pythontk as ptk

RigMatrix = ptk.RigMatrix


class TestRigMatrix(unittest.TestCase):
    #: Each as the writer writes it: read and written again, it is itself.
    SAID = (
        "a",
        "k0 * a * inverse(b)",
        "a * inverse(k0 * b) * k1",
        "blend(a * inverse(c), b, d) * k0",
        "aim(a, to=b)",
        "aim(blend(a, b, c), weight=d, axis=(0.0, 0.0, -1.0), mode='align', vector=(0.0, 1.0, 0.0), to=inverse(e))",
        "blend(a, b, c, translate=0.0, rotate=d)",
        "blend(k0, a, 1.0, scale=0.0, shear=1.0)",
        "compose(translate=(a, 0.0, 2.0), rotate=(b * 2.0, 0.0, 90.0), scale=(1.0, c, 1.0)) * d",
        "rows((a, 0.0, 0.0), (0.0, sin(b), 0.0), (0.0, 0.0, 1.0), (c, 2.0, 0.0)) * inverse(d)",
        "sum(a * k0, b, blend(a, c, 0.5), 1.0 - b) * inverse(d)",
        "sum(a, 2.0)",
        "transpose(blend(k0, a, 1.0, translate=0.0, scale=0.0)) * inverse(transpose(b * k1))",
        "k0 * pin(a, 0.25, b * 0.5, map='second', split=0) * a * inverse(c)",
        "blend(pin(a, 0.5, 0.5) * a, inverse(pin(d, c, 0.0)), 0.5)",
        "carry(b * inverse(a), a) * a",
        "carry(blend(a, k0, c), d, along='u', map='second', split=1)",
        "aim(a * k0, on=e, mode='lock', up_axis=(1.0, 0.0, 0.0), up_mode='aim', up_vector=(1.0, 2.0, 0.0), up=c, pre=k1, post=inverse(d))",
    )

    def test_each_word_reads_back_as_it_was_written(self):
        for said in self.SAID:
            with self.subTest(said):
                self.assertEqual(RigMatrix.text(RigMatrix.terms(said)), said)

    def test_a_word_that_says_what_is_so_unsaid_is_left_out(self):
        self.assertEqual(RigMatrix.aim("a", on=1, weight="1.0", axis=(1, 0, 0), mode="aim", up_mode="none", to="b"), "aim(a, to=b)")

    def test_what_it_has_no_word_for_is_refused(self):
        for said in ("a + b", "a *", "2 * a", "pick(a, b)", "blend(a, b)", "inverse(a, b)", "sum()", "sum(a)", "sum(a, 1.0, b)", "aim(a, b)", "aim(a, toward=b)", "aim(a, mode='near')", "aim(a, axis=(1, 0))", "pin(a, 0.5)", "pin(a * b, 0.5, 0.5)", "pin(k0, 0.5, 0.5)", "pin(a, 0.5, 0.5, face=1)", "carry(a)", "carry(a, k0)", "carry(a, b * c)", "carry(a, b, along='v')", "carry(a, b, face=1)", "pin(a, 0.5, 0.5, map=b)", "aim(a, axis=1)", "aim(a, axis=(1, 0, 'x'))", "aim(a, mode=b)", "aim(a, mode=[1])", "aim(a, up_mode={[]})", "pin(a, 0.5, 0.5, map={[1]})"):
            with self.subTest(said), self.assertRaises(ptk.RigRefusal):
                RigMatrix.terms(said)
        with self.assertRaises(ValueError):
            RigMatrix.aim("a", toward="b")
        with self.assertRaises(ValueError):
            RigMatrix.text([])

    def test_each_reaches_every_factor_and_sizes_the_points_alone(self):
        """A host of another unit rewrites each world and constant wherever it stands, and a
        point an aim is told or a move, never a direction."""
        terms = RigMatrix.terms("blend(a, inverse(k0), c) * aim(a, vector=(1, 2, 0), to=b, up_mode='align', up_vector=(0, 3, 0), up=k1)")
        names = {("node", "a"): ("node", "x"), ("node", "b"): ("node", "y"), ("const", 0): ("const", 2), ("const", 1): ("const", 3)}
        self.assertEqual(
            RigMatrix.text(RigMatrix.each(terms, names.__getitem__, 100.0)),
            "blend(x, inverse(k2), c) * aim(x, vector=(100.0, 200.0, 0.0), to=y, up_mode='align', up_vector=(0.0, 3.0, 0.0), up=k3)",
        )
        terms = RigMatrix.terms("sum(a, 0.5, inverse(k0), c) * compose(translate=(c, 2.0, 0.0), rotate=(c, 0.0, 0.0)) * rows((c, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (3.0, 0.0, c))")
        self.assertEqual(
            RigMatrix.text(RigMatrix.each(terms, names.__getitem__, 100.0)),
            "sum(x, 0.5, inverse(k2), c) * compose(translate=(c * 100.0, 200.0, 0.0), rotate=(c, 0.0, 0.0)) * rows((c, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (300.0, 0.0, c * 100.0))",
        )
        terms = RigMatrix.terms("pin(a, c, 2.0) * inverse(pin(b, 0.0, c, map='x'))")  # a place in a map has no length
        self.assertEqual(RigMatrix.text(RigMatrix.each(terms, names.__getitem__, 100.0)), "pin(x, c, 2.0) * inverse(pin(y, 0.0, c, map='x'))")
        self.assertEqual(RigMatrix.text(RigMatrix.each(RigMatrix.terms("carry(k0 * b, a, along='u')"), names.__getitem__, 100.0)), "carry(k2 * y, x, along='u')")


if __name__ == "__main__":
    unittest.main()

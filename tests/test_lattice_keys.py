# !/usr/bin/python
# coding=utf-8
"""``LatticeKeys``: a lattice that moves points by keyed weights, told as an ``ffd`` that
bends alike, and read back out of it."""

import math
import unittest

import numpy as np

import pythontk as ptk

LINEAR, SPLINE, CARDINAL, ROUND = "KEY_LINEAR", "KEY_BSPLINE", "KEY_CARDINAL", "KEY_CATMULL_ROM"


class LatticeKeysTest(unittest.TestCase):
    def keyed(self, kinds, count, inner=False, move=0.2):
        rest = np.array(ptk.MaLattice.even(count))
        moves = np.random.default_rng(3).uniform(-move, move, rest.shape)
        if inner:  # its faces stand
            moves[(np.abs(rest) > 0.5 - 1e-9).any(axis=1)] = 0.0
        return ptk.LatticeKeys(kinds, count, rest + moves)

    @staticmethod
    def moved(keys, at):
        """Where the keyed lattice itself puts each of *at*, of its unit cube."""
        axes = [keys.weights(kind, n, (at[:, i] + 0.5) * (n - 1)) for i, (kind, n) in enumerate(zip(keys.kinds, keys.count))]
        u, v, w = keys.count
        return at + np.einsum("pi,pj,pk,kjid->pd", *axes, keys.moves.reshape(w, v, u, 3))

    @staticmethod
    def held(told):
        held = ptk.MaLattice(object(), None, None, told.divisions, told.points)
        held.local, held.reach, held.spread = True, told.reach, told.spread
        return held

    def bent(self, told, at):
        held = self.held(told)
        out = [held.bend(tuple(p / told.spread)) for p in at]
        return np.array([p if b is None else b for p, b in zip(at, out)])

    def test_told_and_read_back(self):
        """An ``ffd`` bends as each does, within the lattice and past it, and gives it back."""
        cases = (
            ("linear", [LINEAR] * 3, (2, 3, 4), 0.5, 1e-9),
            ("one cubic an axis", [SPLINE, CARDINAL, ROUND], (2, 2, 2), 0.5, 1e-9),
            ("cubic by cell", [SPLINE, LINEAR, CARDINAL], (4, 2, 3), 0.5, 2e-3),
            ("linear, past it", [LINEAR] * 3, (3, 2, 2), 1.2, 1e-9),
            ("cubic, past it", [SPLINE, LINEAR, SPLINE], (2, 2, 2), 0.9, 2e-3),
        )
        for name, kinds, count, reach, near in cases:
            with self.subTest(name):
                keys = self.keyed(kinds, count)
                told = keys.told([reach] * 3)
                at = np.random.default_rng(5).uniform(-reach, reach, (60, 3))
                self.assertLessEqual(np.abs(self.bent(told, at) - self.moved(keys, at)).max(), near)
                back = ptk.LatticeKeys.read(keys.said(told), self.held(told), told.spread)
                self.assertEqual((back.kinds, back.count), (keys.kinds, keys.count))
                self.assertLess(np.abs(back.points - keys.points).max(), 1e-6)

    def test_one_whose_faces_stand_is_no_wider_than_it_needs(self):
        """However far what it bends reaches: past its own faces nothing moves."""
        keys = self.keyed([LINEAR] * 3, (4, 4, 4), inner=True)
        told = keys.told([50.0] * 3)
        self.assertEqual((told.divisions, told.spread), ((4, 4, 4), (1.0, 1.0, 1.0)))
        curved = self.keyed([SPLINE] * 3, (4, 4, 4), inner=True)
        told = curved.told([50.0] * 3)
        self.assertEqual(told.spread, (5 / 3,) * 3)  # a cubic key's reach is a cell more
        at = np.random.default_rng(5).uniform(-2.0, 2.0, (200, 3))
        self.assertLess(np.abs(self.bent(told, at) - self.moved(curved, at)).max(), told.off * 1.05)

    def test_what_moves_its_points_moves_what_it_is_told_as_alike(self):
        """Moved by a thing, then told, is told, then moved by what that comes to there; and
        from there it is read back as it was."""
        for name, kinds, count, alike in (("linear", [LINEAR] * 3, (2, 3, 2), True), ("round", [SPLINE] * 3, (2, 3, 2), False)):
            with self.subTest(name):
                keys, also = self.keyed(kinds, count), np.zeros((math.prod(count), 3))
                also[4] = 0.3, -0.1, 0.2
                told = keys.told(near=math.inf, also=[also])
                moved = ptk.LatticeKeys(kinds, count, keys.points + also).told(near=math.inf)
                self.assertLess(np.abs(told.points + told.follows(also) - moved.points).max(), 1e-9)
                back = ptk.LatticeKeys.read(keys.said(told), self.held(told), told.spread)
                self.assertEqual((told.alike, back.alike), (alike, alike))
                self.assertLess(np.abs(back.back(told.follows(also)) - also).max(), 1e-6)

    def test_a_move_no_key_of_it_makes_is_read_back_as_none(self):
        keys = self.keyed([SPLINE] * 3, (2, 3, 2))
        told = keys.told(near=math.inf)
        back = ptk.LatticeKeys.read(keys.said(told), self.held(told), told.spread)
        rows = np.zeros((math.prod(told.divisions), 3))
        rows[1] = 0.0, 1.0, 0.0  # one point of the ffd alone
        self.assertIsNone(back.back(rows))

    def test_too_wide_is_not_told(self):
        self.assertIsNone(self.keyed([LINEAR] * 3, (3, 3, 3)).told([40.0] * 3))

    def test_one_changed_since_is_read_as_none(self):
        keys = self.keyed([SPLINE] * 3, (2, 2, 2))
        told = keys.told()
        held = self.held(told)
        held.points[21] = (0.0, 0.0, 0.9)
        self.assertIsNone(ptk.LatticeKeys.read(keys.said(told), held))
        held = self.held(told)
        held.reach = 2, 2, 2
        self.assertIsNone(ptk.LatticeKeys.read(keys.said(told), held))
        self.assertIsNone(ptk.LatticeKeys.read({}, self.held(told)))


if __name__ == "__main__":
    unittest.main()

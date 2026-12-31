#!/usr/bin/python
# coding=utf-8
"""SceneCrossing: a scene's world told in another's and back, by one rule."""

import itertools
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pythontk import MathUtils, SceneCrossing  # noqa: E402
from pythontk import Quaternion as Q  # noqa: E402
from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify

ORDERS = tuple("".join(order) for order in itertools.permutations("xyz"))
UNITS = (*MathUtils.LENGTH_UNIT_FACTORS, 0.0254, 3.0)


def product(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(len(b))) for c in range(len(b[0]))] for r in range(len(a))]


class SceneCrossingTest(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(7)

    def every(self, holds):
        """Whether *holds* does of the crossing between each two axes and each two units."""
        for ends in itertools.product("yz", UNITS, "yz", UNITS):
            with self.subTest(ends=ends):
                holds(SceneCrossing(*ends))

    def row(self, size=1.0):
        return tuple(self.rng.uniform(-size, size) for _ in range(3))

    def assertNear(self, got, want, within):
        off = RigVerify.worst(abs(a - b) for x, y in zip(got, want) for a, b in zip(x, y))
        self.assertLessEqual(off, within, f"{got} != {want}")

    # ------------------------------------------------------------ there and back
    def test_the_way_back_undoes_every_part_of_it(self):
        def holds(crossing):
            back, place = crossing.back, self.row(1000.0)
            self.assertNear([back.point(crossing.point(place))], [place], 1e-12 * 1000.0)
            self.assertEqual(back.way(crossing.way(place)), place)
            self.assertNear(product(back.matrix, crossing.matrix), [[float(r == c) for c in range(4)] for r in range(4)], 1e-12)
            self.assertEqual([back.order(crossing.order(order)) for order in ORDERS], list(ORDERS))
            for letter in "xyz":
                (there, sign), (home, again) = crossing.axis(letter), back.axis(crossing.axis(letter)[0])
                self.assertEqual((home, sign * again), (letter, 1.0), there)
            self.assertEqual([a + b for a, b in zip(crossing.stand, back.stand)], [0.0, 0.0, 0.0])

        self.every(holds)

    def test_a_root_s_turn_is_one_whichever_side_of_it_the_change_stands(self):
        """``T R = R' T``: the change after a root's own angles, or before them, each about
        the axis its own lands on."""
        for crossing, order in itertools.product((SceneCrossing(), SceneCrossing().back), ORDERS):
            with self.subTest(up=crossing.up, order=order):
                angles = self.row(360.0)
                own = Q.to_matrix(Q.from_euler(order, angles))
                landed = Q.to_matrix(Q.from_euler(crossing.order(order), crossing.way(angles)))
                self.assertNear(product(crossing.turn, own), product(landed, crossing.turn), 1e-12)

    # ------------------------------------------------------------ the numbers
    def test_a_y_up_scene_in_centimeters_stands_z_up_in_meters(self):
        crossing = SceneCrossing("y", "cm")
        self.assertEqual(crossing.point((100.0, 200.0, 300.0)), (1.0, -3.0, 2.0))
        self.assertEqual(crossing.turn, ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))
        self.assertEqual(crossing.matrix[1], (0.0, 0.0, -0.01, 0.0))
        self.assertEqual([crossing.axis(a) for a in "xyz"], [("x", 1.0), ("z", 1.0), ("y", -1.0)])
        self.assertEqual((crossing.order("xyz"), crossing.order("ZXY")), ("xzy", "yxz"))

    def test_its_parts_are_one_turn_and_one_size(self):
        def holds(crossing):
            place, size = self.row(10.0), crossing.scale
            moved = product(crossing.matrix, [[v] for v in (*place, 1.0)])
            self.assertNear([[row[0] for row in moved[:3]]], [crossing.point(place)], 1e-12 * max(1.0, 10.0 * size))
            self.assertNear(Q.to_matrix(Q.from_euler("xyz", crossing.stand)), crossing.turn, 1e-15)
            self.assertFalse([v for row in (*crossing.turn, *crossing.matrix) for v in row if not v and math.copysign(1.0, v) < 0.0])

        self.every(holds)

    def test_a_unit_is_a_word_of_the_one_length_table_or_its_meters(self):
        for word, centimeters in MathUtils.LENGTH_UNIT_FACTORS.items():
            self.assertEqual(SceneCrossing("y", word).scale, centimeters / 100.0, word)
            self.assertEqual(SceneCrossing("y", centimeters / 100.0).scale, centimeters / 100.0, word)

    def test_what_no_scene_stands_on_or_measures_by_is_refused_by_its_name(self):
        for said, word in ((("x",), "'x'"), (("y", "furlong"), "furlong"), (("y", 0.0), "0.0")):
            with self.assertRaisesRegex(ValueError, word):
                SceneCrossing(*said)


if __name__ == "__main__":
    unittest.main()

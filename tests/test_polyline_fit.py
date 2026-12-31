# !/usr/bin/python
# coding=utf-8
"""PolylineFit: a shaky line comes out as the straight sides, curves and corners it was meant to be."""

import importlib.util
import os
import unittest

import numpy as np

import pythontk as ptk


def rounded(corners, radii, step=0.05):
    """A polygon's outline with a radius at each corner, densely."""
    c, n, ends, out = np.array(corners, dtype=float), len(corners), [], []
    for i, r in enumerate(radii):
        u, v = c[i - 1] - c[i], c[(i + 1) % n] - c[i]
        u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
        half = np.arccos(u @ v) / 2
        ends.append((c[i] + u * r / np.tan(half), c[i] + v * r / np.tan(half), c[i] + (u + v) / np.linalg.norm(u + v) * r / np.sin(half)))
    for i, r in enumerate(radii):
        p, q, m = ends[i]
        if r:
            a = np.arctan2(*(p - m)[::-1])
            by = (np.arctan2(*(q - m)[::-1]) - a + np.pi) % (2 * np.pi) - np.pi
            t = a + by * np.linspace(0, 1, int(abs(by) * r / step), endpoint=False)
            out.append(m + r * np.c_[np.cos(t), np.sin(t)])
        to = ends[(i + 1) % n][0]
        k = int(np.linalg.norm(to - q) / step)
        out.append(q + (to - q) * np.linspace(0, 1, k, endpoint=False)[:, None])
    return np.concatenate(out)


def shaky(line, by=0.25, seed=3, blunt=1.0):
    """The line as it is read off a picture: in pixel steps, its corners rounded, a slow wobble on it."""
    every = line[::8]
    n, r = len(every), np.random.default_rng(seed)
    reach = np.exp(-0.5 * (np.arange(-9, 10) / (blunt / 0.4)) ** 2)
    soft = sum(w * np.roll(every, k, axis=0) for w, k in zip(reach / reach.sum(), range(-9, 10)))
    slow = r.normal(size=(n, 2))
    slow = sum(np.roll(slow, k, axis=0) for k in range(8)) / np.sqrt(8)
    return np.round(soft * 2 + 0.6 * slow * by) / 2


def far(line, truth):
    """How far each place of a line is from the true one."""
    return np.concatenate([np.linalg.norm(truth[None] - part[:, None], axis=2).min(1) for part in np.array_split(line, max(len(line) // 200, 1))])


def turning(line):
    """How much a closed line turns in all, in degrees: 360 for a shape without a dent or a wobble."""
    way = np.diff(np.r_[line, line[:2]], axis=0)[::3]
    angle = np.arctan2(way[:, 1], way[:, 0])
    return float(np.degrees(np.abs((np.diff(np.r_[angle, angle[:1]]) + np.pi) % (2 * np.pi) - np.pi).sum()))


@unittest.skipUnless(importlib.util.find_spec("scipy") or os.environ.get("CI"), "scipy not installed")
class PolylineFitTest(unittest.TestCase):
    SLAT = [(10, 10), (150, 16), (146, 44), (16, 38)]

    def test_straight_sides_are_straight_and_corners_sharp(self):
        fit = ptk.Polyline.fit(shaky(rounded(self.SLAT, [0] * 4)), closed=True)
        told = fit.corners()
        self.assertEqual((len(fit.sharp), len(told), set(told[:, 2])), (4, 4, {0.0}))
        for corner in self.SLAT:  # where the sides cross, though the line was blunt there
            self.assertLess(np.linalg.norm(told[:, :2] - corner, axis=1).min(), 0.6)

    def test_a_round_corner_keeps_its_radius(self):
        truth = rounded([(10, 10), (150, 16), (146, 86), (16, 80)], [9] * 4)
        fit = ptk.Polyline.fit(shaky(truth), closed=True)
        told = fit.corners(stray=0.8)
        self.assertEqual(fit.sharp, [])
        self.assertLess(far(fit.places, truth).max(), 0.7)
        radii = told[(told[:, 2] > 0) & np.isfinite(told[:, 2]), 2]
        self.assertEqual(len(radii), 4, told)
        self.assertLess(np.abs(radii - 9).max(), 2.5)

    def test_a_long_slow_curve_and_a_disc_do_not_wobble(self):
        t = np.linspace(0, 2 * np.pi, 9000, endpoint=False)
        for a, b in ((40, 40), (90, 35)):
            truth = np.c_[100 + a * np.cos(t), 60 + b * np.sin(t)]
            line = shaky(truth)
            fit = ptk.Polyline.fit(line, closed=True)
            with self.subTest(a=a, b=b):
                self.assertGreater(turning(line), 500)
                self.assertLess(turning(fit.places), 390)
                self.assertLess(far(fit.places, truth).max(), 0.7)
                self.assertTrue(np.isinf(fit.corners()[:, 2]).all())

    def test_a_moving_average_rounds_the_corner_this_keeps(self):
        line = shaky(rounded(self.SLAT, [0] * 4))
        average = np.array(ptk.Polyline.smooth([(*p, 0.0) for p in line.tolist()], 15))[:, :2]
        corner = np.array([self.SLAT[1]], dtype=float)
        kept = ptk.Polyline.fit(line, closed=True).places
        self.assertLess(far(corner, kept).max(), 0.6)
        self.assertGreater(far(corner, average).max(), 1.0)

    def test_an_open_line_keeps_its_ends_and_its_bend(self):
        truth = np.r_[np.linspace((0, 0), (60, 0), 1200), np.linspace((60, 0), (90, 40), 1000)]
        line = np.round(truth[::10] * 2) / 2
        told = ptk.Polyline.fit(line).corners()
        self.assertEqual(len(told), 3)
        self.assertLess(np.abs(told[:, :2] - [(0, 0), (60, 0), (90, 40)]).max(), 0.8)

    def test_more_smoothing_takes_a_larger_wobble_out(self):
        x = np.linspace(0, 200, 800)
        line = np.c_[x, 0.9 * np.sin(x / 5)]
        self.assertGreater(len(ptk.Polyline.fit(line, smooth=1).corners()), 6)
        self.assertEqual(len(ptk.Polyline.fit(line, smooth=8).corners()), 2)

    def test_no_smoothing_is_the_line_itself(self):
        line = [(0, 0), (5, 1), (10, 0)]
        fit = ptk.Polyline.fit(line, smooth=0)
        self.assertEqual(fit.places.tolist(), [[0, 0], [5, 1], [10, 0]])
        self.assertEqual(fit.corners()[:, 2].tolist(), [0, 0, 0])

    def test_too_few_places_are_refused(self):
        with self.assertRaises(ValueError):
            ptk.Polyline.fit([(0, 0), (1, 1)], closed=True)


if __name__ == "__main__":
    unittest.main()

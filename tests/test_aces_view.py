# !/usr/bin/python
# coding=utf-8
"""``AcesView``: scene light as the ACES 1.0 SDR view shows it, and back."""

import unittest

import pythontk as ptk


class AcesViewTest(unittest.TestCase):
    #: ``(a color in ACEScg, what the view shows)``, read of OpenColorIO 2.4
    #: (ACEScg to *ACES 1.0 SDR-video (sRGB)*).
    TRUTH = (
        ((0, 0, 0), (0.0, 0.0, 0.0)),
        ((1, 0, 0), (0.959399, 0.0, 0.0)),
        ((0, 1, 0), (0.0, 0.849945, 0.0)),
        ((0, 0, 1), (0.0, 0.0, 0.852412)),
        ((1, 1, 1), (0.811975, 0.811975, 0.811975)),
        ((0.18, 0.18, 0.18), (0.355952, 0.355953, 0.355953)),
        ((0.2, 0.5, 0.8), (0.0, 0.665072, 0.77731)),
        ((16, 16, 16), (0.999741, 0.999741, 0.999741)),
        ((0.001, 0.001, 0.001), (0.0, 0.0, 0.0)),
        ((0.9, 0.35, 0.05), (0.891738, 0.517605, 0.027491)),
        ((0.008951, 0.150285, 0.030187), (0.0, 0.32701, 0.024705)),
        ((0.260423, 0.318333, 0.001829), (0.440212, 0.520432, 0.0)),
        ((0.008656, 9.606813, 0.076042), (0.0, 1.0, 0.462021)),
        ((2.217409, 0.080429, 0.359975), (1.0, 0.0, 0.56941)),
        ((0.004004, 0.346292, 2.966069), (0.0, 0.562056, 0.967527)),
        ((0.021628, 2.158517, 0.056718), (0.0, 0.953393, 0.0)),
        ((0.555526, 0.716043, 0.380238), (0.648826, 0.750624, 0.556629)),
    )

    def test_what_is_shown(self):
        for light, shown in self.TRUTH:
            with self.subTest(light):
                for a, b in zip(ptk.AcesView.shown(light), shown):
                    self.assertAlmostEqual(a, b, delta=0.02 / 255)

    def test_the_way_back(self):
        """What a screen shows is what the scene color found for it is shown as; of the few it shows
        none as, the same a shade darker."""
        steps, darker = (0.0, 0.05, 0.3, 0.7, 0.95, 1.0), 0
        for shown in [(r, g, b) for r in steps for g in steps for b in steps]:
            light = ptk.AcesView.scene(shown)
            self.assertTrue(all(v >= 0.0 for v in light), shown)
            got = ptk.AcesView.shown(light)
            part = max(got) / max(shown) if any(shown) else 1.0
            for a, b in zip(got, shown):
                self.assertAlmostEqual(a, part * b, delta=2e-6, msg=shown)
            if part < 1.0 - 1e-6:
                self.assertTrue(shown[1] >= 0.95 and shown[2] <= 0.3 and part > 0.95, (shown, part))
                darker += 1
        self.assertTrue(darker)
        self.assertEqual([round(v * 255) for v in ptk.AcesView.shown(ptk.AcesView.scene((1.0, 1.0, 0.0)))], [244, 244, 0])


if __name__ == "__main__":
    unittest.main()

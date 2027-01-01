# coding=utf-8
"""``SceneUnit``: the unit a scene is worked in crosses to another app's scene and comes back;
``SceneImage``: so does the size of its image; ``SceneColors``: and how its colors are managed.
Added: 2026-12-23"""

import itertools
import unittest

import pythontk as ptk

#: An app's that starts in centimeters.
ONE = ptk.SceneUnit("cm", frozenset(ptk.MathUtils.LENGTH_UNIT_FACTORS))
#: Another's, which starts in meters, has units the first has not, and no yard.
OTHER = ptk.SceneUnit("m", frozenset(("km", "m", "cm", "mm", "mi", "ft", "in", "thou", "none")))


class TestSceneUnit(unittest.TestCase):
    def crosses(self, there, here, unit):
        """*unit*, a scene's of the app *there*, to a scene of the app *here*: its unit, and the
        unit it is again on the way back."""
        said = there.says(unit)
        got, kept = here.given(said), here.rides(said)
        back = here.says(got, kept)
        return got, there.given(back)

    def test_each_comes_back_as_it_was(self):
        for (there, here), units in zip(itertools.permutations((ONE, OTHER)), (ONE.has, OTHER.has)):
            for unit in sorted(units):
                with self.subTest(unit=unit, default=there.default):
                    self.assertEqual(self.crosses(there, here, unit)[1], unit)

    def test_what_both_have_is_itself_and_a_new_scenes_is_a_new_scenes(self):
        for unit, got in (("in", "in"), ("ft", "ft"), ("mm", "mm"), ("m", "m"), ("cm", "m"), ("yd", "m")):
            with self.subTest(unit=unit):
                self.assertEqual(self.crosses(ONE, OTHER, unit)[0], got)
        for unit, got in (("in", "in"), ("cm", "cm"), ("m", "cm"), ("thou", "cm"), ("none", "cm")):
            with self.subTest(unit=unit):
                self.assertEqual(self.crosses(OTHER, ONE, unit)[0], got)

    def test_only_what_would_be_lost_rides(self):
        self.assertEqual([unit for unit in sorted(ONE.has) if OTHER.rides(ONE.says(unit))], ["m", "yd"])
        self.assertEqual([unit for unit in sorted(OTHER.has) if ONE.rides(OTHER.says(unit))], ["cm", "none", "thou"])

    def test_a_unit_picked_since_is_the_one_it_has(self):
        kept = OTHER.rides("yd")
        self.assertEqual((OTHER.says("m", kept), OTHER.says("ft", kept)), ("yd", "ft"))


class TestSceneImage(unittest.TestCase):
    """Added: 2026-12-24"""

    ONE, OTHER = ptk.SceneImage("960x540"), ptk.SceneImage("1920x1080")

    def test_each_comes_back_as_it_was(self):
        for there, here in itertools.permutations((self.ONE, self.OTHER)):
            for size in ("960x540", "1920x1080", "1080x1920", "720x576x1.06667"):
                with self.subTest(size=size, default=there.default):
                    said = there.says(size)
                    got, kept = here.given(said), here.rides(said)
                    self.assertEqual(got, size if said else here.default)
                    self.assertEqual(there.given(here.says(got, kept)), size)
                    self.assertEqual(here.says("640x480", kept), "640x480")  # picked since

    def test_a_word_says_a_pixel_that_is_not_square(self):
        for sizes, word in (((1080, 1920, 1.0), "1080x1920"), ((720.0, 576.0, 16 / 15), "720x576x1.06667"), ((8, 8, 1.0 - 6e-8), "8x8")):
            with self.subTest(word=word):
                self.assertEqual(ptk.SceneImage.word(*sizes), word)
                self.assertEqual(ptk.SceneImage.sizes(word)[:2], tuple(map(int, sizes[:2])))
                self.assertAlmostEqual(ptk.SceneImage.sizes(word)[2], sizes[2], 4)


class TestSceneColors(unittest.TestCase):
    """Added: 2026-12-30"""

    def test_only_what_a_new_scene_holds_otherwise_is_said(self):
        colors = ptk.SceneColors({"managed": True, "view": "Film", "space": "Wide"})
        for said in (None, {"managed": False}, {"view": "Raw", "space": "Narrow"}):
            with self.subTest(said=said):
                self.assertEqual(colors.says(colors.given(said)), said)
        self.assertIsNone(colors.says({"managed": True}))  # one that says less of itself


if __name__ == "__main__":
    unittest.main()

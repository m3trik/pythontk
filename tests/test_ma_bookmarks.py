# !/usr/bin/python
# coding=utf-8
"""The Time Slider bookmarks of a ``.ma``, read and written (:class:`pythontk.MaBookmarks`)."""

import unittest

from pythontk import MaBookmarks, MaEval, MaText

#: As Maya 2025 writes one, and one with nothing said.
SAID = b"""//Maya ASCII 2025ff04 scene
requires maya "2025ff04";
requires -nodeType "timeSliderBookmark" "timeSliderBookmark" "Version 1.0, unsupported - cut 202409190718";
currentUnit -l centimeter -a degree -t film;
createNode transform -n "shot";
createNode timeSliderBookmark -n "walk";
\tsetAttr ".nm" -type "string" "Walk A";
\tsetAttr ".c" -type "float3" 1 0.5 0 ;
\tsetAttr ".tst" 5;
\tsetAttr ".tsp" 13;
\tsetAttr ".prty" 2;
createNode timeSliderBookmark -n "bare";
"""
WALK = {"name": "Walk A", "start": 5.0, "stop": 13.0, "color": (1.0, 0.5, 0.0), "priority": 2, "camera": None}


class TestMaBookmarks(unittest.TestCase):
    def read(self, text):
        return MaBookmarks.read(text, MaEval(text))

    def test_a_bookmark_is_read_as_maya_says_it(self):
        bare = {"name": "bare", "start": 0.0, "stop": 0.0, "color": (1.0, 0.0, 0.0), "priority": 0, "camera": None}
        self.assertEqual(self.read(MaText.parse(SAID)), [bare, WALK])

    def test_what_is_written_reads_back(self):
        text = MaText.parse(SAID.split(b"createNode timeSliderBookmark")[0])
        (camera,) = text.find("shot")
        MaBookmarks.write(text, [WALK, {"name": "2 hits!", "start": 7}, {"name": "cut", "start": 9, "camera": camera}])
        rows = self.read(text)
        self.assertEqual(rows[0], WALK)
        self.assertEqual(rows[1], {"name": "2 hits!", "start": 7.0, "stop": 7.0, **MaBookmarks.PLAIN, "camera": None})
        self.assertIs(rows[2]["camera"], camera)


if __name__ == "__main__":
    unittest.main()

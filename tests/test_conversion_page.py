# !/usr/bin/python
# coding=utf-8
"""The scene conversion page (``docs/reference/formats/scene_conversion.md``) held to the converter:
each mark a converted Maya file may carry is told there, and each it tells is one."""

import os
import re
import unittest

import pythontk as ptk

PAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "reference", "formats", "scene_conversion.md")


class TestConversionPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(PAGE, encoding="utf-8") as file:
            cls.page = file.read()

    def table(self, head: str) -> set:
        """The code words of the first column of the table whose first column is *head*."""
        rows = self.page.split(f"| {head} |", 1)[1].split("\n\n", 1)[0].splitlines()[2:]
        return {word for row in rows for word in re.findall(r"`(\w+)`", row.split("|")[1])}

    def test_the_marks_on_a_maya_node_are_the_converters(self):
        self.assertEqual(self.table("On a Maya node"), set(ptk.MaNodes.MARKS))

    def test_mayas_own_that_ride_by_name_are_told(self):
        own = {ptk.MaNodes.AXIS, ptk.MaNodes.ORIENT, ptk.MaNodes.ASIDE, *ptk.MaNodes.CARRIED, *ptk.MaNodes.APART, *ptk.MaNodes.LOCATOR, *(name for names in ptk.MaNodes.HIDES.values() for name in names)}
        self.assertEqual({name for name in own if f"`{name}`" not in self.page}, set())


if __name__ == "__main__":
    unittest.main()

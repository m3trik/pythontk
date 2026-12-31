# coding=utf-8
"""The marks the converter writes where the other app's reader would land a thing otherwise, as the page that maps
the one app to the other names them (``docs/reference/formats/scene_conversion.md``): a check that each has a scene
that brings it about (``test_maya_scene_trip.py``, ``test_blender_scene_trip.py``)."""

import re
from pathlib import Path
from typing import Dict, Iterable, List


class Marks:
    PAGE = Path(__file__).resolve().parents[1] / "docs" / "reference" / "formats" / "scene_conversion.md"
    #: ``{a mark: why no scene of the trips brings it about, and what holds it instead}``.
    NEVER: Dict[str, str] = {}

    @classmethod
    def on(cls, what: str) -> List[str]:
        """The marks on *what*, as the head of their table says it (``a Maya node``, ``a Blender object``)."""
        page = cls.PAGE.read_text(encoding="utf-8")
        table = page[page.index(f"| On {what}") :].partition("\n\n")[0]
        return [mark for row in table.splitlines()[2:] for mark in re.findall(r"`(\w+)`", row.split(" | ")[0])]

    @classmethod
    def unmet(cls, what: str, met: Iterable[str]) -> List[str]:
        """Those on *what* no scene has, of what the scenes have *met*; and each of :data:`NEVER` one has."""
        met = set(met)
        return [mark for mark in cls.on(what) if (mark in met) == (mark in cls.NEVER)]

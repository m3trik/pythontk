# !/usr/bin/python
# coding=utf-8
"""The Time Slider bookmarks of a ``.ma`` (:class:`MaBookmarks`)."""

from typing import Any, Dict, Iterable, List, Mapping

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_text import MaText


class MaBookmarks:
    """Maya's *Time Slider Bookmarks*: a name and a color over a range of frames, each a node of
    its own.

    One in between is a row: its ``name``, its ``start`` and ``stop`` (frames), its ``color``
    and ``priority``, and the ``camera`` node a marker of another app switches to there, which
    Maya keeps by a link (:attr:`CAMERA`) and does nothing with; ``None`` for one of Maya's own.

    Example:
        >>> MaBookmarks.read(text, values)
        [{"name": "Walk", "start": 5.0, "stop": 13.0, "color": (1.0, 0.5, 0.0), "priority": 2, "camera": None}]
    """

    NODE = "timeSliderBookmark"
    #: What a bookmark is colored and ranked by where nobody said.
    PLAIN = {"color": (1.0, 0.0, 0.0), "priority": 0}
    CAMERA = "camera"

    @classmethod
    def read(cls, text: MaText, values: MaEval) -> List[Dict[str, Any]]:
        """Each bookmark of *text*, by where it starts."""
        rows = []
        for node in [node for node in text.nodes.values() if node.type == cls.NODE]:
            start, stop = (round(values.number(node, plug) / values.unit(node, plug), 6) for plug in ("timeRangeStart", "timeRangeStop"))
            linked = values.source(node, cls.CAMERA) if cls.CAMERA in node.added else None
            rows.append(
                {
                    "name": values.get(node, "name") or node.name,
                    "start": start,
                    "stop": stop,
                    "color": tuple(round(float(part), 6) for part in values.get(node, "color")),
                    "priority": int(values.number(node, "priority")),
                    "camera": linked[0] if linked is not None else None,
                }
            )
        return sorted(rows, key=lambda row: (row["start"], row["name"]))

    @classmethod
    def write(cls, text: MaText, rows: Iterable[Mapping[str, Any]]) -> None:
        """Make a bookmark of each of *rows* in *text*; what a row does not say is Maya's own."""
        for row in rows:
            node = text.make(cls.NODE, text.spelled(row["name"]) or cls.NODE)
            text.put(node, "nm", str(row["name"]), kind="string")
            text.put(node, "c", *row.get("color", cls.PLAIN["color"]))
            text.put(node, "tst", float(row["start"]))
            text.put(node, "tsp", float(row.get("stop", row["start"])))
            text.put(node, "prty", int(row.get("priority", cls.PLAIN["priority"])))
            if row.get("camera") is not None:
                text.link(node, cls.CAMERA, {0: row["camera"]})


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

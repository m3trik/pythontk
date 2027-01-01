# !/usr/bin/python
# coding=utf-8
"""``IssueMark``: one place in a result, and what is wrong there.

The record :class:`~pythontk.core_utils.review.issue_review.IssueReview` is made of. An agent or a
person marks what they see; what a check reports becomes a mark that is only suggested. A plain
typed payload (:class:`~pythontk.core_utils.schema_spec.SchemaSpec`), so a review is one JSON file.
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Set, Union

from pythontk.core_utils.operation_catalog.outcome import Issue
from pythontk.core_utils.schema_spec import SchemaSpec

_field = SchemaSpec.spec_field


def _box_errors(box: Any) -> List[str]:
    """Why *box* is none: a low corner, then a high one, with some width along every axis."""
    if not box:
        return []
    numbers = isinstance(box, (list, tuple)) and all(
        isinstance(v, (int, float)) and math.isfinite(v) for v in box
    )
    half = len(box) // 2 if numbers else 0
    if not numbers or len(box) not in (4, 6) or not all(low < high for low, high in zip(box[:half], box[half:])):
        return [f"a box is its low corner, then its high one: 4 numbers in a picture, 6 in space, not {box!r}"]
    return []


@dataclass
class IssueMark(SchemaSpec):
    """One place, and what is wrong there (see the module docstring)."""

    TYPED = True

    #: How much of the smaller of two boxes lies in the other where both are one place.
    SAME = 0.3

    #: ``suggested``: a finder's word, nobody has looked. ``held``: the same, of a kind whose
    #: suggestions mostly proved wrong. ``open``: a fault. ``back``: one that was fixed and is there
    #: again. ``fixed``. ``rejected``: no fault, by who looked. ``right``: a place that is as it should be.
    STATES = ("suggested", "held", "open", "back", "fixed", "rejected", "right")

    #: The common kinds of fault, and what each says. A review adds its own beside them. Those with a
    #: dot are codes a check of ours reports by, so one fault has one name whoever finds it.
    KINDS = {
        "nothing": "stands where the source shows nothing",
        "facing": "the surface faces another way",
        "missing": "something of the source is not there",
        "extra": "something the source does not have",
        "moved": "the right shape in the wrong place",
        "swapped": "goes in where it should stand out, or stands out where it should go in",
        "form": "built from the wrong basic shape: another size does not make it right",
        "split": "one feature built as several, or several as one",
        "joint": "two shapes meet in a hard line where the source runs on smoothly",
        "sliced": "ends in a hard edge where the source rolls over round",
        "worse": "farther from the source than the version last kept",
        "shape": "the right basic shape with another outline than the source's",
        "proportion": "too long, wide or deep for the rest",
        "soft": "an edge that should be sharp is not",
        "wavy": "a line or a face that should be straight is not",
        "choppy": "a round or a beveled edge broken into uneven facets",
        "mesh.stacked": "pieces run through each other, so faces lie buried",
        "mesh.crossed": "one piece runs through itself, so its inside shows",
        "mesh.open": "the skin has open edges",
        "mesh.crowded": "edges that more than two faces share",
        "mesh.needles": "triangles too thin to show",
        "mesh.dense": "more triangles than the shape needs",
        "mesh.pieces": "more pieces than it is meant to be",
    }

    #: The kinds no size, place or edge puts right: what they mark is built another way. So they are
    #: looked for in the first draft and settled first; a size tuned before is work thrown away.
    REBUILD = ("missing", "extra", "swapped", "form", "split")

    id: int = _field(help="Its number in the review, which its pictures carry too.", default=0, example=12)
    kind: str = _field(
        help="The kind of fault: a common one, one the review added, or a check's code. Empty where all is right.",
        default="",
        example="swapped",
    )
    state: str = _field(help="What became of it.", choices=STATES, default="open", example="open")
    note: str = _field(help="What is wrong, in words.", default="", example="the fins stand out")
    severity: str = _field(
        help="How bad it is, as a check says it.", choices=Issue.SEVERITIES, default="error", example="warning"
    )
    box: List[float] = _field(
        help="Where: the low corner, then the high one, in the picture's pixels (4) or in space (6).",
        default_factory=list,
        validate=_box_errors,
        example=[326, 1002, 384, 1062],
    )
    on: str = _field(help="The object or the picture it is in.", default="", example="front photo")
    version: str = _field(help="The version of the result it was seen in.", default="", example="v3")
    why: str = _field(help="Why it was rejected.", default="", example="only a shadow")
    found: Dict[str, List[str]] = _field(
        help="Who suggested this place, and as which kinds, by finder.",
        default_factory=dict,
        example={"ShapeCheck": ["shape.turned"]},
    )
    seen: List[Dict[str, Any]] = _field(
        help="What each later version showed there: its name, and whether the fault still was.",
        default_factory=list,
        example=[{"version": "v4", "there": False}],
    )

    def __post_init__(self):
        if hasattr(self.box, "__iter__"):  # numpy's numbers are written as plain ones
            self.box = [v.item() if hasattr(v, "item") else v for v in self.box]

    @classmethod
    def of(cls, found: Union["IssueMark", Issue]) -> "IssueMark":
        """A finder's find as a mark: one it made itself, or what any check of ours reports."""
        if isinstance(found, Issue):
            return cls(kind=found.code, note=found.message, on=found.location or "", severity=found.severity)
        return cls.from_dict(found.to_dict())

    @property
    def fault(self) -> bool:
        """Whether someone judged it a fault, fixed since or not."""
        return self.state in ("open", "back", "fixed")

    @property
    def sound(self) -> bool:
        """Whether someone judged the place to be right."""
        return self.state in ("rejected", "right")

    @property
    def suggested(self) -> Set[str]:
        """Every kind a finder suggested it as."""
        return {kind for kinds in self.found.values() for kind in kinds}

    @property
    def versions(self) -> Set[str]:
        """The versions it was seen in."""
        return {self.version, *(look["version"] for look in self.seen if look["there"])}

    @property
    def place(self) -> str:
        """Where it is, in words: ``front photo (326, 1002, 384, 1062)``."""
        spot = ", ".join(f"{v:.0f}" if v == int(v) else f"{v:.4g}" for v in self.box)
        return " ".join(part for part in (self.on, f"({spot})" if spot else "") if part)

    def meets(self, other: "IssueMark") -> bool:
        """Whether both are of one place: boxes that lie on each other. A whole object is no place, so
        two marks without a box meet only where they name the same object and the same kind of fault."""
        if len(self.box) != len(other.box):
            return False
        if self.box:
            if self.on and other.on and self.on != other.on:
                return False
            half, share = len(self.box) // 2, 1.0
            sizes = [1.0, 1.0]
            for axis in range(half):
                low, high = max(self.box[axis], other.box[axis]), min(self.box[axis + half], other.box[axis + half])
                share *= max(0.0, high - low)
                for index, box in enumerate((self.box, other.box)):
                    sizes[index] *= box[axis + half] - box[axis]
            return share > self.SAME * min(sizes)
        mine, its = {self.kind, *self.suggested}, {other.kind, *other.suggested}
        return self.on == other.on and ("" in mine | its or bool(mine & its))

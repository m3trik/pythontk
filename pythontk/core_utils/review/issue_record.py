# !/usr/bin/python
# coding=utf-8
"""``IssueRecord``: how often what a finder suggests was right.

A finder (a check, a detector) only suggests; an agent or a person judges. What they judged is kept
in the reviews themselves, so the record is no second copy: it is read from them. Two things follow
from it, and both improve a finder with use:

- **A kind that keeps proving wrong is held back** (:meth:`IssueRecord.holds`), finder by finder, and
  is told again once its cases say otherwise.
- **A finder that was changed is tried on every case judged before** (:meth:`IssueRecord.score`), and
  takes the old one's place only where it is better (:meth:`IssueScore.better_than`). Give it a new
  name then: its record starts afresh.

It does not tune a finder by itself. That was tried on real suggestions (a cutoff learned from their
size and strength, a memory of places, a weighing of all measurements), judged on versions it had not
seen: none did better than chance.
"""

from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Set, Tuple

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.core_utils.review.issue_mark import IssueMark


class IssueTrust(NamedTuple):
    """What became of one kind of one finder's suggestions."""

    finder: str
    kind: str
    #: Faults, named as they were judged.
    right: int = 0
    #: Faults, judged to be of another kind: worth the look all the same.
    renamed: int = 0
    #: No faults.
    wrong: int = 0
    #: Faults of this kind, in versions it looked at, that no suggestion of its own stood for.
    missed: int = 0

    @property
    def judged(self) -> int:
        """Its suggestions somebody looked at."""
        return self.right + self.renamed + self.wrong

    @property
    def share(self) -> Optional[float]:
        """How many of those were faults, from 0 to 1; ``None`` where nobody looked yet."""
        return (self.right + self.renamed) / self.judged if self.judged else None


class IssueScore(NamedTuple):
    """One finder tried on what was judged before (:meth:`IssueRecord.score`)."""

    #: The faults on record, how many of them it finds, and how many of those by their kind.
    faults: int
    met: int
    named: int
    #: The places on record that are right, and how many of them it calls wrong.
    sound: int
    alarms: int
    #: All it said, which is what there is to look at.
    said: int
    #: The versions it could not read.
    unread: List[str]

    def better_than(self, other: "IssueScore") -> bool:
        """Whether it finds more faults with no more false alarms, or as many with fewer.

        Raises:
            ValueError: The two were not tried on the same cases.
        """
        if (self.faults, self.sound, self.unread) != (other.faults, other.sound, other.unread):
            raise ValueError("Two finders are compared on the same cases: one of them could not read them all.")
        return self.met >= other.met and self.alarms <= other.alarms and (self.met, self.alarms) != (other.met, other.alarms)


class IssueRecord(HelpMixin):
    """What some reviews say of the finders that suggested in them (see the module docstring).

    Parameters:
        reviews: The :class:`~pythontk.core_utils.review.issue_review.IssueReview` objects to read.
        enough: The judged suggestions of a kind it takes before the kind can be held back.
        floor: The least share of them that must be faults.
    """

    def __init__(self, reviews: Iterable[Any] = (), enough: int = 10, floor: float = 0.5):
        self.reviews = list(reviews)
        self.enough, self.floor = enough, floor

    @property
    def trusts(self) -> List[IssueTrust]:
        """Every kind of every finder's suggestions, those with the most cases first."""
        counts: Dict[Tuple[str, str], Dict[str, int]] = {}

        def count(finder: str, kind: str, what: str) -> None:
            of = counts.setdefault((finder, kind), {})
            of[what] = of.get(what, 0) + 1

        for review in self.reviews:
            for mark in review.marks:
                if not (mark.fault or mark.sound):
                    continue
                for finder, kinds in mark.found.items():
                    for kind in kinds:
                        count(finder, kind, "wrong" if mark.sound else "right" if kind == mark.kind else "renamed")
                if mark.fault:
                    looked = {run["finder"] for run in review.runs if run["version"] in mark.versions}
                    for finder in looked - set(mark.found):
                        count(finder, mark.kind, "missed")
        found = [IssueTrust(finder, kind, **of) for (finder, kind), of in counts.items()]
        return sorted(found, key=lambda trust: (-trust.judged, trust.finder, trust.kind))

    def trust(self, finder: str, kind: str) -> IssueTrust:
        """What became of *finder*'s suggestions of *kind*."""
        found = (trust for trust in self.trusts if (trust.finder, trust.kind) == (finder, kind))
        return next(found, IssueTrust(finder, kind))

    def held(self, finder: str) -> Set[str]:
        """The kinds of *finder*'s suggestions that proved wrong too often to be told."""
        return {
            trust.kind
            for trust in self.trusts
            if trust.finder == finder and trust.judged >= self.enough and trust.share < self.floor
        }

    def holds(self, finder: str, kind: str) -> bool:
        """Whether *finder*'s suggestions of *kind* proved wrong too often to be told."""
        return kind in self.held(finder)

    def score(self, find: Callable[[str, str], Optional[Iterable[Any]]]) -> IssueScore:
        """Try a finder on everything that was judged. Whatever it says of a place that is right is a
        false alarm, of any kind; a place where that version has a fault too is counted as the fault.

        Parameters:
            find: Given a review's subject and a version of it, what the finder says of that version
                (marks, or issues of our checks); ``None`` where it cannot read it any more.
        """
        faults = met = named = sound = alarms = said = 0
        unread: List[str] = []
        for review in self.reviews:
            judged = [mark for mark in review.marks if mark.fault or mark.sound]
            for version in sorted({version for mark in judged for version in mark.versions}):
                found = find(review.subject, version)
                if found is None:
                    unread.append(f"{review.subject} {version}".strip())
                    continue
                marks = [IssueMark.of(one) for one in found]
                said += len(marks)
                there = [mark for mark in judged if version in mark.versions]
                wrong = [mark for mark in there if mark.fault]
                for mark in there:
                    kinds = {one.kind for one in marks if one.meets(mark)}
                    if mark.fault:
                        faults, met, named = faults + 1, met + bool(kinds), named + (mark.kind in kinds)
                    elif not any(mark.meets(fault) for fault in wrong):
                        sound, alarms = sound + 1, alarms + bool(kinds)
        return IssueScore(faults, met, named, sound, alarms, said, unread)

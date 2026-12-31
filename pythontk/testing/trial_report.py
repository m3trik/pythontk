# !/usr/bin/python
# coding=utf-8
"""What a :class:`~pythontk.testing.trial.Trial` answers."""

from typing import List, NamedTuple

from pythontk.core_utils.operation_catalog.outcome import Issue


class TrialReport(NamedTuple):
    """What a :class:`~pythontk.testing.trial.Trial` found.

    An issue's ``code`` is ``trial.`` and the question, its ``location`` the fewest conditions and options that
    show it. ``error``: a fault. ``info``: the host's own command has it too, or the trial states it as known.
    """

    name: str
    issues: List[Issue]
    scenes: int
    runs: int
    seconds: float

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    def __str__(self) -> str:
        verdict = "ok" if self.ok else "faults"
        lines = [f"{self.name}: {self.scenes} scenes, {self.runs} runs in {self.seconds:.1f} s, {verdict}"]
        for issue in self.issues:
            lines.append(f"  {issue.severity:5} {issue.code[6:]:8} {issue.location}: {issue.message}")
        return "\n".join(lines)

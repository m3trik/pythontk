# !/usr/bin/python
# coding=utf-8
"""What happened to each record of a RigGraph, as whoever let it happen says it.

NO DCC IMPORTS. The planner, the check of what was built (``RigVerify``) and each app's builder
say every loss as one :class:`ReportEntry`, at the place that causes it, so a report cannot drift
from what happened as a list of caveats kept by hand does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Tuple

from pythontk.core_utils.schema_spec import SchemaSpec

_field = SchemaSpec.spec_field


#: Each kind of thing that may happen to a record, and how it reads to someone who decides
#: whether to go on. What a bake keeps warns: its motion holds, and a part of a rig that no
#: longer drives is lost to who edits it.
_SEVERITY: Dict[str, str] = {
    "native": "info",
    "baked": "warn",
    "cyclic": "warn",
    "degraded": "warn",
    "diverged": "warn",
    "cascaded": "warn",
    "unverified": "warn",
    "failed": "error",
}


@dataclass
class ReportData(SchemaSpec):
    """A :class:`ReportEntry` as plain data."""

    TYPED = True

    kind: str = _field(help="What happened.", choices=tuple(_SEVERITY), required=True)
    severity: str = _field(help="How it reads.", choices=("info", "warn", "error"), required=True)
    reason: str = _field(help="Why, in a word a report groups by.", required=True)
    record: str = _field(help="The record it happened to.")
    nodes: List[str] = _field(help="The nodes it touched.")
    detail: Dict[str, Any] = _field(help="What the code that said it adds; for a person.")


@dataclass
class ReportEntry:
    """One thing that happened to one record.

    Example:
        >>> ReportEntry("failed", "not_undone", "rec_001").to_dict()
        {'kind': 'failed', 'severity': 'error', 'reason': 'not_undone', 'record': 'rec_001', 'nodes': []}
    """

    #: The kinds the plan leaves to the bake, before anything is built.
    PLANNED: ClassVar[Tuple[str, ...]] = ("baked", "cyclic")
    #: The kinds that took a built record back.
    DEMOTED: ClassVar[Tuple[str, ...]] = ("failed", "diverged", "cascaded")

    kind: str
    reason: str
    record: Optional[str] = None
    nodes: List[str] = field(default_factory=list)
    detail: Dict[str, Any] = field(default_factory=dict)

    @property
    def severity(self) -> str:
        """``info``, ``warn`` or ``error``, by its kind."""
        return _SEVERITY[self.kind]

    def to_dict(self) -> Dict[str, Any]:
        """Plain-value form (:class:`ReportData`)."""
        out: Dict[str, Any] = {"kind": self.kind, "severity": self.severity, "reason": self.reason}
        if self.record:
            out["record"] = self.record
        out["nodes"] = list(self.nodes)
        if self.detail:
            out["detail"] = self.detail
        return out

# !/usr/bin/python
# coding=utf-8
"""What ONE target can actually build — the capability manifest.

NO DCC IMPORTS. What an op is, is stated once for every target
(:data:`~pythontk.core_utils.engines.rig_graph.rig_ops.OPS`), so a target says only which
it has a builder for and what of one it does NOT build, each with why. A parameter an op
gains is so one every target builds, or names here: ``RigOpWatch`` holds a builder's own
tests to that.

This module owns the QUERY side: given a record, which of the planner's
capability rules does this target fail, and why. The planner owns sequencing
and what a refusal costs; keeping the two apart is what lets a UI ask "could this target
build that?" without planning a whole graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph, RigRecord


@dataclass
class RigCapability:
    """Everything one target can build, as data."""

    target: str
    #: The ops it has a builder for, each by its ``"<shape>/<op>"``.
    builds: Tuple[str, ...] = ()
    #: What it does not build of one of them, and why: ``{op: {what: why}}``, each a channel, a
    #: source's role, a parameter's path (``twist.start``) or a value of one (``twist.distribution=texture``).
    refuses: Dict[str, Dict[str, str]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RigCapability":
        """Build from plain values."""
        return cls(
            target=str(data.get("target", "")),
            builds=tuple(data.get("builds") or ()),
            refuses={op: dict(held) for op, held in (data.get("refuses") or {}).items()},
        )

    def to_dict(self) -> Dict[str, Any]:
        """Plain-value form."""
        return {"target": self.target, "builds": list(self.builds), "refuses": self.refuses}

    def rejects(self, record: RigRecord) -> List[Tuple[str, str]]:
        """Why this target cannot build *record* — the capability rules, in order.

        Kept here because they are questions about a TARGET, not about sequencing: a UI
        can ask them of one record without planning a graph. The planner adds what the graph
        itself says is wrong with the record, and cycles.

        Parameters:
            record (RigRecord): the record to test.

        Returns:
            list: ``(reason, detail)`` pairs, empty when the target can build
                it. ``reason`` is the stable slug a report groups by: ``no_builder``
                or ``refused``. Whether the record is what its op is, is the graph's
                to say (:meth:`RigGraph.faults`).
        """
        row = RigGraph.OPS.get(record.key)
        if row is None or record.key not in self.builds:
            return [("no_builder", record.key)]
        refused = self.refuses.get(record.key)
        if not refused:
            return []
        said = list(record.target.get("channels") or ()) if isinstance(record.target, dict) else []
        said += [source.get("role") for source in record.sources]
        said += [name for path, value in row.said(record) for name in (path, f"{path}={value}")]
        return [("refused", f"{what}: {refused[what]}") for what in dict.fromkeys(map(str, said)) if what in refused]

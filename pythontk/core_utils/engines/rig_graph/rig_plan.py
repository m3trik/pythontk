# !/usr/bin/python
# coding=utf-8
"""Resolve a RigGraph against ONE target into what to build, what to bake, and why.

NO DCC IMPORTS, no side effects. :meth:`RigPlanner.plan` is a pure function of
a :class:`~pythontk.core_utils.engines.rig_graph.rig_model.RigGraph` and a
:class:`~pythontk.core_utils.engines.rig_graph.rig_capability.RigCapability`,
which is what makes a PRE-FLIGHT possible: a consumer can tell a user "12 rigs
will be baked; 3 deformers have no equivalent" before committing to a
ten-minute conversion, with no DCC open and nothing written.

Two rules carry the design:

**Degrade, never break.** What a target cannot build is baked: its motion holds and
its driver is gone, so an exotic rig loses that part and keeps the rest. To bake a
whole rig is no second code path: it is this planner against a target of no builders.

**A half-built node is worse than a baked one.** A node stays procedural only
if EVERY record targeting it was built; if any was not, the node is baked and
the other records on it are demoted with it. That cascades (a demoted record's
other targets bake too), so it is resolved to a fixpoint rather than in one
pass.

Every loss is a :class:`ReportEntry` emitted by the code that causes it, so the
report cannot drift from what actually happened the way a hand-maintained list
of caveats always does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

from pythontk.core_utils.engines.rig_graph.rig_capability import RigCapability
from pythontk.core_utils.engines.rig_graph.rig_model import SCHEMA_VERSION, RigGraph, RigRecord, RigRefusal
from pythontk.core_utils.engines.rig_graph.rig_report import ReportData, ReportEntry
from pythontk.core_utils.schema_spec import SchemaSpec

_field = SchemaSpec.spec_field

@dataclass
class PlanData(SchemaSpec):
    """A :class:`PlanResult` as plain data."""

    TYPED = True

    build: List[str] = _field(help="Record ids to build, in document order.", required=True)
    bake: List[str] = _field(help="Node ids whose motion is baked instead.", required=True)
    verify: List[str] = _field(help="Record ids to measure once built: those that place a node.", required=True)
    report: List[ReportData] = _field(help="What happened to each record.", required=True)


@dataclass
class PlanResult:
    """What a target should do with a graph."""

    #: Record ids to build, in document order.
    build: List[str] = field(default_factory=list)
    #: Node ids whose motion must be baked instead.
    bake: List[str] = field(default_factory=list)
    #: Record ids to measure once built: every one that places a node.
    verify: List[str] = field(default_factory=list)
    report: List[ReportEntry] = field(default_factory=list)

    def counts(self) -> Dict[str, int]:
        """How many records met each outcome — the one-line pre-flight summary.

        Returns:
            dict: kind -> count, omitting kinds that did not occur.
        """
        tally: Dict[str, int] = {}
        for entry in self.report:
            tally[entry.kind] = tally.get(entry.kind, 0) + 1
        return tally

    def to_dict(self) -> Dict[str, Any]:
        """Plain-value form (:class:`PlanData`), as written beside the graph."""
        return {
            "build": self.build,
            "bake": self.bake,
            "verify": self.verify,
            "report": [e.to_dict() for e in self.report],
        }


class RigPlanner:
    """Resolve one :class:`RigGraph` against one :class:`RigCapability`.

    Stateless and side-effect free by design: the same graph and capability
    always yield the same :class:`PlanResult`, so a caller can show the plan
    as a pre-flight, let a user cancel, and re-plan later against a different
    target without re-reading either DCC.
    """

    @classmethod
    def plan(cls, graph: RigGraph, capability: RigCapability) -> PlanResult:
        """Decide what *capability*'s target can build from *graph*.

        Parameters:
            graph (RigGraph): the rig's intent.
            capability (RigCapability): what the target can build.

        Returns:
            PlanResult: records to build, nodes to bake, records to measure, and a report
                entry for every record.

        Raises:
            RigRefusal: *graph* is of another version of the document.
        """
        if graph.version != SCHEMA_VERSION:
            raise RigRefusal(f"a rig graph of version {graph.version}, where this build reads version {SCHEMA_VERSION}")
        cyclic = cls._cyclic_nodes(graph)
        buildable: Dict[str, RigRecord] = {}
        baked: List[str] = []  # what no record may drive now: a node, or one number of it
        report: List[ReportEntry] = []
        considered: List[str] = []  # what the component rule sees
        faults = {record.id: record.params["unread"] for record in graph.records if record.params.get("unread")}
        unread = set(graph.sharing(faults))

        for record in graph.records:
            if record.id in unread:  # a fault of the reader's: the rest of its component stands
                why = [("unread", faults.get(record.id, ""))]
            else:
                considered.append(record.id)
                if any(part in cyclic for part in record.driven_parts()):
                    why = [("cyclic", "")]
                else:
                    why = [("malformed", what) for what in graph.faults(record)] or capability.rejects(record)
            if not why:
                buildable[record.id] = record
                continue
            (reason, detail), also = why[0], [f"{r}:{d}" for r, d in why[1:]]
            said = {"op": record.key, **({"detail": detail} if detail else {}), **({"also": also} if also else {})}
            report.append(ReportEntry("cyclic" if reason == "cyclic" else "baked", reason, record.id, record.target_ids(), said))
            cls._bake(record, baked)

        cls._demote_to_fixpoint(buildable, baked, report)
        cls._demote_components(graph, considered, buildable, baked, report)

        report += [ReportEntry("native", "built", record.id, record.target_ids(), {"op": record.key}) for record in buildable.values()]
        return PlanResult(
            build=list(buildable),
            bake=[part for part in baked if "." not in part],
            # Every build is measured, none trusted. The check measures where a node stands, so
            # what no record places by this one (a skin's points, a number of the node's own)
            # is measured by the records that move it.
            verify=[record.id for record in buildable.values() if record.placed_ids()],
            report=report,
        )

    @staticmethod
    def _bake(record: RigRecord, baked: List[str]) -> None:
        """Add to *baked* what *record* drives, or stands, now that nothing builds it."""
        baked.extend(part for part in (*record.driven_parts(), *record.stood_ids()) if part not in baked)

    @classmethod
    def _demote_components(
        cls,
        graph: RigGraph,
        considered: List[str],
        buildable: Dict[str, RigRecord],
        baked: List[str],
        report: List[ReportEntry],
    ) -> None:
        """The component rule: a rig component is all-or-nothing.

        A component (:meth:`RigGraph.components`) with one record that bakes
        or cycles is baked WHOLE. The records above the baked link would
        drive a bake and the ones below would follow one, so what remained
        would not be a rig but a bake with constraints as clutter -- measured
        on a production module: 119 records built and verified, not one of
        them driving anything an animator could use, because every chain's
        spline IK and auto-bend math had baked underneath them. Runs after the
        node rule; a record it demotes shares every node it bakes with its
        component, so no further fix-point pass is needed.
        """
        why = {e.record: e.reason for e in report if e.record}
        for component in graph.components(considered):
            blockers = [rid for rid in component if rid not in buildable]
            if not blockers or len(blockers) == len(component):
                continue
            for record_id in component:
                record = buildable.pop(record_id, None)
                if record is None:
                    continue
                cls._bake(record, baked)
                report.append(
                    ReportEntry(
                        kind="baked",
                        reason="component",
                        record=record_id,
                        nodes=record.target_ids(),
                        detail={
                            "op": record.key,
                            "blocker": blockers[0],
                            "blocker_reason": why.get(blockers[0], "unknown"),
                            "component": len(component),
                        },
                    )
                )

    @classmethod
    def _demote_to_fixpoint(
        cls,
        buildable: Dict[str, RigRecord],
        baked: List[str],
        report: List[ReportEntry],
    ) -> None:
        """Bake every record left driving a node, or a number of one, that is already baked.

        A node with one baked driver cannot be left partly procedural, and
        demoting a record bakes its OTHER targets too — so this repeats until
        nothing changes rather than sweeping once.
        """
        while True:
            doomed = [
                record
                for record in buildable.values()
                if any(part in baked for part in record.driven_parts())
            ]
            if not doomed:
                return
            for record in doomed:
                del buildable[record.id]
                report.append(
                    ReportEntry(
                        kind="baked",
                        reason="node_baked",
                        record=record.id,
                        nodes=record.target_ids(),
                        detail={
                            "op": record.key,
                            "detail": "another driver of this node could not be built",
                        },
                    )
                )
                cls._bake(record, baked)

    @staticmethod
    def _cyclic_nodes(graph: RigGraph) -> Set[str]:
        """What of its nodes a dependency cycle holds (:meth:`RigGraph.part_of`), found ONCE
        for the whole graph.

        The strongly connected components of the graph's channel edges
        (:meth:`RigGraph.iter_channel_edges`, ``MathUtils.strongly_connected``):
        a cycle is one the channels close, so a piston's
        ends aiming at each other are none. A component of more than one
        channel is a cycle; so is a self-edge. A cycle the rigger MEANT still
        plays once baked — it is only frozen.

        Returns:
            set: the nodes, and the numbers of them, no record may drive procedurally.
        """
        from pythontk.math_utils._math_utils import MathUtils

        edges = list(graph.iter_channel_edges())
        cyclic = {source for source, target in edges if source == target}
        for component in MathUtils.strongly_connected(edges):
            if len(component) > 1:
                cyclic.update(component)
        return {RigGraph.part_of(*held) for held in cyclic}

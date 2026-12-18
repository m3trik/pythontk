# !/usr/bin/python
# coding=utf-8
"""Applying a hand-off manifest's ``rig`` section to a target scene -- the ONE
orchestration both bridges run.

Building a rig on the far side is four steps in a fixed order: plan-and-build,
verify against the source's samples, let the survivors take ownership of their
channels, and say what happened. None of that is DCC-specific -- only the
builder is -- yet mayatk's importer and blendertk's importer each grew their
own copy, 76% identical, which is exactly the drift this engine exists to
prevent: two importers that disagree about what "transferred" means.

A DCC contributes a BUILDER and nothing else. Everything about the order, what
counts as verified, which records survive, and what the log says lives here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Set, Tuple

from pythontk.core_utils.engines.rig_graph.rig_landing import RigLanding
from pythontk.core_utils.engines.rig_graph.rig_model import RigCoverage, RigGraph
from pythontk.core_utils.engines.rig_graph.rig_plan import PlanData
from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify
from pythontk.core_utils.schema_spec import SchemaSpec

_field = SchemaSpec.spec_field
_Point = Tuple[float, float, float]


@dataclass
class RigSection(SchemaSpec):
    """The transfer's ``rig`` section (schema 15.3): what a consumer builds the
    source's rig from, and measures the build against."""

    TYPED = True

    graph: RigGraph = _field(help="The rig as the source extracted it.", required=True)
    coverage: RigCoverage = _field(help="What of the source's rig the graph accounts for.", required=True)
    plan: PlanData = _field(help="What of it the consumer can build, where the sender knew its capability.")
    verify_samples: Dict[str, Dict[str, _Point]] = _field(
        help="Each sampled node's world position, by node id and frame, in the graph's unit.", required=True
    )
    verify_axes: Dict[str, Dict[str, Tuple[_Point, _Point, _Point]]] = _field(
        help="Its world X, Y and Z axes, likewise; also, at the first frame, each other node a record reads: what a "
        "node's landing is measured against (schema 15.14).",
        required=True,
    )


class RigTransfer:
    """Apply a manifest's ``rig`` section (schema section 15.3) to a scene.

    The builder protocol -- duck-typed, and satisfied by both packages'
    ``RigGraphBuilder``:

    ==========================================  ====================================
    ``build(graph, imported, landing=None)``    plan and build; the result dict.
                                                *landing* (a :class:`RigLanding`)
                                                measures how each node landed,
                                                with the builder's own sampler
    ``commit(record_id) -> int``                survivor owns its channels;
                                                DELETES the payload's keys there
    ``remove(record_id) -> int``                take a demotion's build back
    ``settle(result) -> int``                   optional, last: undo what it
                                                arranged in the scene for records
                                                that did not stay
    ``sample_world(node_id, frame)``            a world point, or None
    ``sample_axes(node_id, frame)``             optional: the node's three world
                                                axes, or None (its turn is then
                                                measured too)
    ``scope()``                                 context manager: the frame is
                                                restored and every touched node
                                                is evaluable for the duration
    ``linear_unit()`` / ``up_axis()``           what this scene measures in
    ==========================================  ====================================

    Example:
        >>> result = RigTransfer.apply(manifest.get("rig"), builder, imported)
        >>> sorted(result)
        ['baked', 'built', 'edits', 'plan', 'report', 'verify']
    """

    @classmethod
    def without(
        cls, section: Optional[Dict[str, Any]], names: Iterable[str]
    ) -> Optional[Dict[str, Any]]:
        """*section* without the records every node of which (what they set
        and what they read) is named in *names*, by its leaf: nodes a writer
        leaves out, such as the helpers a rig's build made for itself. A
        record that also touches another node stays.

        Parameters:
            section: A ``rig`` section, or None.
            names: Node names whose records are left out.

        Returns:
            dict | None: *section* itself when nothing is left out, else a copy.

        Example:
            >>> section = {"graph": {"records": [{"id": "r", "shape": "s", "op": "o", "target": {"id": "/a/ctrl"}}]}}
            >>> RigTransfer.without(section, ["ctrl"])["graph"]["records"]
            []
            >>> RigTransfer.without(section, ["other"]) is section
            True
        """
        names = set(names or ())
        graph = (section or {}).get("graph")
        if not names or not graph:
            return section
        records = list(graph.get("records") or [])
        kept = [record for record in records if not names.issuperset(cls._leaves(record) or (None,))]
        if len(kept) == len(records):
            return section
        return dict(section, graph=dict(graph, records=kept))

    @classmethod
    def named(cls, section: Optional[Dict[str, Any]]) -> Set[str]:
        """The nodes *section*'s records touch (what they set and what they
        read), each by its leaf.

        Example:
            >>> section = {"graph": {"records": [{"id": "r", "shape": "s", "op": "o", "target": {"id": "/a/ctrl"}}]}}
            >>> RigTransfer.named(section)
            {'ctrl'}
        """
        records = ((section or {}).get("graph") or {}).get("records") or ()
        return set().union(*map(cls._leaves, records))

    @staticmethod
    def _leaves(record: Dict[str, Any]) -> Set[str]:
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        return {str(n).rstrip("/").rpartition("/")[2] for n in RigRecord.from_dict(record).node_ids()}

    @classmethod
    def apply(
        cls,
        section: Optional[Dict[str, Any]],
        builder: Any,
        imported: Sequence[Any],
        *,
        frame_offset: float = 0.0,
        source_unit: str = "cm",
        source_up_axis: str = "y",
        logger: Any = None,
    ) -> Optional[Dict[str, Any]]:
        """Build *section*'s graph with *builder*, verify it, and report.

        The builder re-plans the shipped graph against its OWN capability --
        the manifest the producer planned against, so the two agree --
        measures how each node landed against the source's axes (an importer
        may re-point a bone; :class:`RigLanding`), builds what the plan allows
        through that, and every built record the plan wants measured is
        checked against the source's sampled world positions and, where the
        section carries them (``verify_axes``) and the builder samples them,
        its nodes' turns. A rig component
        is all-or-nothing (schema 9.3): a miss or a failed build takes every
        built record of its component with it, so what remains is either a
        complete, verified rig or exactly the bake.

        Parameters:
            section: The manifest's ``rig`` section, or None/empty to do
                nothing (the common case -- most conversions carry no rig).
            builder: The target's rig builder (protocol above).
            imported: What the payload import created; ids resolve against it.
            frame_offset: Added to a source frame to reach the target's.
            source_unit: What a graph that does not STATE its linear unit is
                assumed to have been sampled in, and likewise *source_up_axis*.
                This is the PRODUCER's convention, so it differs by direction
                (a Maya graph is centimeters and Y-up, a Blender graph meters
                and Z-up) and cannot be one shared constant: guessing the wrong
                one scales every sample by 100 and swaps two axes, which
                diverges every record and looks exactly like a rig that simply
                would not transfer. Both extractors always write the keys, so
                this is the fallback for a malformed graph -- which is said out
                loud rather than absorbed.
            logger: Anything with ``info`` / ``warning``. The transfer EDITS
                the scene it is given -- it deletes the payload's keys where a
                rig took over, and a builder may restructure what it built on
                -- so every such edit is stated rather than left for the user
                to discover.

        Returns:
            dict: The builder's result, or None when there was no graph.
        """
        graph = (section or {}).get("graph")
        if not graph:
            return None
        source = graph.get("source") or {}
        # How each node landed is measured against the source's own axes,
        # never assumed: an importer may re-point a bone (schema 15.14).
        landing = RigLanding(
            (section or {}).get("verify_axes"),
            frame_offset=frame_offset,
            source_up_axis=str(source.get("up_axis") or source_up_axis),
            target_up_axis=str(builder.up_axis()),
        )
        result = builder.build(graph, imported, landing=landing)
        if logger is not None and not source.get("linear_unit"):
            logger.warning(
                "Rig: the graph states no linear unit; assuming "
                f"{source_unit!r} / {source_up_axis!r} up. A wrong guess here "
                "diverges every record."
            )
        # One scope for the whole measurement: the frame moves while sampling
        # and must come back, and a hidden node is not evaluated at all.
        with builder.scope():
            RigVerify.verify_plan(
                result,
                (section or {}).get("verify_samples") or {},
                builder.sample_world,
                source_unit=str(source.get("linear_unit") or source_unit),
                source_up_axis=str(source.get("up_axis") or source_up_axis),
                target_unit=str(builder.linear_unit()),
                target_up_axis=str(builder.up_axis()),
                frame_offset=frame_offset,
                remove=builder.remove,
                graph=graph,
                axes=(section or {}).get("verify_axes"),
                sample_axes=getattr(builder, "sample_axes", None),
            )
        # Only now: a record that survived verification OWNS its channels, so
        # the payload's baked keys there are deleted. Doing this before the
        # measurement would leave a demoted record with no motion at all.
        deleted = sum(builder.commit(record_id) for record_id in result["built"])
        settle = getattr(builder, "settle", None)
        if settle is not None:  # what it arranged for a record that did not stay
            settle(result)
        cls._report(result, deleted, logger)
        return result

    @staticmethod
    def _report(result: Dict[str, Any], deleted: int, logger: Any) -> None:
        """Say what happened, including what was destroyed."""
        if logger is None:
            return
        logger.info("Rig: " + RigVerify.summary(result))
        if deleted:
            logger.info(
                f"Rig: {deleted} baked key curve(s) deleted where a verified "
                "record now drives the channel (its motion is the rig's)."
            )
        for edit in result.get("edits") or ():
            logger.info(f"Rig: {edit}")
        for entry in RigVerify.demoted(result):
            logger.warning(
                f"Rig {entry['kind']}: {entry['record']} {entry.get('detail')}"
            )

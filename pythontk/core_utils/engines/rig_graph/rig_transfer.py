# !/usr/bin/python
# coding=utf-8
"""Applying a file's rig (schema 15.3) to a target scene -- the ONE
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
from typing import Any, Callable, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from pythontk.core_utils.engines.rig_graph.rig_landing import RigLanding
from pythontk.core_utils.engines.rig_graph.rig_model import RigCoverage, RigGraph
from pythontk.core_utils.engines.rig_graph.rig_plan import PlanData
from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify
from pythontk.core_utils.schema_spec import SchemaSpec

_field = SchemaSpec.spec_field
_Point = Tuple[float, float, float]


@dataclass
class RigSection(SchemaSpec):
    """A file's rig (schema 15.3): what a consumer builds the
    source's rig from, and measures the build against."""

    TYPED = True

    graph: RigGraph = _field(help="The rig as the source extracted it.", required=True)
    coverage: RigCoverage = _field(help="What of the source's rig the graph accounts for.", required=True)
    plan: PlanData = _field(help="What of it the consumer can build, where the sender knew its capability.")
    verify_samples: Dict[str, Dict[str, _Point]] = _field(
        help="Each sampled node's world position, by node id and frame, in the graph's unit.", required=True
    )
    verify_axes: Dict[str, Dict[str, Tuple[_Point, _Point, _Point]]] = _field(
        help="Its world X, Y and Z axes, likewise; also, at ``verify_stood``, each other node a record reads: what a "
        "node's landing is measured against (schema 15.14).",
        required=True,
    )
    verify_landed: Dict[str, Dict[str, Any]] = _field(
        help="Where its own channels stand a node, at ``verify_stood``, where that is not where it plays: "
        "``{node id: {point, axes}}``, a key a solve takes part of over. What its landing is measured against "
        "in place of the samples (schema 15.14)."
    )
    verify_stood: Optional[float] = _field(
        help="The frame the source stood at, which what lands is measured at: there a node that lands standing, its "
        "motion the rig's alone, and one that lands with its keys are both where the source has them (schema 15.14). "
        "Unsaid, the first frame each node is sampled at."
    )


class RigTransfer:
    """Apply a file's rig (schema section 15.3) to a scene.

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
    ``again(record_ids) -> {id: error}``        optional: build each of those that
                                                missed another way, to be measured
                                                once more; what it built, and None or
                                                why it could not. One it builds anew
                                                beside those keeps the way it stood.
                                                Those that way turns exactly, the
                                                result's ``exact`` names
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
    ``linear_unit()`` / ``up_axis()``           what this scene measures in: a unit's
                                                name, or the meters in one
    ==========================================  ====================================

    Example:
        >>> rig, _apparatus = MaReading("scene.ma").apparatus("rig")
        >>> result = RigTransfer.apply(rig, builder, imported)
        >>> sorted(result)
        ['baked', 'built', 'edits', 'exact', 'plan', 'report', 'verify']
    """

    @classmethod
    def without(
        cls, section: Optional[Dict[str, Any]], nodes: Iterable[str]
    ) -> Optional[Dict[str, Any]]:
        """*section* without the records every node of which (what they set
        and what they read) is one of *nodes*: nodes a writer leaves out, such
        as the helpers a rig's build made for itself. A record that also
        touches another node stays, and so does one that touches none that
        stands anywhere: a program that reads the clock alone, whatever helper
        works it out here.

        Parameters:
            section: A rig (:class:`RigSection`'s shape), or None.
            nodes: The ids of the nodes whose records are left out.

        Returns:
            dict | None: *section* itself when nothing is left out, else a copy.

        Example:
            >>> section = {"graph": {"records": [{"id": "r", "shape": "s", "op": "o", "target": {"id": "/a/ctrl"}}]}}
            >>> RigTransfer.without(section, ["/a/ctrl"])["graph"]["records"]
            []
            >>> RigTransfer.without(section, ["/b/ctrl"]) is section
            True
        """
        nodes = set(nodes or ())
        graph = (section or {}).get("graph")
        if not nodes or not graph:
            return section
        records, nowhere = list(graph.get("records") or []), cls._nowhere(graph)
        kept = [record for record in records if not nodes.issuperset((cls._ids(record) - nowhere) or (None,))]
        if len(kept) == len(records):
            return section
        return dict(section, graph=dict(graph, records=kept))

    @classmethod
    def named(cls, section: Optional[Dict[str, Any]]) -> Set[str]:
        """The ids of the nodes *section*'s records touch (what they set and what
        they read, or would: ``RigRecord.named_ids``), but for one that stands nowhere (``RigNode.NOWHERE``: a program,
        a material).

        Example:
            >>> section = {"graph": {"records": [{"id": "r", "shape": "s", "op": "o", "target": {"id": "/a/ctrl"}}]}}
            >>> RigTransfer.named(section)
            {'/a/ctrl'}
        """
        graph = (section or {}).get("graph") or {}
        return {node_id for record in graph.get("records") or () for node_id in cls._ids(record)} - cls._nowhere(graph)

    @staticmethod
    def _nowhere(graph: Mapping[str, Any]) -> Set[str]:
        """The ids of the nodes of *graph* that stand nowhere (``RigNode.NOWHERE``)."""
        from pythontk.core_utils.engines.rig_graph.rig_model import RigNode

        return {str(n.get("id")) for n in graph.get("nodes") or () if n.get("kind") in RigNode.NOWHERE}

    @classmethod
    def led(cls, section: Optional[Dict[str, Any]]) -> Set[str]:
        """The ids of the nodes *section*'s records set.

        Example:
            >>> section = {"graph": {"records": [{"id": "r", "shape": "s", "op": "o", "target": {"id": "/a/ctrl"}, "sources": [{"id": "/a/lead"}]}]}}
            >>> RigTransfer.led(section)
            {'/a/ctrl'}
        """
        return {node_id for record in ((section or {}).get("graph") or {}).get("records") or () for node_id in cls._ids(record, led=True)}

    @classmethod
    def mixed(cls, section: Optional[Dict[str, Any]]) -> Set[str]:
        """The ids of the nodes *section*'s records take only a share of (``RigGraph.MIXING``),
        over what each holds of its own, or leave an angle of its own (``skip``: one of a turn's
        three, which where the node stands does not tell), or move from where that stands them (by their offset
        parent matrix, onto a surface): a writer states them by their own channels.

        Example:
            >>> record = {"id": "r", "shape": "s", "op": "o", "target": {"id": "/a/ctrl"}, "params": {"blend": 0.5}}
            >>> RigTransfer.mixed({"graph": {"records": [record]}})
            {'/a/ctrl'}
        """
        records = ((section or {}).get("graph") or {}).get("records") or ()
        said = ((record, record.get("params") or {}) for record in records)
        own = (record for record, params in said if record.get("op") == "surface" or "blend" in params or (params.get("skip") or {}).get("rotate") or cls._moves_whole(record.get("target")))
        return {node_id for record in own for node_id in cls._ids(record, led=True)}

    @classmethod
    def stacked(cls, section: Optional[Dict[str, Any]]) -> Set[str]:
        """The ids of the nodes a program places in *section*'s records (``transform/stack``)."""
        records = ((section or {}).get("graph") or {}).get("records") or ()
        return {node_id for record in records if record.get("op") == "stack" and record.get("shape") == "transform" for node_id in cls._ids(record, led=True)}

    @staticmethod
    def _moves_whole(target: Any) -> bool:
        """Whether a record's *target* is where a node's own channels count from."""
        return isinstance(target, dict) and "offset_parent" in (target.get("channels") or ())

    @staticmethod
    def planned(section: Optional[Dict[str, Any]], capability: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """*section* with only the records a target of *capability* takes (``RigPlanner``): what a
        writer states its nodes by, before any is built. What the target refuses plays on its
        nodes' own channels, whose readers miss by that motion where it was stated still."""
        from pythontk.core_utils.engines.rig_graph.rig_capability import RigCapability
        from pythontk.core_utils.engines.rig_graph.rig_plan import RigPlanner

        if not (section or {}).get("graph"):
            return section
        graph = section["graph"]
        kept = set(RigPlanner.plan(RigGraph.from_dict(graph), RigCapability.from_dict(capability)).build)
        return dict(section, graph=dict(graph, records=[record for record in graph["records"] if record["id"] in kept]))

    @staticmethod
    def without_records(section: Dict[str, Any], records: Collection[str]) -> Dict[str, Any]:
        """*section* without the *records* (their ids).

        Example:
            >>> section = {"graph": {"records": [{"id": "r", "shape": "s", "op": "o"}, {"id": "s", "shape": "s", "op": "o"}]}}
            >>> [record["id"] for record in RigTransfer.without_records(section, ["r"])["graph"]["records"]]
            ['s']
        """
        graph = section["graph"]
        return dict(section, graph=dict(graph, records=[record for record in graph["records"] if record["id"] not in records]))

    @classmethod
    def without_led(cls, section: Dict[str, Any], nodes: Iterable[str]) -> Dict[str, Any]:
        """*section* without each record that sets one of *nodes* (their ids): one a writer
        could not build. What works a constraint of theirs goes with it: the plug of a node
        under the one it sets, which the scene does not hold (no ``rest``), is its record's alone.

        Example:
            >>> section = {"graph": {"records": [{"id": "r", "shape": "s", "op": "o", "target": {"id": "/a/ctrl"}}]}}
            >>> RigTransfer.without_led(section, ["/a/ctrl"])["graph"]["records"]
            []
        """
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        nodes, graph = set(nodes), section["graph"]
        held = {str(node.get("id")) for node in graph.get("nodes") or () if node.get("rest")}
        read = [
            RigGraph.split_plug(plug)[0]
            for record in graph["records"]
            if nodes & cls._ids(record, led=True)
            for _path, plug in RigRecord.from_dict(record).plug_paths()
        ]
        nodes |= {node_id for node_id in read if node_id not in held and RigGraph.parent_of(node_id) in nodes}
        return cls.without_records(section, {record["id"] for record in graph["records"] if nodes & cls._ids(record, led=True)})

    @staticmethod
    def _ids(record: Dict[str, Any], led: bool = False) -> Set[str]:
        from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord

        held = RigRecord.from_dict(record)
        return {str(node_id) for node_id in (held.target_ids() if led else held.named_ids())}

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
        built: Optional[Callable[[], Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Build *section*'s graph with *builder*, verify it, and report.

        The builder re-plans the shipped graph against its OWN capability --
        the manifest the producer planned against, so the two agree --
        measures how each node landed against the source's axes and where the
        source states it (an importer may re-point a bone, or measure a node
        from the point it turns about; :class:`RigLanding`), builds what the
        plan allows through that, and every built record the plan wants
        measured is checked against the source's sampled world positions,
        carried to the point each node landed at, and, where the
        section carries them (``verify_axes``) and the builder samples them,
        its nodes' turns. A rig component
        is all-or-nothing (schema 9.3): a miss or a failed build takes every
        built record of its component with it, so what remains is either a
        complete, verified rig or exactly the bake.

        Parameters:
            section: The rig to build (``ptk.MaReading.apparatus``'s), or None/empty to do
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
            built: Called once the rig is built and before it is measured, for what a node
                holds beneath it: a constraint that lets go leaves its node there.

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
            samples=(section or {}).get("verify_samples"),
            landed=(section or {}).get("verify_landed"),
            stood=(section or {}).get("verify_stood"),
            frame_offset=frame_offset,
            source_unit=source.get("linear_unit") or source_unit,
            source_up_axis=str(source.get("up_axis") or source_up_axis),
            target_unit=builder.linear_unit(),
            target_up_axis=str(builder.up_axis()),
        )
        result = builder.build(graph, imported, landing=landing)
        if logger is not None and not source.get("linear_unit"):
            logger.warning(
                "Rig: the graph states no linear unit; assuming "
                f"{source_unit!r} / {source_up_axis!r} up. A wrong guess here "
                "diverges every record."
            )
        if built is not None:
            built()
        # One scope for the whole measurement: the frame moves while sampling
        # and must come back, and a hidden node is not evaluated at all.
        with builder.scope():
            RigVerify.verify_plan(
                result,
                (section or {}).get("verify_samples") or {},
                builder.sample_world,
                source_unit=source.get("linear_unit") or source_unit,
                source_up_axis=str(source.get("up_axis") or source_up_axis),
                target_unit=builder.linear_unit(),
                target_up_axis=str(builder.up_axis()),
                frame_offset=frame_offset,
                remove=builder.remove,
                again=getattr(builder, "again", None),
                graph=graph,
                axes=(section or {}).get("verify_axes"),
                sample_axes=getattr(builder, "sample_axes", None),
                playing=getattr(builder, "playing", None),
                origins=landing.origins,
                before=landing.before,
                landed=landing.landed,
            )
        # Only now: a record that survived verification OWNS its channels, so
        # the payload's baked keys there are deleted. Doing this before the
        # measurement would leave a demoted record with no motion at all.
        deleted = sum(builder.commit(record_id) for record_id in result["built"])
        settle = getattr(builder, "settle", None)
        if settle is not None:  # what it arranged for a record that did not stay
            settle(result)
        rig = RigGraph.from_dict(graph)
        wander = [rig.leaf(record.target_ids()[0]) for record in rig.records if record.params.get("walks") and record.id in result["built"]]
        cls._report(result, deleted, logger, {record.id: record.called(rig.leaf) for record in rig.records}, wander, str(source.get("app") or "its source").capitalize(), rig.spoken)
        return result

    #: Why what was built stands off its source, by the reason the check gives.
    APART = {
        "mix": "part of what moves these is taken, which each app mixes its own way",
        "hinge": "more than keys turns a joint of these, off the axis they bend about, so each app's own solver bends such a chain its own way",
        "solver": "no pole holds these, and each app's own solver bends such a chain its own way",
        "near": "each app works these out its own way, and they are near to the source's, not the same",
    }

    @staticmethod
    def _report(result: Dict[str, Any], deleted: int, logger: Any, labels: Dict[str, str], wander: Sequence[str] = (), app: str = "Its source", said: Callable[[Any], str] = str) -> None:
        """Say what happened, including what was destroyed, each record by its *labels*
        (``RigRecord.label``), beside the id another line may name it by. The nodes *wander*
        names were built, and no rig has them stand as *app*, the graph's source, does
        (``params.walks``). What an entry tells is spelled by *said* (``RigGraph.spoken``)."""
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
        # What the plan left to the bake is a loss, warned by name: its motion holds, and a
        # person must know which part no longer drives. One in a cycle is warned by itself.
        named = lambda record_id: f"{labels[record_id]} ({record_id})" if record_id in labels else str(record_id)  # noqa: E731
        kept: Dict[str, List[str]] = {}
        for entry in RigVerify.planned(result):
            name = named(entry["record"]) if entry.get("record") else ", ".join(entry.get("nodes") or ())
            if entry["kind"] == "baked":
                kept.setdefault(str(entry.get("reason")), []).append(name)
            else:
                logger.warning(
                    f"Rig {entry['kind']} ({entry.get('reason')}): {name} {said(entry.get('detail') or '')}".rstrip()
                )
        for reason, names in kept.items():
            logger.warning(f"Rig baked ({reason}): {', '.join(names)}")
        # Built, and not where it stood: measured by the check, so said with what it measured.
        apart: Dict[str, List[str]] = {}
        for entry in result.get("report", ()):
            if entry["kind"] == "degraded":
                off = entry["detail"]
                far = f"{off['measured']:.3g} {off['unit']}" if isinstance(off["unit"], str) else f"{off['measured'] * off['unit']:.3g} m"
                told = f"{named(entry['record'])} by up to {far} and {off['degrees']:.3g} degrees"
                apart.setdefault(entry["reason"], []).append(told)
        for reason, told in apart.items():
            logger.warning(f"Rig: {RigTransfer.APART[reason]}. The two stand apart: {', '.join(told)}")
        if wander:
            logger.warning(
                f"Rig: nothing sets a translate channel of {len(wander)} node(s) laid on a surface: {', '.join(wander)}. {app} counts that channel from "
                "where the node last stood, so its place there depends on how the scene was played, and the two apps may stand apart. A key on the channel holds it."
            )
        for entry in RigVerify.demoted(result):
            logger.warning(
                f"Rig {entry['kind']}: {named(entry['record'])} {said(entry.get('detail'))}"
            )

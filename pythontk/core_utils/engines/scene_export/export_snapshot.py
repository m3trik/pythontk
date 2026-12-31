# !/usr/bin/python
# coding=utf-8
"""Export assembly: compute every record once, then compose or commit once.

**A write composes and never edits.**  A producer RETURNS a
:class:`~.scene_records.Record` and never writes.
:meth:`ExportSnapshot.assemble` orders the producers by their declared
dependencies and hands each the :class:`ExportContext` (the exporter's decisions
as INPUT, plus every record produced before it); :meth:`ExportSnapshot.compose`
makes of them, and of what stands of the scene's stored ones, everything the
written file states, which its writer puts in the file: the scene is only read.
A tool's own publish at authoring time is the one that stores
(:meth:`ExportSnapshot.publish`).  The same snapshot object is what the sidecar,
the export log and the verifier consume, so nothing is read back off a node.

Zero-dep and DCC-agnostic, like everything in ``pythontk``.
"""

import logging
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
    Union,
)

from pythontk.core_utils.engines.scene_export._stored_entries import StoredEntries
from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord
from pythontk.core_utils.engines.scene_export.scene_records import (
    NodeNames,
    Record,
    RecordSpec,
    SceneRecords,
    Scope,
)
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.file_utils.pending_files import PendingFiles

logger = logging.getLogger(__name__)


@dataclass
class ExportContext:
    """What an export DECIDES, handed to every producer as input.

    The exporter's choices used to be patched onto records after the
    producers ran, and were silently overwritten whenever the producers ran
    again.  Here they are inputs: a producer reads them, and re-running
    produces the same record.

    Attributes:
        mode: :attr:`PIPELINE` (a file is written, whoever writes it: every
            producer runs) or :attr:`AUTHORING` (a
            tool republishing its own record -- no write, so a
            :attr:`RecordSpec.transient` record named is cleared, never
            produced).
        source: Producer identity and provenance for the note
            (``application``, ``version``, ``scene``).
        rendering: The export's choices over the lighting recipe the
            ``rendering`` record states (``ExportRun.rendering``: ``{section:
            {field: value}}`` over ``HandoffRecord.RENDERING_POLICY``); empty =
            the policy as it stands.
        records: Every record produced so far in this assembly, by key --
            how a producer reads another's output.
        notes: What a producer left out of its record, or could not keep,
            one sentence each (:meth:`note`) -- the report an exporter shows,
            so nothing is dropped from a deliverable silently (the shots
            producer names the stale shots it did not declare).  One
            assembly's, like :attr:`records`.
        left_out: What a record ships less than the scene holds by rule, by
            record key, a sentence each (:meth:`leave_out`): the note's
            ``left_out`` says it to a reader holding the file alone. Unlike
            :attr:`notes`, no problem to report. One assembly's.
        scope: The export set, as the host spells its nodes -- the roots an
            export or a hand-off writes; ``None`` is the whole scene (an
            authoring publish, a raw export).  The producer of an
            :attr:`RecordSpec.export_scoped` record keeps only the entries
            whose node is one of these or sits under one.
        nodes: Every node the write ships -- *scope*'s roots,
            all under them and, for a writer that keeps a node's parent chain
            (FBX), their ancestors, each by its names from the scene root, ``|``
            joined and as the file spells them (namespace kept) -- filled once by
            the host that knows its scene (``FbxUtils.export_context``); ``None``
            names none (no scope, or
            a context built without a host).  What the snapshot narrows an
            export-scoped record by (:attr:`RecordSpec.nodes`), and what a
            producer asks of a node (:meth:`ships`).  Shots and audio are the
            timeline's and ship whole.
        unit_scale: The meters one scene unit is in the file this write
            produces -- stated by its WRITER (:attr:`WRITER_UNITS`, filled by
            the host's ``FbxUtils.export_context``): a writer that converts
            the unit changes the file's numbers, never this. A producer turns
            the lengths it reads in scene units into meters by it, the unit
            every record states (:attr:`SceneRecords.FRAME`). ``None`` when no
            writer stated one: the producer reads the scene's unit.
        animated: Whether this write carries animation at all -- stated by
            its WRITER, as :attr:`unit_scale` is (the host's
            ``FbxUtils.export_context``: Maya's FBX ``Animation`` include
            group, Blender's ``bake_anim``), never read off the scene: a
            scene that animates can be written without it. ``None`` when no
            writer stated it (a context built without one); a producer then
            asks the scene. The shots producer ships the scene's rate only
            for a write that carries animation.
        take_window: The ``(start, end)`` timeline frames the written file's
            one take declares, in a file with no shots -- MEASURED off the
            file after the write, its window fitted to the keys it holds
            (``FbxMedia.fit_take_windows``), by the host's post-write step,
            which runs the producers that count from it again with this
            (the ``audio`` record's cues). ``None`` before the write: such a
            producer counts from what the host's writer declares by itself.
        withheld: The records whose producer refused to state them
            (:meth:`withhold`), by key, each with the sentence why: a
            ``lightmaps`` record some of whose objects hold their lightmap set
            off the second UV set. The write ships none of each, the stored
            copy neither, which the scene keeps, and a producer reading it
            reads none. One assembly's.
        withheld_nodes: The nodes whose entries of a record its producer
            refused to state, by key, and the rest shipped (:meth:`withhold`): a
            shadow plane whose horizon map is gone. As :attr:`withheld`, of
            those entries alone.
        stored: Whether a derived record its producer states nothing of ships as the
            scene stored it: a write no exporter stands behind (File > Export, Export
            Scene), for a delivery opened again has nothing left to compute its shots
            or its sounds from. False: it ships none.
        excluded: The records this write ships none of by its exporter's
            choice, by key -- the Scene Exporter's Exclude Audio
            (``ExportRun.excluded_records``). Like :attr:`withheld`, but no
            producer runs for one, and nothing is noted -- the choice is the
            user's, no problem to report.
        reported: Whether the exporter says this write's :attr:`notes` in a
            report of its own (the Scene Exporter's log, each with the link
            to the panel that acts on it: ``SceneTasks._log_snapshot_notes``,
            from :attr:`ExportSnapshot.noted`): the snapshot then logs none
            of them itself, so none is said twice. False -- a caller with no
            report (a raw export's hook, a hand-off) -- the snapshot logs
            each as a warning.
    """

    #: Each writer's effective meters per scene unit: ``{(host, format):
    #: rule}``, a rule taking the scene's meters per unit and the write's own
    #: options (the writer's keyword arguments) and answering the meters one
    #: scene unit is in the file it writes. The base declares the shape and
    #: states no host's rows: each host library registers its own writers'
    #: (:meth:`register_writer_units`) as the module reading its scene's
    #: unit is imported, which every reader of them imports first; a new
    #: writer is one row there.
    WRITER_UNITS: ClassVar[
        Dict[Tuple[str, str], Callable[[float, Mapping[str, Any]], float]]
    ] = {}

    @classmethod
    def register_writer_units(
        cls,
        host: str,
        rules: Mapping[str, Callable[[float, Mapping[str, Any]], float]],
    ) -> None:
        """State *host*'s writers' units (:attr:`WRITER_UNITS`): *rules* maps
        each writer (``"fbx"``, ``"usd"``) to its rule.

        A second registration under *host* is its library imported again (a
        reload, or a harness purging it): it replaces that host's rows, a
        writer it no longer states going, and leaves every other host's.
        """
        table = ExportContext.WRITER_UNITS
        for key in [key for key in table if key[0] == host]:
            del table[key]
        table.update({(host, writer): rule for writer, rule in rules.items()})

    @classmethod
    def writer_unit(
        cls,
        host: str,
        writer: str,
        scene_unit: float,
        options: Optional[Mapping[str, Any]] = None,
    ) -> float:
        """The meters one scene unit is in the file *host*'s *writer* writes
        with *options*, the scene's being *scene_unit* (:attr:`WRITER_UNITS`).

        Raises:
            KeyError: A writer with no row -- a write whose unit nobody stated.
        """
        try:
            rule = cls.WRITER_UNITS[(host, writer)]
        except KeyError:
            raise KeyError(
                f"No unit is stated for the {host} {writer!r} writer; its host "
                "library states its writers' rows (ExportContext."
                "register_writer_units)."
            ) from None
        return float(rule(float(scene_unit), dict(options or {})))

    def unit(self, scene_unit: Callable[[], float]) -> float:
        """The meters per scene unit a producer turns its lengths into meters
        by: :attr:`unit_scale`, or -- no writer stated one -- *scene_unit()*,
        the scene's meters per unit, read only then."""
        return self.unit_scale if self.unit_scale is not None else scene_unit()

    PIPELINE = "pipeline"
    AUTHORING = "authoring"

    mode: str = "pipeline"
    source: Dict[str, Any] = field(default_factory=dict)
    rendering: Dict[str, Any] = field(default_factory=dict)
    records: Dict[str, Optional[Record]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    left_out: Dict[str, List[str]] = field(default_factory=dict)
    scope: Optional[Tuple[str, ...]] = None
    nodes: Optional[FrozenSet[str]] = None
    unit_scale: Optional[float] = None
    animated: Optional[bool] = None
    take_window: Optional[Tuple[float, float]] = None
    withheld: Dict[str, str] = field(default_factory=dict)
    withheld_nodes: Dict[str, List[str]] = field(default_factory=dict)
    stored: bool = False
    excluded: FrozenSet[str] = frozenset()
    reported: bool = False
    #: :attr:`nodes` as a reader matches them, built on first use.
    _names: Optional[NodeNames] = field(
        default=None, init=False, repr=False, compare=False
    )
    #: The records whose producer failed in this assembly, which a write ships
    #: none of (:attr:`ExportSnapshot.lost`).
    _lost: Set[str] = field(default_factory=set, init=False, repr=False, compare=False)

    def ships(self, name: Any) -> bool:
        """Whether the node *name* ships (:attr:`nodes`), so a producer asks in
        its host's own spelling, matched through what that states
        (:class:`NodeNames`): a path only the node that stands there, a bare name
        every one of it. Every node ships when :attr:`nodes` is ``None``."""
        names = self._node_names()
        return names is None or name in names

    @property
    def ships_carrier(self) -> bool:
        """Whether the written file holds the scene's data node: a write of the whole
        scene does, and one of a scope that names the node, or a module's."""
        return self.nodes is None or any(map(SceneStoreBase.is_carrier, self.nodes))

    def narrowed(self, spec: RecordSpec, payload: Any) -> Any:
        """*payload* of *spec* narrowed to the nodes the write ships
        (:meth:`RecordSpec.narrowed`); as it is when :attr:`nodes` is ``None``
        or *spec* is not export-scoped."""
        names = self._node_names()
        if names is None or not spec.export_scoped:
            return payload
        return spec.narrowed(payload, names)

    def _node_names(self) -> Optional[NodeNames]:
        if self.nodes is None:
            return None
        if self._names is None:
            self._names = NodeNames(self.nodes)
        return self._names

    def note(self, text: str) -> None:
        """Record one sentence for the report."""
        self.notes.append(text)

    def leave_out(self, spec: Union[RecordSpec, str], why: str) -> None:
        """State what the record *spec* leaves out by rule (:attr:`left_out`)."""
        self.left_out.setdefault(SceneRecords.resolve(spec).key, []).append(why)

    def record(
        self, spec: Union[RecordSpec, str], store=None, default: Any = None
    ) -> Any:
        """What the file will hold of *spec*: the payload produced in THIS
        assembly, with what stands of what *store*, when given, holds of it
        (``StoredEntries.composed``); else *default*, as for one the write
        ships none of (:attr:`withheld`, :attr:`excluded`, one whose producer
        failed). A record no producer has stated yet, a tool republishing its
        own alone, is read as stored.
        """
        spec = SceneRecords.resolve(spec)
        if spec.key in self.withheld or spec.key in self.excluded or spec.key in self._lost:
            return default
        produced = self.records.get(spec.key)
        payload = produced.payload if produced is not None else None
        if store is not None:
            if spec.key not in self.records and not StoredEntries.applies(spec):
                payload = spec.load(store)
            payload = StoredEntries.composed(store, spec, payload, self)
        return payload if payload is not None else default

    def withhold(
        self, spec: Union[RecordSpec, str], why: str, nodes: Optional[Iterable[str]] = None
    ) -> None:
        """Refuse the record *spec* (:attr:`withheld`): a producer's word that
        what its scene states of it now would be read wrong, *why* noted for
        the report.

        Parameters:
            nodes: The nodes whose entries alone are refused
                (:attr:`withheld_nodes`), by name or by path from the scene root:
                an entry merely left unsaid ships as the scene stored it.
        """
        key = SceneRecords.resolve(spec).key
        if nodes is None:
            self.withheld[key] = why
        else:
            self.withheld_nodes.setdefault(key, []).extend(nodes)
        self.note(why)


Producer = Callable[[ExportContext], Union[Record, Iterable[Record], None]]


class ExportSnapshot:
    """What one export states, assembled once and composed once.

    :meth:`assemble` runs the producers and :meth:`compose` makes of them, and of
    what the scene has stored, the records its file holds: the snapshot is then the
    truth about what shipped, and no consumer reads a carrier. A tool's publish
    (:meth:`publish`) stores its record instead (:meth:`commit`).
    """

    def __init__(self, ctx: ExportContext) -> None:
        self.ctx = ctx
        #: key -> the record produced (``None`` = the producer ran and had
        #: nothing to say); once composed, what the file holds.
        self.produced: Dict[str, Optional[Record]] = {}
        #: Keys whose producer raised, or whose record could not be encoded or
        #: stored. The scene keeps what it stored of it; the file holds none
        #: (:attr:`lost`).
        self.failed: Set[str] = set()
        #: The :attr:`failed` records the write ships none of, by key, each
        #: with the sentence noted of it: what an exporter's result names, so
        #: a run that lost one never reads as a plain success. Empty for an
        #: authoring publish.
        self.lost: Dict[str, str] = {}
        #: ``ctx.notes`` by the record whose producer noted them, so a host can
        #: offer each note's remedy where it can be acted on.
        self.noted: Dict[str, List[str]] = {}
        #: key -> text: for a write what the file states on its carrier
        #: (:meth:`compose`), for a tool's publish what was stored (``None`` =
        #: cleared).
        self.written: Dict[str, Optional[str]] = {}

    @property
    def _writes(self) -> bool:
        """Whether a file is written from this snapshot (every mode but an
        authoring publish)."""
        return self.ctx.mode != ExportContext.AUTHORING

    # ---------------------------------------------------------------- assemble
    @classmethod
    def assemble(
        cls,
        producers: Mapping[Union[RecordSpec, str], Producer],
        ctx: Optional[ExportContext] = None,
        only: Optional[Iterable[Union[RecordSpec, str]]] = None,
    ) -> "ExportSnapshot":
        """Run *producers* in dependency order and collect their records.

        Parameters:
            producers: Record spec (or key) -> callable taking the context
                and returning a :class:`Record`, several, or ``None``.
            ctx: The :class:`ExportContext`; a pipeline context by default.
            only: Narrow the run to these records (specs or keys); one the
                write excludes (:attr:`ExportContext.excluded`) is never
                produced, even when named.

        Each producer is isolated: one that raises, or returns something other
        than records, is noted (:attr:`ExportContext.notes`, why it failed)
        and recorded in :attr:`failed` (for a write in :attr:`lost` too), and
        every other still runs.  A producer may return records for keys other than its
        own; those ride the snapshot like any other.  *ctx* holds ONE assembly's records and
        notes: a reused context starts empty, so no producer reads what an
        earlier assembly produced.  Each note stays on ``snapshot.ctx`` (and
        :attr:`noted`, by record) for an exporter's own report, and is logged
        as a warning unless that report says it (:attr:`ExportContext.reported`).

        Returns:
            The snapshot, neither composed nor committed.

        Raises:
            KeyError, ValueError: *producers* names an undeclared, private or
                handoff record (:meth:`SceneRecords.check_producers`).
        """
        ctx = ctx or ExportContext()
        for held in (ctx.records, ctx.notes, ctx.left_out, ctx.withheld, ctx.withheld_nodes, ctx._lost):
            held.clear()
        snapshot = cls(ctx)
        table = dict(zip(SceneRecords.check_producers(producers), producers.values()))
        wanted = None if only is None else {SceneRecords.resolve(k).key for k in only}
        selected = [
            spec
            for spec in table
            if (wanted is None or spec.key in wanted) and spec.key not in ctx.excluded
        ]
        for spec in SceneRecords.ordered(selected):
            if spec.transient and ctx.mode == ctx.AUTHORING:
                # An authoring publish is no write: a transient record is
                # cleared, never produced -- the scene never holds one.
                snapshot.produced[spec.key] = ctx.records[spec.key] = None
                continue
            before = len(ctx.notes)
            try:
                records = cls._narrowed(ctx, cls._records_of(spec, table[spec](ctx)))
            except Exception as error:  # one subsystem's failure must not block the others
                # Noted, so the export's own report says why (a panel shows
                # that, never this module's log); the traceback stays here.
                logger.debug("Scene record %r was not produced.", spec.key, exc_info=True)
                why = snapshot._fail(spec, f"was not produced: {type(error).__name__}: {error}")
                ctx.note(why)
                if snapshot._writes:
                    snapshot.lost[spec.key] = why
                    # A reader later in this assembly sees what the file holds
                    # of it, never the stored copy.
                    ctx._lost.add(spec.key)
                continue
            finally:
                if len(ctx.notes) > before:
                    snapshot.noted[spec.key] = ctx.notes[before:]
            own = next((r for r in records if r.spec.key == spec.key), None)
            # The producer's own record first, then any it returned for other
            # keys, so the snapshot reads in producer order.
            snapshot.produced[spec.key] = own
            # Kept even as None: a reader later in this assembly must see
            # that nothing was stated, not fall back to a stored copy.
            ctx.records[spec.key] = own
            for record in records:
                if record is not own:
                    snapshot.produced[record.spec.key] = record
                    ctx.records[record.spec.key] = record
        for note in () if ctx.reported else ctx.notes:
            logger.warning(note)
        for key, lines in ctx.left_out.items():
            for line in lines:
                logger.info("%s: %s.", key, line)
        return snapshot

    @staticmethod
    def _records_of(spec: RecordSpec, result: Any) -> List[Record]:
        """A producer's *result* as a list of records (``None`` dropped).

        Raises:
            TypeError: The producer returned a bare payload.
        """
        records = [
            r
            for r in (
                [result]
                if isinstance(result, Record) or result is None
                else list(result)
            )
            if r is not None
        ]
        if not all(isinstance(r, Record) for r in records):
            raise TypeError(
                f"The {spec.key!r} producer returned a bare payload; it "
                "must return Record(s) or None (spec.make(payload))."
            )
        return records

    @staticmethod
    def _narrowed(ctx: ExportContext, records: List[Record]) -> List[Record]:
        """*records* narrowed to the nodes the write ships
        (:meth:`ExportContext.narrowed`); one left with no entry is dropped,
        so its key reads as cleared. The producer's own scoping comes first;
        this holds every export-scoped record to the rule whatever its
        producer did (an articulated rig names its joints alone)."""
        out = []
        for record in records:
            payload = ctx.narrowed(record.spec, record.payload)
            if payload is record.payload:
                out.append(record)
            elif payload is not None:
                out.append(Record(record.spec, payload))
        return out

    # ----------------------------------------------------------------- compose
    def compose(self, store) -> Dict[str, Optional[str]]:
        """Make what the written file states of the scene *store* reads, which is left
        as it is: every record the producers state, with what stands of each authored
        one the scene has stored, on its own carrier or a module's
        (``StoredEntries.composed``), narrowed to the nodes the write ships
        (``ctx.nodes``); then what a tool keeps beside them on the scene's own
        carrier, the lighting and the note (:meth:`_light_and_note`).

        A record its producer refused (``ctx.withheld``) or failed to state, one the
        write excludes (``ctx.excluded``), and one whose payload cannot be encoded (a
        key JSON cannot carry, a number that is not finite:
        :meth:`RecordSpec.encode`) ship none at all, each alone; a failure is said,
        noted (:attr:`noted`) and named in :attr:`lost` and in the file's note.

        Returns:
            :attr:`written` -- key -> the text the file's one carrier states, in full:
            what it lacks, the file states nothing of. Each says which node a name is
            of (:attr:`RecordSpec.PATH`), which the file's writer turns to an id.
        """
        PendingFiles.session().settle()  # the file may name what was written since the last save
        held = store.carriers()
        own, unsaid = held[0].values, []
        texts: Dict[str, str] = {}
        for spec in SceneRecords.deliverable():
            if spec in (SceneRecords.RENDERING, SceneRecords.HANDOFF):
                continue
            made = self.produced.get(spec.key)
            refused = self.ctx.withheld.get(spec.key)
            if refused or spec.key in self.ctx.excluded or spec.key in self.failed:
                if spec.key not in self.failed and any(spec.text_in(c.values) for c in held):
                    unsaid.append(f"{spec.key}: {refused or HandoffRecord.EXCLUDED}")
                self.produced[spec.key] = None
                continue
            try:
                payload = StoredEntries.composed(store, spec, made.payload if made else None, self.ctx)
                asked = spec.key in self.produced and not self.ctx.stored
                if payload is None and not (asked or spec.transient or StoredEntries.applies(spec)):
                    payload = self.ctx.narrowed(spec, spec.stored_in(own))
                if payload is not (made and made.payload):
                    self.produced[spec.key] = made = Record(spec, payload) if payload is not None else None
                text = made.text if made else None  # encoded here, so it fails alone
            except Exception as error:  # noqa: BLE001 - one record never costs the others
                self._lose(spec, f"was not written: {type(error).__name__}: {error}")
                self.produced[spec.key] = None
                continue
            if text:
                texts[spec.key] = text
                # Which node each name is of is the file's writer's to know.
                self.produced[spec.key] = Record(spec, spec.without_ids(made.payload))
        # What a tool of a person's own keeps on the carrier, as it stands.
        ours = SceneRecords.carried_keys()
        texts.update({k: v for k, v in own.items() if isinstance(v, str) and v and k not in ours})
        for spec, record in self._light_and_note(texts, unsaid):
            self.produced[spec.key] = record
            if record is not None:
                texts[spec.key] = record.text
        self.written = texts
        return self.written

    def _light_and_note(self, held: Mapping[str, str], unsaid: Iterable[str] = ()) -> Iterator[Tuple[RecordSpec, Optional[Record]]]:
        """The ``rendering`` record -- the export's choices
        (:attr:`ExportContext.rendering`) over the recipe, as the records *held* use it
        -- then the note, made once that is in *held* (``HandoffRecord.block``): each
        record by size, each the scene holds that the write ships none of (*unsaid*, with
        why), and what a producer left out by rule (:attr:`ExportContext.left_out`). A carrier
        holding no other record has nothing to light or describe: neither is made. The
        payloads, not just the keys: each row states what its record calls for and
        nothing more. Each fails alone, as any record does."""
        rendering, handoff = SceneRecords.RENDERING, SceneRecords.HANDOFF
        records = {k: v for k, v in HandoffRecord.payloads(held).items() if k != rendering.key}

        def note() -> Any:
            rows = [*unsaid, *(f"{key}: {HandoffRecord.LOST}" for key in self.lost)]
            rows += [f"{key}: {why}" for key, lines in self.ctx.left_out.items() for why in lines]
            return HandoffRecord.block("fbx", held, source=self.ctx.source, left_out=rows)

        for spec, body in (
            (rendering, lambda: HandoffRecord.rendering_record(self.ctx.rendering, records)),
            (handoff, note),
        ):
            record = None
            if records:
                try:
                    record = spec.make(body())
                    _ = record.text
                except Exception as error:  # noqa: BLE001
                    logger.debug("Scene record %r not made.", spec.key, exc_info=True)
                    self._lose(spec, f"was not produced: {type(error).__name__}: {error}")
                    continue
            yield spec, record

    # ----------------------------------------------------------------- publish
    @classmethod
    def publish(
        cls,
        store,
        records: Mapping[Union[RecordSpec, str], Any],
        ctx: Optional[ExportContext] = None,
        taken_back: Optional[Mapping[Union[RecordSpec, str], Optional[Iterable[str]]]] = None,
    ) -> "ExportSnapshot":
        """Store *records* that are already in hand -- the AUTHORING-time
        publish a tool makes of its own record, in one call.

        *records* maps a spec (or key) to a :class:`Record`, a payload (made
        into one), or a falsy value (the tool states nothing).  What the scene
        has stored of an authored one stands beside it
        (``StoredEntries.authored``), except what the tool takes back.  The note is
        restamped, so a tool republishing at authoring time
        never leaves the carrier describing what it no longer holds.

        Parameters:
            taken_back: What the tool removed, by spec (or key): the nodes whose
                entries go, by name or by path from the scene root, though they
                are still in the scene (a revert, a rig taken off its parts);
                ``None`` for the whole record.

        Returns:
            The committed snapshot.

        Raises:
            ValueError: A PRIVATE record.  The snapshot commits the deliverable
                carrier, and a private record can share a deliverable one's
                key (the emissive registry and manifest did until the
                registry took ``emissive_registry``), so clearing it here
                would clear the wrong carrier; use
                :meth:`RecordSpec.save`.
        """
        snapshot = cls(ctx or ExportContext(mode=ExportContext.AUTHORING))
        for item, value in records.items():
            spec = SceneRecords.resolve(item)
            if spec.scope is not Scope.DELIVERABLE:
                raise ValueError(
                    f"{spec.key!r} is a private record; commit it with "
                    "spec.save(store, payload), not a deliverable snapshot."
                )
            snapshot.produced[spec.key] = (
                value if isinstance(value, Record) else spec.make(value) if value else None
            )
        snapshot.commit(store, taken_back)
        return snapshot

    def published(self, record: Union[RecordSpec, str]) -> Optional[str]:
        """The text :meth:`commit` stored for *record* (a spec or key): ``None``
        where it cleared the record, or refused it -- a payload JSON cannot
        carry, a store that refused the write -- the refusal said once by
        :meth:`commit`, the record left as stored.

        What a tool's authoring publish returns (``snapshot.published(spec)``
        on what :meth:`publish` returned), never its record's ``text``: that
        encodes the payload again, and raises for the very number the commit
        refused, out of the bake or the export that published it.
        """
        return self.written.get(SceneRecords.resolve(record).key)

    def commit(
        self, store, taken_back: Optional[Mapping[Union[RecordSpec, str], Optional[Iterable[str]]]] = None
    ) -> Dict[str, Optional[str]]:
        """Store what an AUTHORING snapshot states, then restamp the lighting and the
        note from what the scene's own carrier then holds.

        A record with nothing to state and nothing standing beside it is cleared; no
        carrier is made for a clear, nor for a note of nothing. Each record is stored
        alone: one the store will not take (a locked attribute), or whose payload
        cannot be encoded, is said, noted (:attr:`noted`), added to :attr:`failed` and
        left as stored.

        Returns:
            :attr:`written` -- key -> the text stored (``None`` = cleared).

        Raises:
            RuntimeError: A snapshot of a write, whose records its file states
                (:meth:`compose`): the scene is not changed by one.
        """
        if self._writes:
            raise RuntimeError("A write states its records in its file: ExportSnapshot.compose.")
        try:  # a record under its old key, or a retired one, first
            store.migrate()
        except Exception:  # noqa: BLE001
            logger.warning("Scene records were not migrated.", exc_info=True)
        back = {SceneRecords.resolve(item).key: nodes for item, nodes in (taken_back or {}).items()}
        stated = {
            key: StoredEntries.named(record.spec, record.payload) for key, record in self.records.items()
        }
        for key, record in list(self.produced.items()):
            spec = SceneRecords.resolve(key)
            if key in self.failed:
                continue
            try:
                payload = spec.without_ids(record.payload, paths_only=True) if record else None
                bodies = StoredEntries.authored(store, spec, payload, back.get(key, ()))
                for node, body in bodies.items():
                    if node is not None:
                        store.write_module(node, key, spec.encode(body) if body else None)
                body = bodies[None]
                if body is not (record and record.payload):
                    self.produced[key] = record = Record(spec, body) if body is not None else None
            except Exception as error:  # noqa: BLE001 - one record never costs the others
                self._lose(spec, f"was not written: {type(error).__name__}: {error}")
                continue
            self._store(store, spec, record)
        held = dict(store.channels(Scope.DELIVERABLE))
        for spec, record in self._light_and_note(held):
            if record is not None or spec.key in held:
                self._store(store, spec, record)
            if record is not None:
                held[spec.key] = record.text
        try:
            store.learn_nodes(stated)
        except Exception:  # noqa: BLE001 - never the publish's cost
            logger.warning("The nodes of the stored records were not noted.", exc_info=True)
        return self.written

    def _store(self, store, spec: RecordSpec, record: Optional[Record]) -> None:
        """Store *record* as *spec*'s (``None`` clears it), its failure its own."""
        try:
            text = record.text if record is not None else None
            if text is None or text != spec.read_text(store):
                spec.write_text(store, text)
        except Exception as error:  # noqa: BLE001 - one record's write never costs the others
            logger.debug("Scene record %r was not written.", spec.key, exc_info=True)
            self._lose(spec, f"was not written: {type(error).__name__}: {error}")
        else:
            self.written[spec.key] = text

    def _fail(self, spec: RecordSpec, why: str) -> str:
        """Add *spec* to :attr:`failed`; returns the sentence to note of it:
        *why*, and what becomes of its stored copy."""
        self.failed.add(spec.key)
        kept = (
            "The file holds none of it; the scene keeps any copy it stored"
            if self._writes
            else "It is left as stored"
        )
        return f"Scene record {spec.key!r} {why}. {kept}."

    def _lose(self, spec: RecordSpec, why: str) -> None:
        """Fail the record *spec* after its producer ran: say *why* and note it."""
        said = self._fail(spec, why)
        if not self.ctx.reported:  # else the exporter's report says it
            logger.warning(said)
        self.noted.setdefault(spec.key, []).append(said)
        if self._writes:
            self.lost[spec.key] = said

    # ------------------------------------------------------------------- reads
    @property
    def records(self) -> Dict[str, Record]:
        """The produced records by key (no ``None`` entries)."""
        return {k: r for k, r in self.produced.items() if r is not None}

    def record(self, spec: Union[RecordSpec, str], default: Any = None) -> Any:
        """The payload produced for *spec*, or *default*."""
        found = self.produced.get(SceneRecords.resolve(spec).key)
        return found.payload if found is not None else default

    def channels(self, scope: Scope = Scope.DELIVERABLE) -> Dict[str, Any]:
        """Produced payloads of *scope*, by key -- the sidecar's snapshot."""
        return {k: r.payload for k, r in self.records.items() if r.spec.scope is scope}

    def summary(self) -> str:
        """One line for the export log: each record that shipped and how
        much it holds, then any producer that failed.  A record produced as
        ``None`` shipped nothing and is left out -- listing every empty
        producer buried the records that did ship."""
        parts = []
        for key, record in self.records.items():
            if key in self.failed:  # produced, but the write was refused
                continue
            payload = record.payload
            count = None
            if isinstance(payload, list):
                count = len(payload)
            elif isinstance(payload, Mapping):
                for value in payload.values():
                    if isinstance(value, list):
                        count = len(value)
                        break
            parts.append(
                f"{key} ({count} entr{'y' if count == 1 else 'ies'})"
                if count is not None
                else key
            )
        for key in sorted(self.failed):
            kept = "left out" if key in self.lost else "left as stored"
            parts.append(f"{key} (FAILED, {kept})")
        return ", ".join(parts)

# !/usr/bin/python
# coding=utf-8
"""Export assembly: compute every record once, then commit once.

**Compute, then commit, once.**  A producer RETURNS a
:class:`~.scene_records.Record` and never writes.
:meth:`ExportSnapshot.assemble` orders the producers by their declared
dependencies, hands each the :class:`ExportContext` (the exporter's decisions
as INPUT, plus every record produced before it) and
:meth:`ExportSnapshot.commit` writes the whole snapshot in one pass and stamps
the handoff block.  The same snapshot object is what the sidecar, the export
log and the verifier consume, so nothing is read back off the node and patched.

Zero-dep and DCC-agnostic, like everything in ``pythontk``.
"""

import contextlib
import logging
from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
    Union,
)

from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord
from pythontk.core_utils.engines.scene_export.scene_records import (
    Kind,
    NodeNames,
    Record,
    RecordSpec,
    SceneRecords,
    Scope,
)

logger = logging.getLogger(__name__)


@dataclass
class ExportContext:
    """What an export DECIDES, handed to every producer as input.

    The exporter's choices used to be patched onto records after the
    producers ran, and were silently overwritten whenever the producers ran
    again.  Here they are inputs: a producer reads them, and re-running
    produces the same record.

    Attributes:
        mode: :attr:`PIPELINE` (an export pipeline, the authority on every
            record), :attr:`HANDOFF` (a bridge that ships the carrier: only
            :attr:`Kind.DERIVED` records refresh, and an export-scoped one it
            ships as stored is narrowed, :meth:`ExportSnapshot.commit`) or
            :attr:`AUTHORING` (a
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
        nodes: The names of every node the write ships -- *scope*'s roots,
            all under them and, for a writer that keeps a node's parent chain
            (FBX), their ancestors, each as the file names it (a DAG node's leaf,
            namespace kept) -- filled once by the host that knows its scene
            (``FbxUtils.export_context``); ``None`` names none (no scope, or
            a context built without a host).  What the snapshot narrows an
            export-scoped record by (:attr:`RecordSpec.nodes`), the produced
            copy and, on a hand-off, the one shipped as stored; and what a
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
        withheld: The stored records this write must ship none of, by key,
            each with the sentence why -- a hand-off ships an authored record
            as stored, and its host found that copy no longer true of the
            scene (a ``lightmaps`` record some of whose objects hold their
            lightmap set off the second UV set since it was published).
            Stated by the host that knows its scene (``FbxUtils.
            export_context``), like :attr:`nodes`. The snapshot ships none of
            each (:meth:`ExportSnapshot.commit`), says why once, keeps the
            scene's copy for the exporter's restore, and a producer reading
            it reads none (:meth:`record`); a record the assembly produces is
            its producer's call (its own refusal: ``LightmapRecord.
            unless_refused``).
        excluded: The records this write ships none of by its exporter's
            choice, by key -- the Scene Exporter's Exclude Audio
            (``ExportRun.excluded_records``). Unlike :attr:`withheld`, none
            ships in any mode, produced or stored: no producer runs for one,
            the stored copy is cleared for the write and kept for the
            exporter's restore (:meth:`ExportSnapshot.commit`), a producer
            reading it reads none, and nothing is noted -- the choice is the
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
    HANDOFF = "handoff"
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
    excluded: FrozenSet[str] = frozenset()
    reported: bool = False
    #: :attr:`nodes` as a reader matches them, built on first use.
    _names: Optional[NodeNames] = field(
        default=None, init=False, repr=False, compare=False
    )

    def ships(self, name: Any) -> bool:
        """Whether the node *name* ships (:attr:`nodes`), so a producer asks in
        its host's own spelling: a DAG path is where the host keeps the node,
        which the file names by its last name, matched through what that
        states (:class:`NodeNames`: a bare name by its leaf, a namespaced one
        only a node of that name). Every node ships when :attr:`nodes` is
        ``None``."""
        names = self._node_names()
        if names is None:
            return True
        return isinstance(name, str) and name.rsplit("|", 1)[-1] in names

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
        """The payload of *spec* as produced in THIS assembly, else -- when a
        *store* is given -- as currently stored, else *default*.

        The one read a consumer of another producer's record needs: fresh
        when both run in one assembly, stored when a tool republishes its own
        record alone at authoring time or a hand-off ships it as stored, and
        *default* for a stored copy the write withholds (:attr:`withheld`) or
        a record it excludes (:attr:`excluded`).
        """
        spec = SceneRecords.resolve(spec)
        if spec.key in self.records:
            produced = self.records[spec.key]
            return produced.payload if produced is not None else default
        if spec.key in self.withheld or spec.key in self.excluded:
            return default
        if store is not None:
            return spec.load(store, default)
        return default

    def refreshes(self, spec: RecordSpec) -> bool:
        """Whether this context's mode refreshes *spec*."""
        if self.mode == self.HANDOFF:
            return spec.kind is Kind.DERIVED
        return True

    def ships_stored(self) -> bool:
        """Whether this write ships some record as the scene stores it --
        one its mode does not refresh (:meth:`refreshes`): a hand-off's
        authored records, which only a host can find false (:meth:`withhold`)."""
        return not all(self.refreshes(spec) for spec in SceneRecords.deliverable())

    def withhold(
        self, vet: Optional[Callable[["ExportContext"], Optional[Mapping[str, str]]]]
    ) -> None:
        """Add to :attr:`withheld` the stored records *vet* -- the host's,
        taking this context -- names, ``{key: why}``. ``None`` vets nothing,
        and a vet that raises withholds nothing, logged: a vet never costs
        the write."""
        if vet is None:
            return
        try:
            self.withheld.update(vet(self) or {})
        except Exception:  # noqa: BLE001 - the write goes on without the vet
            logger.warning(
                "The stored records were not vetted for the write.", exc_info=True
            )


Producer = Callable[[ExportContext], Union[Record, Iterable[Record], None]]


@dataclass(frozen=True)
class _StoredRecord(Record):
    """A record as the scene stores it: :attr:`text` is the stored text,
    written back exactly -- one this reader cannot decode (a newer version,
    damaged text) included -- and :attr:`payload` what this reader makes of
    it (``None`` for such a one). What :attr:`ExportSnapshot.scene_wide`
    keeps of a stored copy the write ships none of."""

    stored: str = ""

    @property
    def text(self) -> str:
        return self.stored


class ExportSnapshot:
    """The records one export ships, assembled once and committed once.

    :meth:`assemble` runs the producers; :meth:`commit` writes the result.
    Between the two the snapshot is a plain object the exporter can read
    (:meth:`channels`, :meth:`summary`), and after the commit it is still
    the truth about what shipped -- no consumer re-reads the carrier.
    """

    def __init__(self, ctx: ExportContext) -> None:
        self.ctx = ctx
        #: key -> the record produced (``None`` = the producer ran and had
        #: nothing to say, so the stored record is cleared on commit).
        self.produced: Dict[str, Optional[Record]] = {}
        #: Keys whose producer raised: logged, and left untouched on commit
        #: rather than cleared -- a failing subsystem must not erase what the
        #: scene last published.
        self.failed: Set[str] = set()
        #: ``ctx.notes`` by the record whose producer noted them, so a host can
        #: offer each note's remedy where it can be acted on.
        self.noted: Dict[str, List[str]] = {}
        #: What :meth:`commit` wrote, key -> text (``None`` = cleared).
        self.written: Dict[str, Optional[str]] = {}
        #: The scene's own copy of each record this write's differs from, which
        #: :meth:`restore_scene_wide` puts back once the write is done: for a
        #: scoped assembly (``ctx.scope``), each export-scoped record the scope
        #: narrowed, as the whole scene produces it (``None`` = cleared), or as
        #: the scene stored it when the write ships it narrowed as stored
        #: (:meth:`commit`); and ``None`` for every
        #: :attr:`RecordSpec.transient` record produced, which the scene never
        #: holds.
        self.scene_wide: Dict[str, Optional[Record]] = {}
        #: Keys of a scoped assembly whose record for the whole scene JSON
        #: cannot carry (:meth:`_assemble_scene_wide`): the scene keeps what
        #: it stored, which :meth:`commit` reads into :attr:`scene_wide`
        #: before it writes.
        self._as_stored: Set[str] = set()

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
            only: Narrow the run to these records (specs or keys).  The mode's
                own filter still applies (a hand-off never refreshes an
                authored record, even when named), and a record the write
                excludes (:attr:`ExportContext.excluded`) is never produced.

        Each producer is isolated: one that raises, or returns something other
        than records, is noted (:attr:`ExportContext.notes`, why it failed)
        and recorded in :attr:`failed`, and every other
        still runs.  A producer may return records for keys other than its
        own; those ride the snapshot like any other.  *ctx* holds ONE assembly's records and
        notes: a reused context starts empty, so no producer reads what an
        earlier assembly produced.  Each note stays on ``snapshot.ctx`` (and
        :attr:`noted`, by record) for an exporter's own report, and is logged
        as a warning unless that report says it (:attr:`ExportContext.reported`).

        Returns:
            The snapshot, not yet committed.

        Raises:
            KeyError, ValueError: *producers* names an undeclared, private or
                handoff record (:meth:`SceneRecords.check_producers`).
        """
        ctx = ctx or ExportContext()
        ctx.records.clear()
        ctx.notes.clear()
        ctx.left_out.clear()
        snapshot = cls(ctx)
        table = dict(zip(SceneRecords.check_producers(producers), producers.values()))
        wanted = None if only is None else {SceneRecords.resolve(k).key for k in only}
        selected = [
            spec
            for spec in table
            if (wanted is None or spec.key in wanted)
            and ctx.refreshes(spec)
            and spec.key not in ctx.excluded
        ]
        running = {spec.key for spec in selected}
        for key, why in ctx.withheld.items():
            # A stored copy the write ships none of: said once, before any
            # producer reads it as none (ctx.record). One this assembly
            # produces is its producer's call.
            if key not in running:
                ctx.note(why)
                snapshot.noted.setdefault(key, []).append(why)
        for spec in SceneRecords.ordered(selected):
            if spec.transient and ctx.mode == ctx.AUTHORING:
                # An authoring publish is no write: a transient record is
                # cleared, never produced -- the scene never holds one (a
                # merge re-deriving what an import brought clears it here).
                snapshot.produced[spec.key] = ctx.records[spec.key] = None
                continue
            before = len(ctx.notes)
            try:
                records = cls._narrowed(ctx, cls._records_of(spec, table[spec](ctx)))
            except Exception as error:  # one subsystem's failure must not block the others
                # Noted, so the export's own report says why (a panel shows
                # that, never this module's log); the traceback stays here.
                logger.debug("Scene record %r was not produced.", spec.key, exc_info=True)
                ctx.note(f"Scene record {spec.key!r} was not produced: {type(error).__name__}: {error}")
                snapshot.failed.add(spec.key)
                continue
            finally:
                if len(ctx.notes) > before:
                    snapshot.noted[spec.key] = ctx.notes[before:]
            own = next((r for r in records if r.spec.key == spec.key), None)
            # The producer's own record first, then any it returned for other
            # keys, so the snapshot reads in producer order.
            snapshot.produced[spec.key] = own
            # Kept even as None: a reader later in this assembly must see
            # "cleared", not fall back to the stored copy the commit is about
            # to clear.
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
        if ctx.scope is not None or ctx.nodes is not None:
            snapshot._assemble_scene_wide(table, selected)
        for key, record in snapshot.produced.items():
            # A transient record describes this write alone: the scene's own
            # copy of it is none, which the exporter's restore puts back.
            if record is not None and record.spec.transient:
                snapshot.scene_wide[key] = None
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

    def _assemble_scene_wide(
        self, table: Mapping[RecordSpec, Producer], selected: Iterable[RecordSpec]
    ) -> None:
        """Fill :attr:`scene_wide`: run each export-scoped producer of this
        scoped assembly again over the whole scene, and keep its record where
        the scope narrowed it. Same scene state as the scoped run, so the
        restore puts back exactly what an unscoped export would have left.

        Silent (:meth:`_silenced`): what a producer says here is either said
        already, about a node the write ships, or about one it does not --
        and the export log is the deliverable's. A producer that fails keeps
        the narrow copy (logged). A whole-scene record JSON cannot carry (a
        number that is not finite) cannot be put back: the scene keeps the
        copy it stored (:attr:`_as_stored`, logged)."""
        whole = replace(
            self.ctx, scope=None, nodes=None, records=dict(self.ctx.records), notes=[]
        )
        for spec in selected:
            if not spec.export_scoped or spec.transient or spec.key in self.failed:
                continue
            try:
                with self._silenced():
                    result = table[spec](whole)
                records = self._records_of(spec, result)
                own = next((r for r in records if r.spec.key == spec.key), None)
            except Exception:  # noqa: BLE001 - the write's own copy still ships
                logger.warning(
                    "Scene record %r was not produced for the whole scene; the "
                    "scene keeps the export's narrowed copy.",
                    spec.key,
                    exc_info=True,
                )
                continue
            shipped = self.produced.get(spec.key)
            # Compared by text, and a payload JSON cannot carry has none.
            try:
                shipped_text = shipped.text if shipped else None
            except Exception:  # noqa: BLE001 - its write fails alone, the stored copy untouched
                continue
            try:
                own_text = own.text if own else None
            except Exception as error:  # noqa: BLE001
                logger.warning(
                    "Scene record %r, as the whole scene produces it, cannot be "
                    "written (%s); the scene keeps the copy it stored.",
                    spec.key,
                    error,
                )
                self._as_stored.add(spec.key)
                continue
            if own_text != shipped_text:
                self.scene_wide[spec.key] = own

    @staticmethod
    @contextlib.contextmanager
    def _silenced():
        """Drop every log record for the duration (``logging.disable``), then
        put back the level that was disabled before."""
        previous = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            yield
        finally:
            logging.disable(previous)

    def restore_scene_wide(self, store) -> Optional["ExportSnapshot"]:
        """Put the scene's own copy of every record this write's differed from
        back on *store* (:attr:`scene_wide`) -- the exporter's restore once
        the write is done, so the carrier the scene keeps (and a later
        hand-off ships as stored) describes all of the scene and nothing of
        the write: a narrowed record whole again, a transient one cleared,
        and a carrier left holding nothing removed
        (:meth:`SceneStoreBase.discard_if_empty`).

        Returns:
            The authoring snapshot committed, or ``None`` when the write's
            records were the scene's own.
        """
        if not self.scene_wide:
            return None
        # The export's provenance and lighting choices, so the restamped
        # handoff block reads as the export's commit left it.
        ctx = ExportContext(
            mode=ExportContext.AUTHORING,
            source=dict(self.ctx.source),
            rendering=dict(self.ctx.rendering),
        )
        restored = type(self).publish(store, self.scene_wide, ctx)
        if not store.channels(Scope.DELIVERABLE):
            # The write's records were all it held: a carrier the export made
            # for them goes with them.
            store.discard_if_empty(Scope.DELIVERABLE)
        return restored

    @classmethod
    def publish(
        cls,
        store,
        records: Mapping[Union[RecordSpec, str], Any],
        ctx: Optional[ExportContext] = None,
    ) -> "ExportSnapshot":
        """Commit *records* that are already in hand -- the AUTHORING-time
        publish a tool makes of its own record, in one call.

        *records* maps a spec (or key) to a :class:`Record`, a payload (made
        into one), or a falsy value (the record is cleared).  The handoff is
        restamped like any commit, so a tool republishing at authoring time
        never leaves the carrier describing what it no longer holds.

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
            if isinstance(value, Record):
                record: Optional[Record] = value
            elif value:
                record = spec.make(value)
            else:
                record = None
            snapshot.produced[spec.key] = record
        snapshot.commit(store)
        return snapshot

    def published(self, record: Union[RecordSpec, str]) -> Optional[str]:
        """The text the commit stored for *record* (a spec or key): ``None``
        where it cleared the record, or refused it -- a payload JSON cannot
        carry, a store that refused the write -- the refusal said once by
        :meth:`commit`, the record left as stored.

        What a tool's authoring publish returns (``snapshot.published(spec)``
        on what :meth:`publish` returned), never its record's ``text``: that
        encodes the payload again, and raises for the very number the commit
        refused, out of the bake or the export that published it.
        """
        return self.written.get(SceneRecords.resolve(record).key)

    # ------------------------------------------------------------------ commit
    def commit(self, store) -> Dict[str, Optional[str]]:
        """Write every produced record to *store* in one pass, then stamp the
        handoff block from what the deliverable carrier now holds.

        A record produced as ``None`` is cleared (its producer ran and had
        nothing to say); a failed producer's record is left as stored.  The
        handoff is stamped only when the carrier holds another channel --
        never manufactured onto an empty carrier -- and cleared when nothing
        else remains, so a lone self-referential channel cannot survive.
        Never creates a carrier for a clear, and never raises for the handoff
        (self-description must not be able to fail an export).  Each write is
        isolated like each producer: one the store refuses (a locked
        attribute), or whose payload cannot be encoded (a key JSON cannot
        carry, a number that is not finite in a deliverable record:
        :meth:`RecordSpec.encode`), is logged and added to :attr:`failed`,
        and the rest are still written. A store that refuses the write whole
        (``SceneStoreBase.WriteRefused``: the scene's carrier would be
        another's) is said ONCE, its fix and no traceback, and noted under
        the first record it refused (:attr:`noted`), for the exporter -- by
        the exporter's report alone where it says the notes
        (:attr:`ExportContext.reported`).

        A write that names the nodes it ships (``ctx.nodes``) ships every
        export-scoped record narrowed to them, the ones this assembly did not
        produce too: a hand-off refreshes only the derived records, so the
        authored ones (the lightmaps, the shadow planes) would otherwise ship
        the whole scene's entries, and the post-write embed their maps. Each
        stored copy narrowed is committed narrowed and kept whole in
        :attr:`scene_wide`, for the exporter's restore. A failed producer's
        record stays as stored. A stored record the write withholds
        (``ctx.withheld``) or excludes (``ctx.excluded``) ships none at all
        -- cleared for the write, kept whole in :attr:`scene_wide` --
        whatever the write names.

        A hand-off leaves the scene as it found it: into a store that holds
        nothing, every record it writes rides the write alone (the scene's
        own copy, in :attr:`scene_wide`, is none), so the exporter's restore
        clears them and removes the carrier made for them. One that holds a
        record has its derived records refreshed, as a hand-off does.

        Returns:
            :attr:`written` -- key -> the text stored (``None`` = cleared).
        """

        from pythontk.core_utils.engines.scene_export.scene_store import (
            StoreWriteRefused,
        )

        held_nothing = self.ctx.mode == ExportContext.HANDOFF and not store.values(Scope.DELIVERABLE)
        refused: Dict[str, List[str]] = {}

        def write(spec: RecordSpec, record: Optional[Record]) -> None:
            try:
                # Encoded here, so a payload JSON cannot carry fails alone.
                text = record.text if record is not None else None
            except ValueError as why:
                # A refusal (a number that is not finite), its reason named:
                # said once, with no traceback.
                logger.warning(
                    "Scene record %r was not written; left as stored: %s", spec.key, why
                )
                self.failed.add(spec.key)
                return
            except Exception:  # noqa: BLE001 -- a key JSON cannot carry: a fault
                logger.warning(
                    "Scene record %r was not written; left as stored.",
                    spec.key,
                    exc_info=True,
                )
                self.failed.add(spec.key)
                return
            try:
                spec.write_text(store, text)
            except StoreWriteRefused as why:  # said once, below
                refused.setdefault(str(why), []).append(spec.key)
                self.failed.add(spec.key)
                return
            except Exception:  # one record's write must not cost the others
                logger.warning(
                    "Scene record %r was not written; left as stored.",
                    spec.key,
                    exc_info=True,
                )
                self.failed.add(spec.key)
                return
            self.written[spec.key] = text

        # A scene written before a record's rename holds it under the old
        # key: moved first, so the writes and the handoff see current keys
        # alone. Never the export's cost.
        try:
            store.migrate()
        except Exception:  # noqa: BLE001
            logger.warning("Scene records were not migrated.", exc_info=True)
        self._keep_stored(store)
        if self.ctx.mode != ExportContext.AUTHORING:
            self._withhold_stored(store)
            if self.ctx.nodes is not None:
                self._narrow_stored(store)
        for key, record in self.produced.items():
            if key in self.failed:
                continue
            spec = record.spec if record is not None else SceneRecords.resolve(key)
            write(spec, record)
        for why, keys in refused.items():
            if not self.ctx.reported:  # else the exporter's report says it
                logger.warning(
                    "Scene records not written (%s): %s", ", ".join(sorted(keys)), why
                )
            self.noted.setdefault(keys[0], []).append(why)
        self._state_the_lighting(store)
        if held_nothing:
            for key, text in self.written.items():
                if text is not None:
                    self.scene_wide.setdefault(key, None)
        return self.written

    def _state_the_lighting(self, store) -> None:
        """Write the ``rendering`` record -- the export's choices
        (:attr:`ExportContext.rendering`) over the recipe, as the records the
        write ships use it -- then the note from what the carrier then holds
        (``HandoffRecord.block``): each record by size, each the scene
        held that the write ships none of, with why, and what a producer left
        out by rule (:attr:`ExportContext.left_out`). A carrier holding no
        other record has nothing to light or describe: neither is written,
        a stale copy of each cleared, and no carrier made to hold one. The
        payloads, not just the keys: each row states what its record calls
        for and nothing more. A failure never costs the export."""
        rendering, handoff = SceneRecords.RENDERING, SceneRecords.HANDOFF
        try:
            present = store.channels(Scope.DELIVERABLE)
            held = {
                key: value
                for key, value in HandoffRecord.payloads(present).items()
                if key != rendering.key
            }
            if held:
                text = rendering.make(
                    HandoffRecord.rendering_record(self.ctx.rendering, held)
                ).text
                rendering.write_text(store, text)
                self.written[rendering.key] = text
                left_out = [
                    f"{key}: {self.ctx.withheld.get(key) or HandoffRecord.EXCLUDED}"
                    for key in self.scene_wide
                    if key in self.ctx.withheld or key in self.ctx.excluded
                ]
                left_out += [
                    f"{key}: {why}" for key, lines in self.ctx.left_out.items() for why in lines
                ]
                note = HandoffRecord.block(
                    "fbx",
                    store.channels(Scope.DELIVERABLE),
                    source=self.ctx.source,
                    left_out=left_out,
                )
                text = handoff.make(note).text
                handoff.write_text(store, text)
                self.written[handoff.key] = text
                return
            for spec in (rendering, handoff):
                if spec.key in present:
                    spec.clear(store)
                    self.written[spec.key] = None
        except Exception:  # noqa: BLE001 - a missing description never costs the export
            logger.debug("Rendering record or note not written.", exc_info=True)

    def _keep_stored(self, store) -> None:
        """Keep in :attr:`scene_wide` the stored text of each record whose
        whole-scene copy JSON cannot carry (:attr:`_as_stored`), read before
        the write replaces it: the restore puts back exactly what the scene
        held (cleared where it held none), as an unscoped export, whose write
        of that record fails, leaves it."""
        while self._as_stored:
            key = self._as_stored.pop()
            spec = SceneRecords.resolve(key)
            try:
                text = spec.read_text(store)
            except Exception:  # noqa: BLE001 - an unreadable copy stays as the write leaves it
                logger.debug("Scene record %r not read.", key, exc_info=True)
                continue
            self.scene_wide[key] = _StoredRecord(spec, spec.decode(text), text) if text else None

    def _withhold_stored(self, store) -> None:
        """Clear for the write each stored record ``ctx.withheld`` or
        ``ctx.excluded`` names that this assembly did not produce (it never
        produces an excluded one), keeping the stored text in
        :attr:`scene_wide` for the exporter's restore. Decided by presence:
        a copy this reader cannot decode (a newer version, damaged text)
        ships none either, and comes back exactly as it was. A record its
        producer failed for stays as stored."""
        for key in (*self.ctx.withheld, *sorted(self.ctx.excluded)):
            if key in self.produced or key in self.failed:
                continue
            spec = SceneRecords.resolve(key)
            try:
                text = spec.read_text(store)
            except Exception:  # noqa: BLE001 - an unreadable copy ships as it is
                logger.debug("Scene record %r not read.", key, exc_info=True)
                continue
            if not text:
                continue
            self.scene_wide[spec.key] = _StoredRecord(spec, spec.decode(text), text)
            self.produced[spec.key] = None

    def _narrow_stored(self, store) -> None:
        """Narrow each export-scoped record *store* holds that this assembly
        did not produce (:attr:`RecordSpec.nodes`) to the nodes the write
        ships, as :meth:`commit` writes it, keeping the stored text in
        :attr:`scene_wide` (put back exactly, never encoded again: a scene
        saved before a delivered record refused NaN can store one that states
        it). A narrowed copy JSON cannot carry ships none (logged), never the
        whole stored copy in its place. A record its producer failed for
        stays as stored."""
        for spec in SceneRecords.deliverable():
            if not spec.export_scoped or spec.nodes is None:
                continue
            if spec.key in self.produced or spec.key in self.failed:
                continue
            try:
                text = spec.read_text(store)
                stored = spec.decode(text)
            except Exception:  # noqa: BLE001 - an unreadable copy ships as it is
                logger.debug("Scene record %r not read.", spec.key, exc_info=True)
                continue
            if not isinstance(stored, Mapping) or not isinstance(
                stored.get(spec.nodes[0]), list
            ):
                # Lists no entry to narrow by: ships as stored, as it always
                # has (a reader refuses a payload not of its shape on its own).
                continue
            narrowed = self.ctx.narrowed(spec, stored)
            if narrowed is stored:
                continue
            shipped = Record(spec, narrowed) if narrowed is not None else None
            try:
                _ = shipped.text if shipped is not None else None  # encoded now: it raises here
            except Exception as error:  # noqa: BLE001 - JSON cannot carry it
                logger.warning(
                    "Scene record %r is not shipped: %s The scene keeps its copy.",
                    spec.key,
                    error,
                )
                shipped = None
            self.scene_wide[spec.key] = _StoredRecord(spec, stored, text)
            self.produced[spec.key] = shipped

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
            parts.append(f"{key} (FAILED, left as stored)")
        return ", ".join(parts)

# !/usr/bin/python
# coding=utf-8
"""The storage contract every DCC scene store implements (:class:`SceneStoreBase`).

**Storage is dumb, records are smart.**  A DCC implements ``read`` / ``write``
/ ``keys`` / ``values`` per :class:`~.scene_records.Scope`, strings only;
encoding, the version envelope, tolerant decoding and clear-on-empty live on
the record (:class:`~.scene_records.RecordSpec`), so the two DCC mirrors cannot
diverge on semantics.  The inspection surface (``dump`` / ``format_dump``), the
project-relative path spelling and the scene crossings (a hand-off manifest's
sections, another scene's carriers merged or discarded through
:class:`~.record_transfer.RecordTransfer`) are written once, here.

Zero-dep and DCC-agnostic, like everything in ``pythontk``.
"""

import contextlib
import json
import logging
import os
import re
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
)

from pythontk.core_utils.engines.scene_export.scene_records import (
    Merge,
    RecordSpec,
    SceneRecords,
    Scope,
)
from pythontk.core_utils.engines.scene_export._stored_entries import Carrier, Node, StoredEntries
from pythontk.core_utils.engines.scene_export.record_ids import RecordIds
from pythontk.core_utils.engines.scene_export.record_transfer import (
    RecordTransfer,
    TransferContext,
)

if TYPE_CHECKING:
    from pythontk.core_utils.engines.scene_export.export_snapshot import ExportContext
    from pythontk.file_utils.workspace import Workspace

logger = logging.getLogger(__name__)

#: The owners' records a store left out, each already named in a warning.
_refused: Set[Tuple[Tuple[str, str], str]] = set()


class SceneStoreBase:
    """The storage contract a DCC implements -- strings per scope, nothing more.

    Subclass with the primitives as classmethods (``read`` / ``write`` /
    ``values``, and ``remove`` where a clear keeps the channel; a store is a
    namespace over the scene, like the DCC ``DataNodes`` classes) and
    ``name``.  The
    inspection surface (:meth:`dump` / :meth:`format_dump`) is inherited, so
    the "Scene Metadata" viewer and the sidecar snapshot read every mirror the
    same way.  Records never call anything else on a store.

    So are the crossings -- a hand-off manifest's sections
    (:meth:`transfer_sections` / :meth:`receive_sections`) and another scene's
    carriers merged or discarded (:meth:`merge_carriers`), each record by its
    rule (:class:`RecordTransfer`).  A DCC supplies its record owners
    (:attr:`OWNERS`) and the few carrier hooks below them; the orchestration
    is written once, here.
    """

    #: The carrier's name per scope, the grouping key ``dump`` reports under.
    NAMES: Dict[Scope, str] = {
        Scope.PRIVATE: "data_internal",
        Scope.DELIVERABLE: "data_export",
    }

    #: Which node of a written file a reader takes each record from, in one
    #: statement for the generated references: :meth:`is_carrier`,
    #: :meth:`is_scene_carrier` and :meth:`reader_values`' precedence, as
    #: every reader of an FBX, a GLB and a USD applies it (the sidecar, the
    #: verifier, the FBX codec, the USD delivery, ``SceneRecords.glb_held``
    #: and its twin, the WebXR viewer's ``recordsOf``, which reads the
    #: module carrier's name by :attr:`CARRIER_NUMBER`, the engine reader's
    #: own port).
    CARRIER_TEXT: str = (
        f"Each record rides the node named exactly "
        f"'{NAMES[Scope.DELIVERABLE]}' at the root of the file's hierarchy "
        f"(in a GLB, a converter's '{SceneRecords.GLB_CONVERTER_ROOT}' "
        "standing for its children), its value a JSON string, which a reader "
        "also takes as a JSON object (the note in a GLB's `asset.extras` is "
        "one); that node is the scene's own and wins, record by record. "
        "A node's name is the last '|' segment of what names it (a '|' "
        f"separates a path's nodes: 'Module|{NAMES[Scope.DELIVERABLE]}' is "
        f"named '{NAMES[Scope.DELIVERABLE]}'). "
        f"Any other node whose name, its namespace aside, is "
        f"'{NAMES[Scope.DELIVERABLE]}' alone or with the number an import "
        f"adds ('{NAMES[Scope.DELIVERABLE]}1', '{NAMES[Scope.DELIVERABLE]}.001', "
        f"'NS:{NAMES[Scope.DELIVERABLE]}', one under a group) is a carrier "
        "too: a record on it is "
        "a module's and counts only where the scene's own holds none, the "
        f"first in file order; a module's '{SceneRecords.HANDOFF.key}' never "
        "describes the file. A key no reader knows is another tool's record, "
        "which a reader ignores, and a user property of any other node is "
        "its host's own, not part of the format: what that host reads back "
        "on its own import (a shadow rig's settings, an effect's animated "
        "channel, the current UV set), which a reader leaves alone; a "
        "delivery leaves out each one a record states whole (a baked "
        "object's marker, a rig's plan)"
    )

    @classmethod
    def name(cls, scope: Scope) -> str:
        """The carrier name *scope* reports under (:attr:`NAMES`)."""
        return cls.NAMES[Scope(scope)]

    #: The number an import adds to the name of a carrier it copies, as each
    #: host numbers one (``data_export1``, ``data_export.001``): a regular
    #: expression Python's ``re`` and JavaScript's ``RegExp`` read alike, so
    #: :meth:`is_carrier` and the WebXR viewer's ``recordsOf`` (through the
    #: generated ``records.js``) read one rule.
    CARRIER_NUMBER: str = r"[0-9]+|\.[0-9]+"
    #: The release whose writer first put a GLB's records on its carrier node
    #: rather than its root extras: the cure a reader names to a file that
    #: still states them there (the WebXR viewer's ``CARRIER.since``, through
    #: the generated ``records.js``), as the scene-data design's rule 6 asks
    #: of a past version.
    CARRIER_SINCE: str = "pythontk 0.30.0"

    @classmethod
    def is_carrier(cls, node_name: Any, scope: Scope = Scope.DELIVERABLE) -> bool:
        """Whether a node named *node_name* is a carrier of *scope* in a
        written file: the scene's own (:meth:`name`), a referenced module's
        (``NS:data_export``), or a copy an import numbered as its host does
        (:attr:`CARRIER_NUMBER`) -- a DAG path and a namespace aside."""
        base = str(node_name or "").rsplit("|", 1)[-1].rsplit(":", 1)[-1]
        own = cls.name(scope)
        return base.startswith(own) and (
            re.fullmatch(f"(?:{cls.CARRIER_NUMBER})?", base[len(own) :]) is not None
        )

    @classmethod
    def is_scene_carrier(
        cls,
        node_name: Any,
        root_level: bool = True,
        scope: Scope = Scope.DELIVERABLE,
    ) -> bool:
        """Whether a node named *node_name* is the scene's own carrier of
        *scope* in a written file: named exactly :meth:`name` (no namespace,
        no number) and at the root of the file's hierarchy.

        Every other carrier (:meth:`is_carrier`) is a module's: a referenced
        module's ``NS:data_export``, an imported one's numbered copy, and a
        grouped module's own-named ``data_export`` under a group -- the root
        of the file is the scene's, a group in it a module's. A reader takes
        each record from the scene's own carrier, and a module's only where
        the scene's carries none (the first in file order); a module's
        ``handoff`` never describes the file. A writer writes only the
        scene's own, created at the root when the scene has none.

        Parameters:
            node_name: The node's name, or its path with the nodes above it
                (``Module|data_export``, a Maya DAG path): a path through a
                parent is not root level.
            root_level: Whether the node sits at the root of the file's
                hierarchy (an FBX Model wired to the scene root; a glTF scene
                root, or a child of the converter's ``RootNode``; an
                imported model's top-level child), for a reader that knows it
                apart from the name.
        """
        path = str(node_name or "").strip("|")
        return bool(root_level) and path == cls.name(scope)

    @classmethod
    def reader_values(
        cls,
        rows: Iterable[Tuple[Any, bool, str, Any]],
        scope: Scope = Scope.DELIVERABLE,
    ) -> Dict[str, Tuple[Any, bool]]:
        """The value a reader of a written file applies for each channel: the
        one place the reader's precedence lives.

        Each channel is the scene's own carrier's (:meth:`is_scene_carrier`),
        else the first module's in file order; a module's ``handoff`` is never
        chosen (it describes that module, not the file), and a node that is
        no carrier (:meth:`is_carrier`: an artist's property of a record's
        name) never.

        Parameters:
            rows: ``(node name or path, root level, channel, value)`` for each
                channel a node holds, in file order -- the name as
                :meth:`is_scene_carrier` takes it, *value* whatever the reader
                keeps (a payload, the node holding it).
            scope: The carriers' scope.

        Returns:
            ``{channel: (value, whether the scene's own carrier holds it)}``.
        """
        handoff = SceneRecords.HANDOFF.key
        chosen: Dict[str, Tuple[Any, bool]] = {}
        for name, root_level, channel, value in rows:
            if not cls.is_carrier(name, scope):
                continue
            own = cls.is_scene_carrier(name, root_level, scope)
            held = chosen.get(channel)
            if held is not None and (held[1] or not own):
                continue
            if own or channel != handoff:
                chosen[channel] = (value, own)
        return chosen

    @classmethod
    def read(cls, scope: Scope, key: str) -> Optional[str]:
        """The string channel *key* in *scope*, or ``None`` when the carrier,
        the channel or a value is absent (a cleared channel reads as ``None``;
        a non-string attribute is not a channel)."""
        raise NotImplementedError

    @classmethod
    def write(cls, scope: Scope, key: str, text: Optional[str]) -> Optional[str]:
        """Store *text* on *key*; ``None`` clears without creating a carrier.
        Returns the carrier's name, or ``None`` when a clear had nothing to do.
        The carrier it makes is the scene's own, never a module's
        (:meth:`is_scene_carrier`): one that holds the name makes room."""
        raise NotImplementedError

    @classmethod
    def remove(cls, scope: Scope, key: str) -> bool:
        """Delete channel *key* from *scope*'s carrier outright -- not cleared
        to ``""`` but gone -- and say whether there was one. A store whose
        clear already deletes inherits this; one that keeps an emptied channel
        (an attribute set to ``""``) deletes it here."""
        if cls.read(scope, key) is None:
            return False
        cls.write(scope, key, None)
        return True

    #: One deliverable carrier of a scene, as :meth:`carriers` gives it.
    Carrier = Carrier

    @classmethod
    def carriers(cls) -> List[Carrier]:
        """Every deliverable carrier of this scene: its own, there or not, then each
        module's (:meth:`_module_carriers`)."""
        return [Carrier(None, cls._carrier_id(), cls.values(Scope.DELIVERABLE)), *cls._module_carriers()]

    @classmethod
    def _module_carriers(cls) -> List[Carrier]:
        """A hook. The deliverable carriers beside the scene's own, in the scene's
        order: one an import left, one under a group, a referenced or linked module's
        (default: none)."""
        return []

    @classmethod
    def write_module(cls, node: Any, key: str, text: Optional[str]) -> None:
        """A hook. Store *text* on *key* of a module's carrier (:attr:`Carrier.node`),
        ``None`` clearing it: what a tool takes back of a module's node (default: a
        store without modules has none)."""
        raise NotImplementedError

    @classmethod
    def nodes_named(cls, names: Iterable[str], carrier: Any = None) -> Optional[Dict[str, Dict[str, str]]]:
        """A hook. The scene's nodes *carrier* (:attr:`Carrier.node`; ``None``: the
        scene's own) means by each of *names* (a namespace kept, no path), by that name:
        each node's names from the scene root, ``|`` joined, and an id no other node
        gets, whatever name it takes, while the scene is open.  A module's names are
        those its own nodes had in its file.

        Returns:
            Optional[Dict[str, Dict[str, str]]]: ``{name: {path: id}}``, a name no
            node has left out; ``None`` (the default) where the store cannot say: a
            name is then its node's.
        """
        return None

    @classmethod
    def nodes_carrying(cls, carrier: Any = None) -> Dict[str, Dict[str, str]]:
        """A hook. The scene's nodes that carry an id of a delivery
        (``SceneRecords.OBJECT_ID``), which each keeps through an import and a copy of it
        has as well, by that id as :meth:`nodes_named` gives those of a name; none that
        stands in another module than *carrier*'s, whose own carrier speaks of it, but a
        copy taken out of one (default: none)."""
        return {}

    @classmethod
    def id_texts(
        cls, nodes: Iterable[Any], keys: Iterable[str]
    ) -> List[Tuple[str, Callable[[str], Any]]]:
        """A hook. Each text the scene's *nodes* have under *keys* (``RecordIds.holders``),
        with what writes another in its place, no step of the person's undo: one would
        take back a part of them. None of a node that a reference or a library holds: it is
        that file's to change (default: none)."""
        return []

    @staticmethod
    def joint_ids(armature: Any) -> Dict[str, str]:
        """``{joint path: the id its bone carries}`` of what a USD's ``Skeleton`` became in
        a scene, *armature* its properties (``RecordIds.JOINTS``)."""
        return RecordIds.joints(armature.get(RecordIds.JOINTS))

    @classmethod
    def nodes_with(cls, ids: Iterable[str]) -> Dict[str, List[str]]:
        """A hook. The paths of the scene's nodes of *ids* (:meth:`nodes_named`), by
        id, one that is gone left out: where a renamed node is now (default: none)."""
        return {}

    @classmethod
    def places(cls, node: Any) -> List[str]:
        """A hook. Where the scene's *node* stands (:meth:`RecordSpec.place`), an
        instanced one's every place, as a record's maker states it and a file of this
        host is read; none for what is not in the scene (default)."""
        return []

    @classmethod
    def places_with(cls, ids: Iterable[str]) -> Dict[str, List[str]]:
        """A hook. :meth:`places` of the scene's nodes of *ids* (:meth:`nodes_named`), by
        id, one that is gone left out (default: their paths, :meth:`nodes_with`)."""
        found = cls.nodes_with(ids).items()
        return {uid: [RecordSpec.place(path.split("|")) for path in paths] for uid, paths in found}

    @classmethod
    def record_paths(cls, **nodes: Any) -> Dict[str, List[Any]]:
        """What an entry states beside the names of *nodes*, each given by the field
        that names it, a list of them by one that lists names: the :meth:`places` of
        each, one that is ``None`` left out."""
        places = {
            field: [*map(cls.places, node)] if isinstance(node, list) else cls.places(node)
            for field, node in nodes.items()
            if node
        }
        return {field + RecordSpec.PATH: each for field, each in places.items() if each}

    @classmethod
    def all_loaded(cls) -> bool:
        """A hook. Whether nothing the scene refers to is unloaded or missing, so a
        name no node has is of a node that is gone (default: it is)."""
        return True

    #: The nodes this scene's stored entries describe, by carrier (:attr:`Carrier.id`),
    #: record key and how an entry names each: what the session saw them to be when they
    #: were stored or the scene was opened (:meth:`learn_nodes`).
    _known: Dict[Optional[str], Dict[str, Dict[Node, FrozenSet[str]]]] = {}

    @classmethod
    def known_nodes(cls, spec: RecordSpec, carrier: Carrier) -> Dict[Node, FrozenSet[str]]:
        """What the session knows of the nodes *carrier*'s *spec* means by name alone, as a
        tool of the scene states them; a delivery's entries mean those that carry an id."""
        return cls._known.get(carrier.id, {}).get(spec.key, {})

    @classmethod
    def _carrier_id(cls) -> Optional[str]:
        """A hook. What tells the scene's own carrier from another that takes its name;
        ``None`` without one, or where the store cannot say (default: the id
        :meth:`nodes_named` gives it)."""
        name = cls.name(Scope.DELIVERABLE)
        return ((cls.nodes_named([name]) or {}).get(name) or {}).get(name)

    @classmethod
    def learn_nodes(
        cls, stated: Optional[Mapping[str, Iterable[Node]]] = None, opened: bool = False
    ) -> None:
        """Take the nodes the stored entries name for the ones their names name now, so
        another node that takes a name later is told apart: each name the session has
        not seen the node of, a module's an import just brought among them, and of the
        scene's own the ones a tool just *stated*. Run after every import and every
        store. Of several nodes a name could mean, one another carrier's entry means is
        that one's: a module brought in twice, each in its own group.

        Parameters:
            stated: The nodes the entries just stored name, by record key: each means
                its node now, whatever it meant before.
            opened: The scene was just opened: the one before it is forgotten, and a
                name no node has, with nothing left to load, means none.
        """
        known, whole = {} if opened else cls._known, opened and cls.all_loaded()
        for carrier in cls.carriers():
            learned = dict(known.get(carrier.id, {}))
            for spec in filter(StoredEntries.applies, SceneRecords.deliverable()):
                again = (stated or {}).get(spec.key, ()) if carrier.node is None else ()
                kept = {n: ids for n, ids in learned.get(spec.key, {}).items() if n not in set(again)}
                if kept.keys() >= set(StoredEntries.named(spec, spec.stored_in(carrier.values))):
                    continue
                others = frozenset().union(
                    *(ids for at, of in known.items() if at != carrier.id for ids in of.get(spec.key, {}).values())
                )
                learned[spec.key] = {**StoredEntries.known(cls, spec, carrier, whole, others), **kept}
            known = {**known, carrier.id: learned}
        cls._known = known

    @classmethod
    def note_nodes(cls, opened: bool = False, brought: Iterable[Any] = ()) -> None:
        """:meth:`learn_nodes` once a file is in the scene, imported or *opened*, with
        its nodes named as they stay: what every import ends with, and a host's own
        after an open or an import a person ran. Never raises: neither fails on this.

        Parameters:
            brought: The nodes an importer of ours made: what they hold of the file's
                ids gets a stamp of this import's own first (``RecordIds.renewed``).
        """
        try:
            if brought:
                cls._renew(brought)
            cls.learn_nodes(opened=opened)
        except Exception:  # noqa: BLE001 -- see above
            logger.warning(
                "Which nodes the scene's records mean was not noted: one renamed from here on may lose its entry.",
                exc_info=True,
            )

    @classmethod
    def _renew(cls, brought: Iterable[Any]) -> None:
        """Give all the nodes *brought* in hold ids in a stamp of its own, or none of it:
        a list and its objects say one."""
        held, done = cls.id_texts(brought, RecordIds.holders()), []
        try:
            for (text, write), new in zip(held, RecordIds.renewed(text for text, _ in held)):
                write(new)
                done.append((text, write))
        except Exception as error:  # noqa: BLE001 -- a locked one: what came in stays whole
            for text, write in done:
                write(text)
            logger.warning(
                "What came in keeps the ids of its file: %s. Bring that file in only once: "
                "two of it would share them.",
                str(error).strip(" .\n"),
            )

    @classmethod
    def settle_nodes(cls) -> List[str]:
        """Say in this file's records what the session knows of their nodes, for a save:
        what tells nodes apart may end with it. Each entry names its node as the scene
        does now, and one whose node is gone, or whose name another node took, says so
        (``StoredEntries.saved``); none is dropped, for an undo can bring a node back.

        Returns:
            The keys of the records that changed.
        """
        changed, stated = [], {}
        for spec in filter(StoredEntries.applies, SceneRecords.deliverable()):
            bodies = StoredEntries.saved(cls, spec)
            for node, body in bodies.items():
                text = spec.encode(body) if body else None
                if node is None:
                    cls.write(spec.scope, spec.key, text)
                    stated[spec.key] = StoredEntries.named(spec, body, standing=True)
                else:
                    cls.write_module(node, spec.key, text)
            changed += [spec.key] if bodies else []
        if changed:
            cls.learn_nodes(stated)
            cls._restamp()
        return changed

    @classmethod
    def _restamp(cls) -> None:
        """State again what the scene's own carrier holds, its note."""
        from pythontk.core_utils.engines.scene_export.export_snapshot import ExportContext, ExportSnapshot

        note = SceneRecords.HANDOFF.load(cls) or {}
        source = (note.get("extras") or {}).get("source") or {}
        ExportSnapshot.publish(cls, {}, ExportContext(mode=ExportContext.AUTHORING, source=source))

    @classmethod
    def unshipped(cls, ctx: "ExportContext") -> Optional[str]:
        """What to tell the person whose selection leaves the data node out of the file
        *ctx* writes: whose records the file does not state. ``None`` where it holds the
        node (``ExportContext.ships_carrier``) or the scene has no record."""
        if ctx.ships_carrier:
            return None
        held = [carrier.values for carrier in cls.carriers()]
        owners = dict.fromkeys(s.owner for s in SceneRecords.deliverable() if any(map(s.text_in, held)))
        owners.pop(SceneRecords.HANDOFF.owner, None)  # the export itself, no tool of the scene's
        if not owners:
            return None
        return (
            f"The file states nothing of what the scene's tools recorded ({', '.join(owners)}): "
            f"the selection leaves out the data node, {cls.name(Scope.DELIVERABLE)}. Export it as well, or use "
            "the Scene Exporter."
        )

    @classmethod
    def described(cls, spec: RecordSpec, nodes: Iterable[str]) -> List[str]:
        """The ones of *nodes*, by name or by path, an entry this scene stores of
        *spec* describes, a module's too -- marked by its tool or not: what a revert
        takes back."""
        return StoredEntries.describing(cls, spec, nodes)

    @classmethod
    def migrate(cls) -> List[str]:
        """Bring this scene's records to the current keys, once: a record a
        scene stored under a key it has since been renamed from
        (:attr:`RecordSpec.renamed_from`) is moved to its key -- a value
        already under the key wins -- and a record retired whole
        (:attr:`SceneRecords.RETIRED`) is removed. Run when a scene is opened and
        before a tool stores its record; a migrated scene has nothing to move.

        Returns:
            The retired keys this scene held, in the order handled.
        """
        found: List[str] = []
        for spec in cls.records():
            for old in spec.renamed_from:
                text = cls.read(spec.scope, old)
                if text is not None and cls.read(spec.scope, spec.key) is None:
                    cls.write(spec.scope, spec.key, text)
                # Removed whatever it held: a channel a clear emptied reads
                # None, and a store that keeps one deletes it here.
                if cls.remove(spec.scope, old):
                    found.append(old)
        for key in SceneRecords.RETIRED:
            if cls.remove(Scope.DELIVERABLE, key):
                found.append(key)
        if found:
            logger.info(
                "Scene records moved to their current keys: %s.", ", ".join(found)
            )
        return found

    @classmethod
    def values(cls, scope: Scope) -> Dict[str, Any]:
        """Every user value the carrier holds, strings and otherwise, in a
        JSON-serializable form -- the inspection read."""
        raise NotImplementedError

    @classmethod
    def keys(cls, scope: Scope) -> List[str]:
        """The names of everything :meth:`values` reports for *scope*."""
        return list(cls.values(scope))

    @classmethod
    def channels(cls, scope: Scope) -> Dict[str, str]:
        """The non-empty STRING channels of *scope* -- what a handoff describes."""
        return {k: v for k, v in cls.values(scope).items() if isinstance(v, str) and v}

    @staticmethod
    def _decode(raw: str) -> Any:
        """*raw* parsed as JSON, or unchanged when it is not (a few channels
        carry plain wire strings)."""
        try:
            return json.loads(raw)
        except (ValueError, TypeError):
            return raw

    @classmethod
    def dump(cls, decode: bool = True) -> Dict[str, Dict[str, Any]]:
        """Every channel the scene actually carries, grouped by carrier name.

        Discovers whatever is stored rather than the declared keys, so a new
        producer appears with no edit here.  String values that are valid
        JSON are parsed when *decode*; non-string values (a keyed enum, a
        weight float) are returned as-is; cleared channels are skipped; an
        absent carrier contributes an empty dict.
        """
        return {
            cls.name(scope): cls._dumped(cls.values(scope), decode)
            for scope in (Scope.PRIVATE, Scope.DELIVERABLE)
        }

    @classmethod
    def _dumped(cls, values: Mapping[str, Any], decode: bool) -> Dict[str, Any]:
        """*values* by :meth:`dump`'s rules -- absent and cleared channels
        skipped, strings JSON-decoded when *decode*, the rest as-is -- for a
        store that dumps one carrier of several (``dump_export_nodes``)."""
        return {
            key: cls._decode(value) if decode and isinstance(value, str) else value
            for key, value in values.items()
            if value is not None and value != ""
        }

    @classmethod
    def scene_path(cls) -> str:
        """The open scene's file, ``""`` while it is unsaved -- and in this
        base: a DCC store answers for its open file.  What the project root
        and the writer stamp derive from."""
        return ""

    @classmethod
    def project_root(cls) -> Optional[str]:
        """This scene's own project root -- what its :attr:`RecordSpec.paths`
        records are spelled from (``FileUtils.portable_path``): the project
        the scene FILE lives in (:meth:`project_root_of` of
        :meth:`scene_path`), never the one a session has set.  ``None`` while
        the scene is unsaved."""
        return cls.project_root_of(cls.scene_path())

    @classmethod
    def writer_stamp(cls) -> str:
        """This scene's file as a record stamps its writer: spelled from the
        scene's own project (``FileUtils.portable_path``), ``""`` while
        unsaved.  What a record stores to say which scene file made it -- a
        Save As copy carries every record verbatim (the lightmap writers, the
        hierarchy baseline) -- read back by :meth:`written_here`.  The record
        declares the stamp a path (:attr:`RecordSpec.paths`), so a save into
        another project re-spells it and the copy still names its source."""
        return cls.writer_stamp_of(cls.scene_path())

    @classmethod
    def writer_stamp_of(cls, scene_path: Optional[str]) -> str:
        """*scene_path* as a writer stamp: spelled from ITS own project
        (:meth:`project_root_of`), ``""`` for none -- :meth:`writer_stamp`'s
        answer for the open scene, and a save hook's for the file about to be
        written (:meth:`SceneRecords.stamp_unsaved`)."""
        from pythontk.file_utils._file_utils import FileUtils
        from pythontk.file_utils.remote_paths import RemotePaths

        if not scene_path:
            return ""
        return FileUtils.portable_path(RemotePaths.of_run().here(scene_path), cls.project_root_of(scene_path))

    @classmethod
    def written_here(cls, stamp: Optional[str], in_scene: bool = False) -> bool:
        """Whether a record stamped *stamp* (:meth:`writer_stamp`) is this
        scene's own (``FileDependencies.written_here``): this file, a file
        that is gone (the scene was renamed or moved), or ``""`` while the
        scene is still unsaved.  ``None`` (no stamp) is nobody's.

        The file a Save As came from (:attr:`SceneRecords.SAVED_FROM`), once
        gone, is read by one of two rules:

        - *A file on disk* (a map, a shadow image, a sent mesh) stays that
          scene's, which may still read it wherever it was archived.  A scene
          renamed by a Save As and a delete looks the same from here, and pays
          for it: its next redraw or re-bake writes new files and the old ones
          stay, and its next Update Mesh asks once.
        - *A record kept in the scene* (*in_scene*, a record whose
          :attr:`RecordSpec.stamps_files` is false) is this scene's: no other
          holds it."""
        from pythontk.file_utils.file_dependencies import FileDependencies

        if stamp and not in_scene and stamp != cls.writer_stamp():
            if stamp in SceneRecords.SAVED_FROM.load(cls, {}).values():
                return False
        return FileDependencies.written_here(
            stamp, cls.scene_path(), cls.project_root()
        )

    @staticmethod
    def project_root_of(scene_path: Optional[str]) -> Optional[str]:
        """The project *scene_path* lives in: its nearest marked ancestor, else
        its own folder (``Workspace.for_path``).  ``None`` without a path, or
        when its folder does not exist.  In a script run for another machine, the
        project there of a scene it sent (``RemotePaths.project_of``)."""
        if not scene_path:
            return None
        from pythontk.file_utils.workspace import Workspace
        from pythontk.file_utils.remote_paths import RemotePaths

        paths = RemotePaths.of_run()
        asked = paths.here(scene_path) if paths.pairs else scene_path
        if asked != scene_path:
            return paths.project_of(scene_path) or os.path.dirname(asked)
        workspace = Workspace.for_path(scene_path)
        return workspace.root if workspace is not None else None

    # -- the project the scene's files go to ----------------------------------
    #: Scene files opened in place of another, a scratch copy in temp:
    #: normcased path -> that source (:meth:`set_scene_source`).
    _scene_sources: Dict[str, str] = {}

    @classmethod
    def set_scene_source(
        cls, scene: str, source: Optional[str] = None
    ) -> Optional[str]:
        """Record that the scene file *scene* stands in for the scene *source*.

        A foreign scene opened as new is a scratch copy in temp
        (``ScratchTwins``), but the work in it belongs to its source's project:
        :meth:`scene_workspace` resolves such a scene as its source, and its
        first save leaves temp (:meth:`twin_save_target`). Held for the session.

        Parameters:
            scene: The file opened in place of *source*.
            source: The scene it stands in for; ``None`` forgets *scene*.

        Returns:
            The recorded source (absolute), or ``None``.
        """
        if not scene:
            return None
        key = os.path.normcase(os.path.abspath(scene))
        if not source:
            cls._scene_sources.pop(key, None)
            return None
        cls._scene_sources[key] = os.path.abspath(source)
        cls._arm_twin_save()
        return cls._scene_sources[key]

    @classmethod
    def scene_source(cls, scene: Optional[str] = None) -> Optional[str]:
        """The scene the scene file *scene* (default: the open one) stands in
        for (:meth:`set_scene_source`), or ``None``."""
        if scene is None:
            scene = cls.scene_path()
        if not scene:
            return None
        return cls._scene_sources.get(os.path.normcase(os.path.abspath(scene)))

    @classmethod
    def twin_save_target(cls, scene: Optional[str] = None) -> Optional[str]:
        """Where a save of the stand-in *scene* lands instead of temp, or
        ``None`` when it saves where it is.

        A scene opened in place of a source (:meth:`set_scene_source`) that
        lives in the temp root is a scratch twin: saved as it is, real work
        would sit in a folder the age sweep reclaims. Its first save goes to
        the source's project scenes folder under the twin's own name
        (``<stem>_<ext>``: what it was converted from), never over a file
        already there.

        Parameters:
            scene: The stand-in scene file; ``None`` is the open one.

        Returns:
            The path to save to, or ``None``.
        """
        from pythontk.file_utils._file_utils import FileUtils
        from pythontk.file_utils.temp_artifacts import TempArtifacts
        from pythontk.file_utils.workspace import Workspace

        if scene is None:
            scene = cls.scene_path()
        source = cls.scene_source(scene) if scene else None
        if not source or not TempArtifacts.contains(scene):
            return None
        workspace = Workspace.for_scene(source, session_root=cls._session_root())
        if workspace is None:
            return None
        folder = workspace.scene_dir
        stem, ext = os.path.splitext(os.path.basename(scene))
        try:
            taken = os.listdir(folder)
        except OSError:
            taken = []
        return FileUtils.unique_path(folder, stem, ext, claims=taken)

    @classmethod
    def scene_workspace(cls) -> Optional["Workspace"]:
        """The project the open scene's files belong to, or ``None`` without one.

        ``Workspace.for_scene``, one rule for every host: the scene file's
        nearest marked ancestor, else the session's project when it holds the
        scene, else the scene's folder; while the scene is unsaved, the
        session's project. A scene opened in place of another
        (:meth:`scene_source`) is resolved as its source. Where every permanent
        file a tool writes for this scene resolves its folder
        (``.cache_dir(kind)``, ``.source_images_dir``, ``.images_dir()``), and
        the boundary a tool keeps when it writes, renames or retires files: a
        folder two projects share is the other one's too. Unlike
        :meth:`project_root`, which the path records are spelled from, the
        session's project counts.
        """
        from pythontk.file_utils.workspace import Workspace

        scene = cls.scene_path()
        return Workspace.for_scene(
            cls.scene_source(scene) or scene, session_root=cls._session_root()
        )

    @classmethod
    def scene_project_root(cls) -> Optional[str]:
        """The root of :meth:`scene_workspace`, or ``None`` without a project."""
        workspace = cls.scene_workspace()
        return workspace.root if workspace is not None else None

    @classmethod
    def scene_source_images_dir(cls, subfolder: str = "", create: bool = False) -> str:
        """Where a tool's generated maps for the open scene go by default.

        The scene project's texture folder (its ``sourceImages`` rule,
        ``Workspace.source_images_dir``) plus *subfolder*, one per output kind
        (``"baked"``, ``"uv_transfer"``): the same folder in every host.

        Parameters:
            subfolder: A folder under the texture folder; ``""`` for the
                folder itself.
            create: Create the folder.

        Returns:
            The folder (absolute), or ``""`` when the scene has no project.
        """
        workspace = cls.scene_workspace()
        if workspace is None:
            return ""
        folder = os.path.normpath(os.path.join(workspace.source_images_dir, subfolder))
        if create:
            os.makedirs(folder, exist_ok=True)
        return folder

    @classmethod
    def _session_root(cls) -> Optional[str]:
        """A hook. The project the host's session has set, when it is a folder
        (default: none)."""
        return None

    @classmethod
    def _arm_twin_save(cls) -> None:
        """A hook. See that a stand-in's save goes to :meth:`twin_save_target`
        (default: a store that saves nothing has nothing to catch)."""

    @classmethod
    def ensure_path_rebase(cls) -> bool:
        """A hook. See that every save of the scene re-spells its path records
        (:meth:`rebase_paths`) and runs the hooks of the files that wait for one
        (``PendingFiles.saving``); whether it will (default: a store that saves
        nothing has nothing to watch)."""
        return False

    @classmethod
    def rebase_paths(cls, old_base: Optional[str], new_base: Optional[str]) -> int:
        """Re-spell this scene's path records from *old_base* to *new_base*
        (:meth:`SceneRecords.rebase_paths`) -- what a DCC's save hook calls
        when a save moves the scene into another project.  Returns how many
        entries changed."""
        changed = SceneRecords.rebase_paths(cls, old_base, new_base)
        if changed:
            logger.info(
                "%d scene-record path(s) re-spelled for the project %s.",
                changed,
                new_base or "(none)",
            )
        return changed

    @classmethod
    def respell_for_write(
        cls,
        target: str,
        old_base: Optional[str],
        first_save: bool = False,
        saved_from: Optional[str] = None,
    ) -> Dict[Tuple[Scope, str], Optional[str]]:
        """Ready the path records for this scene written as *target* -- a
        save, a copy, an export into a scene file -- and return them as they
        were.

        Re-spelled from *old_base*, the project they are spelled from now, to
        *target*'s (:meth:`rebase_paths`), so the written file resolves them
        from where IT lives; on the scene's *first_save* every ``""`` writer
        stamp is given *target*'s (:meth:`SceneRecords.stamp_unsaved`); on a
        save of the open scene (*saved_from*) every stamp naming a scene file
        that is gone is given that scene's (:meth:`SceneRecords.adopt_gone_stamps`),
        and a Save As notes the file it leaves (:meth:`SceneRecords.note_saved_from`).
        What both DCCs' save hooks call; a write that leaves the open scene
        where it was -- a copy, an autosave, a failed save -- hands the
        returned snapshot to :meth:`restore_path_records` afterwards.

        Parameters:
            target: The file being written.
            old_base: The project the records are spelled from now (``None``
                while the scene was unsaved: its entries are absolute).
            first_save: Whether this write gives an unsaved scene its file.
            saved_from: The open scene's file before this write (``""`` while
                unsaved) when the write saves the open scene; ``None`` for a
                copy, which adopts nothing. A gone writer's stamps go to it
                while it is still on disk -- after a Save As it reads them as
                its own, so the new file must name it -- else to *target*.

        Returns:
            The path records' stored text before the write
            (:meth:`path_records`).
        """
        snapshot = cls.path_records()
        new_base = cls.project_root_of(target)
        if new_base is not None:
            cls.rebase_paths(old_base, new_base)
        if first_save:
            SceneRecords.stamp_unsaved(cls, cls.writer_stamp_of(target))
        if saved_from is not None:
            from pythontk.file_utils._file_utils import FileUtils

            base = new_base if new_base is not None else old_base
            heir = target
            if saved_from and os.path.isfile(saved_from):
                heir = saved_from
            stamp = cls.writer_stamp_of(heir)
            heir_base = cls.project_root_of(heir)
            if heir_base != base:
                stamp = FileUtils.rebase_portable_path(stamp, heir_base, base)
            SceneRecords.adopt_gone_stamps(cls, stamp, base)
            left = stamp if heir == saved_from else ""
            SceneRecords.note_saved_from(cls, left, cls.writer_stamp_of(target))
        return snapshot

    @classmethod
    def path_records(cls) -> Dict[Tuple[Scope, str], Optional[str]]:
        """The stored text of every path record (:attr:`RecordSpec.paths`),
        by ``(scope, key)`` -- the snapshot :meth:`restore_path_records` puts
        back exactly, where re-spelling back could normalize an entry."""
        return {
            (spec.scope, spec.key): cls.read(spec.scope, spec.key)
            for spec in cls.records()
            if spec.paths
        }

    @classmethod
    def restore_path_records(
        cls, snapshot: Mapping[Tuple[Scope, str], Optional[str]]
    ) -> int:
        """Put the path records back as *snapshot* (:meth:`path_records`) holds
        them; returns how many records changed."""
        changed = 0
        for (scope, key), text in snapshot.items():
            if cls.read(scope, key) != text:
                cls.write(scope, key, text)
                changed += 1
        return changed

    @classmethod
    def format_dump(cls, decode: bool = True) -> str:
        """Pretty JSON of :meth:`dump`, or ``""`` when nothing is stored."""
        data = cls.dump(decode=decode)
        if not any(data.values()):
            return ""
        return json.dumps(data, indent=2, ensure_ascii=False, default=str)

    # --------------------------------------------------------------- crossings
    #: The DCC owners of records that keep state BESIDE the record -- a
    #: membership set, a parked curve, an in-memory store to reload -- as
    #: record key -> ``(module, class)``, resolved lazily (:meth:`owners`).  An
    #: owner defines any of the hooks the crossings look for:
    #:
    #: - ``transfer_out(ctx)`` -- the record's hand-off payload (without it,
    #:   the stored record crosses as data);
    #: - ``transfer_in(payload, ctx)`` -- land a received payload (without it,
    #:   the payload merges by the record's rule);
    #: - ``merge_carrier(carriers, other, ctx)`` -- another scene's carriers
    #:   were merged into this scene's (an imported reference): carry over
    #:   what sits beside the records and refresh whatever caches them;
    #: - ``discard_carrier(carriers, other, ctx)`` -- they were discarded
    #:   instead: remove what sat beside the records nobody keeps, and drop
    #:   whatever caches them (a discarded carrier the import adopted was
    #:   the scene's own until now);
    #: - ``flush_pending()`` -- store what the owner holds but has not
    #:   written yet (:meth:`flush_owners`, before any crossing reads the
    #:   records).
    #:
    #: *other* is ``{RecordSpec: payload}`` (:meth:`RecordTransfer.payloads`).
    #: A private record :class:`SceneRecords` does not declare is declared by
    #: its owner, in ``RECORDS`` (a tuple of :class:`RecordSpec`): the tool's
    #: own bookkeeping, which no other package reads, so none has to list it.
    #: The store keeps it as it keeps the library's (:meth:`records`).
    #:
    #: A record needing none of this has no row: declaring it
    #: (:class:`SceneRecords`) is all it takes to cross -- a record with a
    #: section of its own through its codec's ``section_out`` /
    #: ``section_in`` (the section's wire shape is the codec's, never the
    #: bare record's), any other as the stored record, respelled.
    OWNERS: Dict[str, Tuple[str, str]] = {}
    #: The DCC this store serves (``"maya"``, ``"blender"``): the host whose
    #: registered owners (:meth:`SceneRecords.registered_hooks`) join
    #: :attr:`OWNERS`. ``None`` reads none.
    HOST: Optional[str] = None

    @classmethod
    def owner_rows(cls) -> Dict[str, Tuple[str, str]]:
        """:attr:`OWNERS` with the owners installed packages register for
        :attr:`HOST` -- a tool outside the library declares its own row. A key
        both name keeps the library's row."""
        rows = dict(cls.OWNERS)
        if cls.HOST:
            for key, (module, owner, _method) in SceneRecords.registered_hooks(
                cls.HOST, "owner"
            ).items():
                if key in rows:
                    logger.debug("Registered owner of %r ignored: %s owns it.", key, rows[key])
                    continue
                rows[key] = (module, owner)
        return rows

    @classmethod
    def records(cls) -> List[RecordSpec]:
        """Every record this store keeps: :class:`SceneRecords`' own, then each
        private one its owner declares (:attr:`OWNERS`: ``RECORDS``), the
        owner's module imported on first use.

        What a scene's upkeep walks (a renamed key, a moved path, a writer's
        stamp) and how another scene's copy meets this one's, so a tool's
        record gets both by being declared. One a store cannot keep
        (:meth:`_unkept`) is left out and named once, never raised: this runs
        inside a save and a scene's open."""
        specs = SceneRecords.all()
        taken = {key for s in specs for key in (s.key, *s.renamed_from)}
        for key, row in cls.owner_rows().items():
            if key in taken:
                continue  # the library's own, or declared by an earlier row
            if SceneRecords.resolve_row(f"Owner of {key!r}", *row, log=logger) is None:
                continue
            declared = getattr(SceneRecords.resolve_class(*row), "RECORDS", ())
            spec = next((s for s in declared if s.key == key), None)
            if spec is None:
                continue
            problem = cls._unkept(spec, taken)
            if problem:
                if (row, key) not in _refused:
                    _refused.add((row, key))
                    logger.warning("%s.%s.RECORDS: %r %s; not kept.", *row, key, problem)
                continue
            taken.update((spec.key, *spec.renamed_from))
            specs.append(spec)
        return specs

    @staticmethod
    def _unkept(spec: RecordSpec, taken: Iterable[str]) -> Optional[str]:
        """Why a store cannot keep *spec*, declared by its owner; ``None`` when
        it can. *taken* are the keys other records hold."""
        if spec.scope is not Scope.PRIVATE:
            return "ships with a delivery, so SceneRecords declares it"
        if spec.merge not in (Merge.OWN, Merge.UNION):
            return "says nothing of another scene's copy (merge: Merge.OWN or Merge.UNION)"
        held = sorted({spec.key, *spec.renamed_from} & set(taken))
        if held:
            return f"takes a key another record has ({', '.join(held)})"
        if spec.stamps and (
            not spec.paths
            or (
                spec.path_keys is not None
                and not set(spec.stamp_keys or ("",)) <= set(spec.path_keys)
            )
        ):
            return "has a writer stamp that is not among its paths"
        return None

    @classmethod
    def owner(cls, key: str) -> Optional[Any]:
        """The class :attr:`OWNERS` names for record *key*, or ``None`` when it
        names none or it does not import.

        How a part ranked BELOW a record's owner reaches it without importing
        upward: the shot store sits above the render-effect and audio tools,
        which read the scene's effect recipe through it.
        """
        row = cls.owner_rows().get(key)
        if not row:
            return None
        try:
            return SceneRecords.resolve_class(*row)
        except Exception:  # noqa: BLE001 - a missing owner answers None
            logger.debug("Record owner %s.%s unavailable.", *row)
            return None

    @classmethod
    def owners(cls) -> Dict[str, Any]:
        """:attr:`OWNERS` resolved to classes.  One that does not import is
        left out, and its record then crosses as plain data."""
        resolved: Dict[str, Any] = {}
        for key, (module, owner) in cls.owner_rows().items():
            try:
                resolved[key] = SceneRecords.resolve_class(module, owner)
            except Exception:  # noqa: BLE001 - a missing owner never costs a crossing
                logger.debug("Record owner %s.%s unavailable.", module, owner)
        return resolved

    @classmethod
    def transfer_sections(
        cls, spell: Optional[Callable[[str], str]] = None, objects=None
    ) -> Dict[str, Any]:
        """What a hand-off producer adds to its manifest: every portable record
        this scene holds (:meth:`RecordTransfer.sections`), names spelled by
        *spell* -- the carrier's spelling, the one the manifest's other
        sections use -- and scoped to *objects* where an owner scopes
        (memberships, ledger claims).  ``{}`` when there is nothing to send; a
        record that could not be sent is logged, never fatal."""
        ctx = TransferContext(
            rename=spell,
            objects=None if objects is None else [str(o) for o in objects],
            path_base=cls.project_root(),
        )
        cls.flush_owners()
        sections = RecordTransfer.sections(cls, ctx, cls.owners())
        cls._log_notes(ctx)
        return sections

    @classmethod
    def receive_sections(
        cls,
        manifest: Optional[Mapping[str, Any]],
        resolve: Optional[Callable[[str], Optional[str]]] = None,
        source: str = "",
        place: bool = False,
        **adapters: Any,
    ) -> "TransferContext":
        """Land a hand-off manifest's records in this scene
        (:meth:`RecordTransfer.receive`): each to its owner's ``transfer_in``,
        else merged by its rule.  *resolve* maps the carrier's spelling to the
        imported object; *place* says this scene takes the sent one's place
        (:attr:`TransferContext.place`); *adapters* are what an owner asks for by name
        (``converted``, ``frame_offset``, ``stand_in``).  Best-effort per record: the
        returned context's notes are the report, each logged as well."""
        ctx = TransferContext(
            rename=resolve,
            source=source,
            adapters=adapters,
            path_base=cls.project_root(),
            place=place,
        )
        cls.flush_owners()
        RecordTransfer.receive(manifest or {}, cls, ctx, cls.owners())
        cls._log_notes(ctx)
        return ctx

    @classmethod
    def flush_owners(cls) -> None:
        """Store what every owner (:attr:`OWNERS`) holds but has not written
        yet (its ``flush_pending``) -- a crossing reads the records, and a
        store that writes on idle can hold a change its record lacks.

        The hand-off routes call it themselves.  An importer calls it BEFORE
        the other scene's nodes land (:meth:`merge_carriers` cannot): a scene
        with no carrier of its own adopts the import's, and flushed after,
        the scene's pending state would be written into that carrier -- over
        the records a merge was to keep, or into the one a discard removes.
        """
        for key, owner in cls.owners().items():
            flush = getattr(owner, "flush_pending", None)
            if flush is None:
                continue
            try:
                flush()
            except Exception:  # noqa: BLE001 - the crossing reads what is stored
                logger.warning(
                    "%s: pending changes were not stored.", key, exc_info=True
                )

    @classmethod
    def merge_plan(cls, carriers: Mapping[Any, Any]) -> "RecordTransfer":
        """*carriers* (another scene's, by scope) against this scene's own:
        what a merge would bring in.  ``is_empty`` means nothing a merge
        keeps, so there is no question to ask before the carriers go."""
        return RecordTransfer.between(
            cls,
            {
                scope: cls._carrier_values(carrier)
                for scope, carrier in cls._foreign_carriers(carriers).items()
            },
        )

    @classmethod
    def merge_carriers(
        cls,
        carriers: Mapping[Any, Any],
        rename=None,
        source: str = "",
        adapters: Optional[Mapping[str, Any]] = None,
        source_path_base: Optional[str] = None,
    ) -> "TransferContext":
        """Merge another scene's *carriers* -- an imported reference's, made
        local -- into this scene's, then remove them.

        Each record merges by its declared rule (:meth:`RecordTransfer.apply`),
        what it states of its nodes joining what this scene's own does
        (``StoredEntries.joined``);
        what a carrier holds beside its records (a keyed attribute) moves to
        this scene's carrier (:meth:`_carry_attributes`); every owner
        (:attr:`OWNERS`) carries over what sits beside its record.  Then the
        carriers go, so nothing is left holding records no tool reads; a
        deliverable computed from the scene is each write's to state.  A carrier
        holding a record that did not merge (``TransferContext.failed``) stays,
        holding those alone (:meth:`_keep_unmerged`).  A carrier that IS this scene's own (the
        import adopted it: this scene had none) is left alone.  The importer
        calls :meth:`flush_owners` before the other scene's nodes land.

        Parameters:
            carriers: ``{scope: carrier}`` of the other scene's carriers.
            rename: The other scene's names -> this scene's
                (:attr:`TransferContext.rename`); ``None`` when nothing moved.
            source: The other scene's name, for the notes.
            adapters: DCC facts an owner's hook asks for by name
                (:attr:`TransferContext.adapters`) -- what the crossing knows
                and the records do not, such as which datablocks the other
                scene brought.
            source_path_base: The other scene's own project root -- its
                :attr:`RecordSpec.paths` records are spelled from it, and
                arrive re-spelled from this scene's (:meth:`project_root`).

        Returns:
            TransferContext: its ``notes`` are what the merge changed or could
            not keep -- the report the caller shows (each is logged too).
        """
        return cls._settle_carriers(
            carriers,
            rename,
            source,
            keep=True,
            adapters=adapters,
            source_path_base=source_path_base,
        )

    @classmethod
    def discard_carriers(
        cls,
        carriers: Mapping[Any, Any],
        rename=None,
        source: str = "",
        adapters: Optional[Mapping[str, Any]] = None,
        source_path_base: Optional[str] = None,
    ) -> "TransferContext":
        """Remove another scene's *carriers* without merging their records --
        the answer "don't merge" to :meth:`merge_plan`'s question.  Owners
        remove what sat beside the dropped records.  Unlike a merge,
        a carrier the import adopted as this scene's own goes too: it was
        adopted only because this scene had none.  As for a merge, the
        importer calls :meth:`flush_owners` before the other scene's nodes
        land -- an owner reloads what it holds from the records left."""
        return cls._settle_carriers(
            carriers,
            rename,
            source,
            keep=False,
            adapters=adapters,
            source_path_base=source_path_base,
        )

    @classmethod
    def _settle_carriers(
        cls,
        carriers: Mapping[Any, Any],
        rename,
        source: str,
        keep: bool,
        adapters: Optional[Mapping[str, Any]] = None,
        source_path_base: Optional[str] = None,
    ) -> "TransferContext":
        """:meth:`merge_carriers` (*keep*) / :meth:`discard_carriers`."""
        ctx = TransferContext(
            rename=rename,
            source=source,
            adapters=dict(adapters or {}),
            path_base=cls.project_root(),
            source_path_base=source_path_base,
        )
        live = cls._foreign_carriers(carriers) if keep else cls._live_carriers(carriers)
        if not live:
            return ctx
        plan = RecordTransfer.between(
            cls,
            {scope: cls._carrier_values(carrier) for scope, carrier in live.items()},
        )
        other = plan.payloads(ctx)
        hook_name = "merge_carrier" if keep else "discard_carrier"
        with cls._crossing():
            if keep:
                plan.apply(cls, ctx)
                cls._join_entries(live.get(Scope.DELIVERABLE), ctx)
                for scope, carrier in live.items():
                    cls._carry_attributes(carrier, scope, ctx)
            elif not plan.is_empty:
                ctx.note(
                    f"{source or 'The other scene'}: not merged -- "
                    + "; ".join(plan.summary())
                    + "."
                )
            for key, owner in cls.owners().items():
                hook = getattr(owner, hook_name, None)
                if hook is None:
                    continue
                try:
                    hook(live, other, ctx)
                except Exception as error:  # noqa: BLE001 - one owner never costs the rest
                    logger.warning("%s: %s failed.", key, hook_name, exc_info=True)
                    ctx.note(f"{key}: its scene state was not settled ({error}).")
            for scope, carrier in live.items():
                unmerged = sorted({key for at, key in ctx.failed if at is scope})
                if unmerged:
                    cls._keep_unmerged(carrier, scope, unmerged, ctx)
                else:
                    cls._delete_carrier(carrier)
            if Scope.DELIVERABLE in live:
                cls._restamp()
        cls._log_notes(ctx)
        return ctx

    @classmethod
    def _join_entries(cls, carrier: Any, ctx: "TransferContext") -> None:
        """Bring what another scene's *carrier* states of its nodes
        (``StoredEntries.joined``) into this scene's own records, by the names the
        import gave them."""
        values = cls._carrier_values(carrier) if carrier is not None else {}
        for spec in filter(StoredEntries.applies, SceneRecords.deliverable()):
            other = spec.stored_in(values)
            if not spec.is_current(other):
                continue
            body = StoredEntries.joined(cls, spec, StoredEntries.renamed(spec, other, ctx.spell))
            if body is not None:
                cls.write(spec.scope, spec.key, spec.encode(body))

    @classmethod
    def _keep_unmerged(
        cls, carrier: Any, scope: Scope, unmerged: List[str], ctx: "TransferContext"
    ) -> None:
        """Leave another scene's *carrier* holding the channels *unmerged* --
        the records a merge could not bring in -- and nothing else
        (:meth:`_drop_carrier_channels`), so a later merge or discard settles
        them and nothing merged arrives twice.  A store that cannot drop a
        channel keeps the carrier whole: it is never deleted while a record
        on it did not merge."""
        merged = [key for key in cls._carrier_values(carrier) if key not in unmerged]
        held = ", ".join(unmerged)
        source = ctx.source or "The other scene"
        try:
            cls._drop_carrier_channels(carrier, merged)
        except Exception:  # noqa: BLE001 - kept whole, never lost
            logger.warning("%s: merged channels were not dropped.", held, exc_info=True)
            ctx.note(
                f"{source}: its {cls.name(scope)} was kept whole, holding {held}, "
                "which did not merge -- merge or discard it again."
            )
            return
        ctx.note(
            f"{source}: its {cls.name(scope)} was kept, holding {held}, which "
            "did not merge -- merge or discard it again."
        )

    @staticmethod
    def _log_notes(ctx: "TransferContext") -> None:
        for note in ctx.notes:
            logger.warning(note)

    # -- the DCC's half of a crossing: override what its carriers need --------
    @classmethod
    def _live_carriers(cls, carriers: Mapping[Any, Any]) -> Dict[Scope, Any]:
        """A hook. *carriers* that still exist, by scope (default: every one given)."""
        return {Scope(s): c for s, c in (carriers or {}).items() if c is not None}

    @classmethod
    def _foreign_carriers(cls, carriers: Mapping[Any, Any]) -> Dict[Scope, Any]:
        """A hook. :meth:`_live_carriers` less any that is this scene's own carrier of
        its scope -- one an import adopted because the scene had none
        (default: none is)."""
        return cls._live_carriers(carriers)

    @classmethod
    def _carrier_values(cls, carrier: Any) -> Dict[str, Any]:
        """Every value another scene's *carrier* holds, by :meth:`values`'
        rules."""
        raise NotImplementedError

    @classmethod
    def _carry_attributes(cls, carrier: Any, scope: Scope, ctx) -> None:
        """Move what *carrier* holds beside its records -- a keyed attribute
        and its curve -- to this scene's carrier of *scope* (default:
        nothing to move)."""

    @classmethod
    def _delete_carrier(cls, carrier: Any) -> None:
        """Remove another scene's settled *carrier*."""
        raise NotImplementedError

    @classmethod
    def _drop_carrier_channels(cls, carrier: Any, keys: List[str]) -> None:
        """Remove the values *keys* from another scene's *carrier* -- what a
        merge brought in -- so it holds only the records that did not merge
        (default: a store that cannot raises, and the carrier stays whole)."""
        raise NotImplementedError

    @classmethod
    def _crossing(cls):
        """A hook. The context a settle runs in -- the DCC's one undo step (default:
        none)."""
        return contextlib.nullcontext()


class _NoRecords(SceneStoreBase):
    """The store of no scene: it holds nothing and keeps nothing."""

    @classmethod
    def read(cls, scope: Scope, key: str) -> Optional[str]:
        return None

    @classmethod
    def write(cls, scope: Scope, key: str, text: Optional[str]) -> Optional[str]:
        return None

    @classmethod
    def values(cls, scope: Scope) -> Dict[str, Any]:
        return {}

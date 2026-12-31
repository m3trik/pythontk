# !/usr/bin/python
# coding=utf-8
"""What a scene has stored of an authored record, held against what its producer states now.

A tool marks the scene it works in, and its producer reads the marks: they are
the scene's, and no file carries them. A delivery opened again holds the
records and none of the marks, so what it states of its nodes is its records
alone; and a module brought into a scene keeps its own, on its own carrier
(:class:`StoredEntries`).
"""

from copy import deepcopy
from math import inf
from typing import TYPE_CHECKING, Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, NamedTuple, Optional, Tuple

from pythontk.core_utils.engines.scene_export.record_ids import RecordIds
from pythontk.core_utils.engines.scene_export.scene_records import Kind, RecordSpec, Scope

if TYPE_CHECKING:
    from pythontk.core_utils.engines.scene_export.export_snapshot import ExportContext

_NONE: FrozenSet[str] = frozenset()


class Node(NamedTuple):
    """A node as an entry points at it."""

    name: str
    #: Its names from the scene root, where the entry states them.
    stands: Tuple[str, ...] = ()
    #: The id it carried in the file the entry came with (``RecordSpec.ID``).
    id: str = ""

    @property
    def path(self) -> str:
        return "|".join(self.stands) or self.name


class Carrier(NamedTuple):
    """One deliverable carrier of a scene (``SceneStoreBase.carriers``)."""

    #: How its host names it; ``None`` for the scene's own.
    node: Any
    #: What tells it from another that takes its name (``SceneStoreBase.nodes_named``).
    id: Optional[str]
    #: What it holds, by channel.
    values: Mapping[str, Any]
    #: Whether it is this file's: not a referenced or linked module's.
    local: bool = True


class _Entry(NamedTuple):
    """A stored entry, held against the scene."""

    #: It, naming each node as the scene names it now.
    body: Mapping[str, Any]
    #: It as its carrier states it, for one that is not the scene's own names a node as
    #: its own file did.
    raw: Mapping[str, Any]
    #: The nodes it stands by, those of each object it is: an artist's copies carry the
    #: id too. None: it does not stand.
    stands: List[FrozenSet[str]]
    #: Whether its node is gone, for the scene, the session or the entry itself says so.
    gone: bool
    #: Its fields that point at a node the scene has.
    here: FrozenSet[str]
    #: Whether what its carrier states finds another node than the one it means.
    strayed: bool

    @property
    def ids(self) -> FrozenSet[str]:
        return _union(self.stands)


class _Copy(NamedTuple):
    """What one carrier holds of a record."""

    carrier: Carrier
    #: What it states beside its entries.
    beside: Mapping[str, Any]
    entries: List[_Entry]
    #: The scene's nodes by the names asked of it.
    find: Callable[[Node], FrozenSet[str]]
    #: Where each of those nodes stands, an instance's several.
    paths: Mapping[str, List[str]]
    #: An entry as its carrier states it, of these nodes alone, held against the scene.
    of: Callable[[Mapping[str, Any], FrozenSet[str]], _Entry]


def _union(some: Iterable[Iterable[str]]) -> FrozenSet[str]:
    return _NONE.union(*some)


def _line(path: str) -> List[str]:
    """The node at *path* and each above it, nearest first, by their paths."""
    steps = path.split("|")
    return ["|".join(steps[:end]) for end in range(len(steps), 0, -1)]


class StoredEntries:
    """What the scene has stored of an authored record stands, entry by entry.

    An entry stands where its node is still the scene's and the producer states
    nothing in its place, on whichever carrier it is: the scene's own first, then
    each module's. It does not once its node is gone, nor for another node that
    takes the name, and it goes when its tool takes it back. Of one the producer
    does state, the nodes it is linked to (:attr:`RecordSpec.links`) stand where the
    producer finds none, for a link of the scene is no more in a file than a mark is.

    A delivery's entry means each node that carries its id now, as every reader of a
    file finds it (``RecordIds.find``): an object and the copies made of it, whichever
    is left. An id is one file's, so two carriers that hold it say the same, and the
    first serves. A tool's entry has none, and means the node the session knows it to
    be (``SceneStoreBase.known_nodes``).
    """

    #: The scene's own word on an entry without an id whose node was gone when it was
    #: saved, for what tells nodes apart may end with the session. No file states it.
    GONE = "gone"

    @staticmethod
    def applies(spec: RecordSpec) -> bool:
        """Whether *spec* can stand: an authored one a file carries, listing its
        nodes. A derived record is computed whole from the scene."""
        return spec.scope is Scope.DELIVERABLE and spec.kind is Kind.AUTHORED and bool(spec.nodes)

    @staticmethod
    def _entries(spec: RecordSpec, payload: Any) -> List[Mapping[str, Any]]:
        entries = payload.get(spec.nodes[0]) if isinstance(payload, Mapping) else None
        return [e for e in entries if isinstance(e, Mapping)] if isinstance(entries, list) else []

    @classmethod
    def _held_in(cls, spec: RecordSpec, carrier: Carrier) -> Mapping[str, Any]:
        """What *carrier* holds of *spec*; nothing of one without an entry a reader takes."""
        payload = spec.stored_in(carrier.values)
        return payload if spec.is_current(payload) and cls._entries(spec, payload) else {}

    @staticmethod
    def _points(spec: RecordSpec, payload: Any) -> Iterable[Tuple[Dict[str, Any], str, Node, bool]]:
        """Each node *payload* points at, by the entry and its field that do
        (``RecordSpec.pointers``), and whether that is one the entry describes, any of
        which it stands by, and not one beside them: a shadow's light, the part a joint
        carries."""
        *_, describes = ("", spec.nodes[1]) if isinstance(spec.nodes[1], str) else spec.nodes[1]
        for entry, field in spec.pointers(payload):
            name, id, stands = entry[field], entry.get(field + spec.ID), entry.get(spec.HIERARCHY)
            if name and isinstance(name, str):
                place = next(iter(entry.get(field + spec.PATH) or ()), "")  # a maker's
                stands = stands or place.strip("|").split("|")
                stands = tuple(stands) if isinstance(stands, list) and stands and stands[-1] == name else ()
                yield entry, field, Node(name, stands, id if isinstance(id, str) else ""), field == describes

    @classmethod
    def _nodes(cls, spec: RecordSpec, entry: Mapping[str, Any]) -> List[Node]:
        """The nodes *entry* describes."""
        return [node for *_, node, own in cls._points(spec, {spec.nodes[0]: [entry]}) if own]

    @classmethod
    def _delivered(cls, spec: RecordSpec, entry: Mapping[str, Any]) -> bool:
        """Whether *entry* is a delivery's: the nodes it describes carry ids."""
        return any(node.id for node in cls._nodes(spec, entry))

    @classmethod
    def named(cls, spec: RecordSpec, payload: Any, standing: bool = False) -> List[Node]:
        """The nodes *payload* points at by name alone; none of an entry said to be
        :attr:`GONE` with *standing*."""
        if not (cls.applies(spec) and isinstance(payload, Mapping)):
            return []
        entries = [e for e in cls._entries(spec, payload) if not (standing and e.get(cls.GONE))]
        return [node for *_, node, _ in cls._points(spec, {**payload, spec.nodes[0]: entries}) if not node.id]

    @staticmethod
    def _asked(nodes: Iterable[str]) -> List[Node]:
        """*nodes* as a tool names them: a name, which may hold a ``|`` where a host
        allows one, or a path from the scene root."""
        out: List[Node] = []
        for node in map(str, nodes):
            steps = tuple(step for step in node.split("|") if step)
            out += [Node(node)] + ([Node(steps[-1], steps)] if "|" in node and steps else [])
        return out

    @classmethod
    def _copy(
        cls,
        store: Any,
        spec: RecordSpec,
        carrier: Carrier,
        asked: Iterable[Node] = (),
        others: FrozenSet[str] = _NONE,
        placed: bool = False,
    ) -> _Copy:
        """What *carrier* holds of *spec*, held against the scene.

        Parameters:
            asked: What ``find`` answers for beside the nodes of that.
            others: The nodes the entries of another carrier mean.
            placed: Say where each node stands (``RecordSpec.PATH``) in place of the id
                it had: for a file alone.
        """
        payload = cls._held_in(spec, carrier)
        nodes = [*asked, *(node for *_, node, _ in cls._points(spec, payload))]
        found = store.nodes_named([*dict.fromkeys(n.name for n in nodes if not n.id)], carrier.node) if nodes else {}
        known = dict(store.known_nodes(spec, carrier)) if found is not None else {}
        ids = {n.id for n in nodes if n.id and found is not None}
        carried = store.nodes_carrying(carrier.node) if ids else {}
        there = ids <= carried.keys() or store.all_loaded()
        known.update(
            {n: frozenset(carried.get(n.id, {}).values()) for n in nodes if n.id in (ids if there else carried)}
        )
        uids = {carrier.id, *_union(known.get(n, ()) for n in nodes)} - {None}
        uids.update(*(at.values() for at in (found or {}).values()))
        paths = store.nodes_with(uids) if uids else {}  # each node's, an instance's several
        places = store.places_with(uids) if uids and placed else {}
        tree = next(iter(paths.get(carrier.id, ())), "").split("|")[0]

        def far(node: Node, path: str, uid: str) -> Tuple[Any, ...]:
            """How far from what *node* says the one at *path* is: for the scene's own
            carrier one that does not stand where it says; one another carrier means; one
            out of its carrier's own tree; one that stands there beneath what it was
            brought in under, the deeper (that may hold another of its name)."""
            stands = [name.rsplit(":", 1)[-1] for name in node.stands]  # a module's were given a namespace since
            steps = path.split("|")
            under = stands and [step.rsplit(":", 1)[-1] for step in steps[-len(stands) :]] == stands
            moved = carrier.node is None and path != "|".join(node.stands)
            return moved, uid in others, steps[0] != tree, len(steps) if under else inf, steps[-1] != node.name

        def find(node: Node) -> FrozenSet[str]:
            """The ones *node* is: each that carries its id; by its name, as a tool of a scene
            states it, the nearest."""
            if found is None:  # the scene cannot say: a name is its node's
                return frozenset({node.path})
            if node.id:
                return known.get(node, _NONE)
            at = [(far(node, path, uid), uid) for path, uid in found.get(node.name, {}).items()]
            least = min(at)[0] if at else None
            return frozenset(uid for how, uid in at if how == least)

        def nearest(at: FrozenSet[str], of: Iterable[str]) -> FrozenSet[str]:
            """Of several that carry one id the one nearest each of *of* (``RecordIds.find``)."""
            if len(at) < 2:
                return at
            lines = {uid: _union(map(_line, paths[uid])) for uid in at}
            return frozenset(near for uid in of for path in paths[uid] for near in RecordIds.nearest(_line(path), lines))

        def said(
            payload: Mapping[str, Any], gone: bool = False, of: Optional[FrozenSet[str]] = None
        ) -> Tuple[Dict[str, Any], List[Tuple[Any, ...]]]:
            """*payload* naming each node it points at as the scene does now, and of each
            the field, the scene's nodes it is (*of*: those of an entry of these), those
            known to be it, whether what is stated finds others and whether the entry
            describes it."""
            payload, meant = deepcopy(payload), []
            for entry, field, node, own in cls._points(spec, payload):
                was = known.get(node, _NONE if gone else None)
                at = find(node) if was is None else frozenset(uid for uid in was if uid in paths)
                strayed = bool(at) and find(node) != at
                if of is not None and (own or node.id):
                    at = at & of if own else nearest(at, of)
                meant.append((field, at, was, strayed, own))
                if placed and found is not None:
                    entry.pop(field + spec.ID, None)
                stood = sorted((path, uid) for uid in at for path in paths.get(uid, ()))
                if stood and (node.id or len(at) == 1):  # of two of a name alone, neither
                    path, uid = min(stood, key=lambda one: far(node, *one))
                    entry[field] = path.rsplit("|", 1)[-1]
                    if node.stands and node.path not in dict(stood):
                        entry[spec.HIERARCHY] = path.split("|")
                    entry.update({field + spec.PATH: places[uid]} if places.get(uid) else {})
            return payload, meant

        def entry(body: Mapping[str, Any], of: Optional[Iterable[str]] = None) -> _Entry:
            raw = {k: v for k, v in body.items() if k != cls.GONE}
            one = {spec.nodes[0]: [raw]}
            now, meant = said(one, bool(body.get(cls.GONE)), of)
            at, saw = [at for _, at, *_, own in meant if own and at], [was for _, _, was, _, own in meant if own]
            stands = [_union(at)] if at else []
            if at and cls._delivered(spec, raw):  # each object, by the first of the nodes described
                stands = [_union([{uid}, *(nearest(each, {uid}) for each in at[1:])]) for uid in sorted(at[0], key=paths.get)]
                if of is None and any(len(at) > 1 for _, at, *_ in meant):  # what is beside them, now
                    now, meant = said(one, of=_union(stands))
            here = frozenset(field for field, at, *_ in meant if at)
            gone = not at and (any(saw) or None not in saw)
            return _Entry(now[spec.nodes[0]][0], raw, stands, gone, here, any(strayed for *_, strayed, _ in meant))

        beside, _ = said({k: v for k, v in payload.items() if k != spec.nodes[0]})
        return _Copy(carrier, beside, [entry(e) for e in cls._entries(spec, payload)], find, paths, entry)

    @classmethod
    def composed(cls, store: Any, spec: RecordSpec, payload: Any, ctx: "ExportContext") -> Any:
        """What a file written with *ctx* states of *spec*: *payload*, what its
        producer states now (``None`` for nothing), then what stands of each
        carrier's, narrowed to the nodes the write ships.

        What a record states beside its entries (a bake's reflection probe) stands
        with one of them, where the producer states none. What stands says where the
        scene has each node it points at, as the producer says of its own
        (``RecordSpec.PATH``): the file's writer looks nowhere else. One of several
        objects is stated of each: an object has one id in a file, and another record
        may be of one of them alone (a fade no copy was given).
        """
        if not cls.applies(spec):
            return ctx.narrowed(spec, payload)
        made = cls._entries(spec, payload)
        out, copies, gone = cls._held(store, spec, made, ctx.withheld_nodes.get(spec.key, ()), placed=True)
        beside: Dict[str, Any] = {}
        for copy in copies:
            each = [(e, ids) for e in copy.entries for ids in e.stands if not ids & gone]
            kept = [((copy.of(e.raw, ids) if len(e.stands) > 1 else e).body, ids) for e, ids in each]
            gone |= _union(ids for _, ids in kept)
            beside = {**(copy.beside if kept else {}), **beside}
            out += kept
        at = {uid: paths for copy in copies for uid, paths in copy.paths.items()}
        whole = {node.strip("|") for node in ctx.nodes or ()}

        def shipped(entry: Mapping[str, Any], ids: FrozenSet[str]) -> bool:
            """By where its nodes stand, never by a name another node has as well."""
            stands = [path for uid in ids for path in at.get(uid, ())]
            if stands:
                return ctx.nodes is None or not whole.isdisjoint(stands)
            return any(ctx.ships(node.path) for node in cls._nodes(spec, entry))

        ships = [entry for entry, ids in out if shipped(entry, ids)]
        if len(ships) == len(made) and all(new is old for new, old in zip(ships, made)):
            return payload if made else ctx.narrowed(spec, payload)
        return {**beside, **(payload or {}), spec.nodes[0]: ships} if ships else None

    @classmethod
    def _held(
        cls, store: Any, spec: RecordSpec, made: List[Mapping[str, Any]], taken: Iterable[str], placed: bool = False
    ) -> Tuple[List[Tuple[Mapping[str, Any], FrozenSet[str]]], List[_Copy], FrozenSet[str]]:
        """*made*, what the producer states, each with its nodes and with the links the
        scene stored of it (:meth:`_linked`); what each carrier holds, *placed* or not
        (:meth:`_copy`); and every node *made* or *taken* names."""
        asked = cls._asked(taken)
        nodes = [*asked, *(node for e in made for node in cls._nodes(spec, e))]
        copies = [cls._copy(store, spec, carrier, nodes, placed=placed) for carrier in store.carriers()]
        find = copies[0].find
        first: Dict[str, Tuple[_Copy, _Entry]] = {}  # the one each node is in
        for copy in reversed(copies):
            first.update({uid: (copy, e) for e in reversed(copy.entries) for uid in e.ids})
        out = []
        for entry in made:
            ids = _union(map(find, cls._nodes(spec, entry)))
            copy, was = next((first[uid] for uid in ids if uid in first), (None, None))
            of = [one for one in was.stands if one & ids] if was else []
            out.append((cls._linked(spec, entry, copy.of(was.raw, _union(of))) if was else entry, ids))
        return out, copies, _union((*(ids for _, ids in out), *map(find, asked)))

    @staticmethod
    def _linked(spec: RecordSpec, entry: Mapping[str, Any], was: _Entry) -> Mapping[str, Any]:
        """*entry* with each link its producer found none for as *was* states it, while
        that node is still the scene's, with what is read off it."""
        out = entry
        for link, read_off in spec.links:
            if not entry.get(link) and link in was.here:
                fields = (link, link + spec.ID, link + spec.PATH, *read_off)
                out = {**out, **{f: was.body[f] for f in fields if f in was.body}}
        return out

    @classmethod
    def authored(
        cls, store: Any, spec: RecordSpec, payload: Any, taken_back: Optional[Iterable[str]] = ()
    ) -> Dict[Any, Any]:
        """What each carrier holds once *spec*'s tool states *payload* (``None`` for
        nothing): the scene's own that, beside what it holds of the other nodes still
        in the scene, or of a module that is not loaded; and each module's that held
        what is taken back without it. An entry whose node is gone goes here, in the
        tool's own undo step: an undo that reaches the node's brings the entry first.
        One of several objects, some of them the tool's now, is from here the scene's
        own of each other, by its name.

        Parameters:
            taken_back: The nodes whose entries the tool took back, by name or by
                path; ``None`` for every one.

        Returns:
            Dict: The payload by carrier (:attr:`Carrier.node`), the scene's own first,
            a module's where it changes.
        """
        if not cls.applies(spec):
            return {None: payload}
        made, whole = cls._entries(spec, payload), taken_back is None
        states, (own, *modules), stated = cls._held(store, spec, made, taken_back or ())
        back = _union(map(own.find, cls._asked(taken_back or ())))
        out: Dict[Any, Any] = {None: payload}
        kept: List[Mapping[str, Any]] = []
        beside, has = {}, stated
        for copy in () if whole else (own, *modules):
            stay, come = [], []
            for e in copy.entries:
                if e.ids & (stated if copy is own else back):
                    come += [(cls._by_name(spec, copy.of(e.raw, ids).body), ids) for ids in e.stands if not ids & has]
                elif copy is not own:
                    stay.append(e.raw)
                elif not e.gone:
                    come.append((e.body, e.ids))
            if len(stay) < len(copy.entries) and copy is not own:
                out[copy.carrier.node] = {**spec.stored_in(copy.carrier.values), spec.nodes[0]: stay} if stay else None
            kept, has = kept + [body for body, _ in come], has | _union(ids for _, ids in come)
            beside = {**(copy.beside if come else {}), **beside}
        entries = [*(e for e, _ in states), *kept]
        if kept or any(new is not old for new, old in zip(entries, made)):
            out[None] = {**beside, **(payload or {}), spec.nodes[0]: entries}
        if whole:
            out.update({copy.carrier.node: None for copy in modules if copy.entries})
        return out

    @classmethod
    def _by_name(cls, spec: RecordSpec, entry: Dict[str, Any]) -> Dict[str, Any]:
        """*entry* pointing at the nodes it describes by name, as a scene's tool does."""
        for at, field, _, own in cls._points(spec, {spec.nodes[0]: [entry]}):
            if own:
                at.pop(field + spec.ID, None)
        return entry

    @classmethod
    def renamed(cls, spec: RecordSpec, payload: Any, spell: Callable[[str], str]) -> Any:
        """*payload*, another scene's, by the names *spell* gives its nodes here: an
        entry that says where its node stands by that whole path, which tells two of
        one name apart, and any other name alone (``RecordSpec.renamed``)."""
        named = deepcopy(spec.renamed(payload, spell))
        for (*_, was, _), (entry, field, *_) in zip(cls._points(spec, payload), cls._points(spec, named)):
            path = "".join(f"|{name}" for name in was.stands)
            to = spell(path) if path else path
            if to != path:
                entry.update({field: to.rsplit("|", 1)[-1], spec.HIERARCHY: to[1:].split("|")})
        return named

    @classmethod
    def joined(cls, store: Any, spec: RecordSpec, other: Any) -> Any:
        """What the scene's own carrier holds of *spec* with the entries of *other*,
        another scene's that names its nodes as this one does now, of the nodes its own
        states nothing of; ``None`` where that adds none."""
        come = cls._entries(spec, other)
        own = cls._copy(store, spec, store.carriers()[0], [n for e in come for n in cls._nodes(spec, e)])
        has = _union(e.ids for e in own.entries)
        new = [e for e in come if not _union(map(own.find, cls._nodes(spec, e))) & has]
        if not new:
            return None
        return {**other, **own.beside, spec.nodes[0]: [*(e.body for e in own.entries), *new]}

    @classmethod
    def saved(cls, store: Any, spec: RecordSpec) -> Dict[Any, Any]:
        """What each of this file's carriers holds of *spec*, for a save: each entry
        naming its node as the scene names it now, a tool's whose node is gone, or whose
        name another node took, saying so (:attr:`GONE`). One the scene cannot tell of,
        a module's that is not loaded, stays as it is. A module's carrier can name only
        what its own file did: an entry whose node is renamed since is the scene's own
        from here.

        Returns:
            Dict: The payload by carrier (:attr:`Carrier.node`), of each that changes.
        """

        def said(entry: _Entry, body: Mapping[str, Any]) -> Mapping[str, Any]:
            return {**body, cls.GONE: True} if entry.gone and not cls._delivered(spec, body) else body

        own, *modules = [cls._copy(store, spec, c) for c in store.carriers() if c.local]
        beside, entries, has = own.beside, [said(e, e.body) for e in own.entries], _union(e.ids for e in own.entries)
        held = spec.stored_in(own.carrier.values)
        takes = not held or spec.is_current(held)  # never over a record of another version
        out: Dict[Any, Any] = {}
        for copy in modules:
            stored = spec.stored_in(copy.carrier.values)
            stay = [said(e, e.raw) for e in copy.entries if not (takes and e.strayed)]
            if copy.entries and stay != stored[spec.nodes[0]]:
                out[copy.carrier.node] = {**stored, spec.nodes[0]: stay} if stay else None
            for entry in copy.entries:
                if takes and entry.strayed and not entry.ids & has:
                    beside, has = {**copy.beside, **beside}, has | entry.ids
                    entries.append(entry.body)
        body = {**beside, spec.nodes[0]: entries}
        return {None: body, **out} if entries and body != held else out

    @classmethod
    def known(
        cls, store: Any, spec: RecordSpec, carrier: Carrier, whole: bool, others: FrozenSet[str]
    ) -> Dict[Node, FrozenSet[str]]:
        """Each node *carrier*'s *spec* means by name alone as the scene holds it now, of
        several one no entry of another carrier means (*others*); one it does not hold by
        no node where it is there *whole* (nothing left to load), else left out."""
        payload = cls._held_in(spec, carrier)
        nodes, standing = cls.named(spec, payload), set(cls.named(spec, payload, standing=True))
        find = cls._copy(store, spec, carrier, others=others).find if nodes else None
        out = {node: find(node) if node in standing else _NONE for node in nodes}
        return {node: ids for node, ids in out.items() if ids or whole}

    @classmethod
    def describing(cls, store: Any, spec: RecordSpec, nodes: Iterable[str]) -> List[str]:
        """The ones of *nodes*, by name or by path, an entry stored of *spec* describes,
        on any carrier."""
        asked = [(node, cls._asked([node])) for node in nodes]
        every = [node for _, some in asked for node in some]
        copies = [cls._copy(store, spec, carrier, every) for carrier in store.carriers()]
        of = _union(e.ids for copy in copies for e in copy.entries)
        return [node for node, some in asked if _union(map(copies[0].find, some)) & of]

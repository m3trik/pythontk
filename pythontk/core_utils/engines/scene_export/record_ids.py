# !/usr/bin/python
# coding=utf-8
"""How a record of a delivered file points at an object: by the id the object carries.

A name is the one thing about an object every program changes, so a record's
entry holds beside each name (:attr:`RecordSpec.names`) the id the object of it
carries in that file: ``<stamp>.<number>``. The stamp is drawn once for each
file written and stands on ``data_export`` too; the number counts the objects
the records point at, and no other object has an id. Both are one property,
:attr:`RecordIds.KEY`: an FBX user property, an entry of a GLB node's
``extras``, ``userProperties:`` of a USD prim (a USD joint is no prim: its
``Skeleton`` holds a table, :attr:`RecordIds.JOINTS`). An id is good for its
own file: every write draws new ones, and nothing of them is stored in a scene.

Which object an entry means is its producer's to say: it states where the object
stands in the scene beside the name (:attr:`RecordSpec.PATH`), and the writer takes
that off once the object there has its id. Where each object of the file stood is
the file's own to say, by its tree (:meth:`RecordIds.of_tree`), or its exporter's,
where the format cannot hold a scene's names. A file written from another holds no
such place any more: its entries mean the objects that carry their ids. No name is
ever searched for, and none respelled.

:class:`RecordIds` knows no container: a writer hands it the file's objects
and gets back what each object and each entry holds (:meth:`RecordIds.state`); a
reader hands it them and asks which an entry means (:meth:`RecordIds.find`), the one
lookup, which a port in another language is held to (``Conformance.cases("record_ids")``).
"""

import copy
import json
import logging
import os
import re
import uuid
from typing import Any, Container, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from pythontk.core_utils.engines.scene_export.scene_records import RecordSpec, SceneRecords


class _Pointer(NamedTuple):
    """A place a record points at objects of the file from."""

    #: Whether it stands beside the record's entries (a probe's highlight, one place of
    #: an object), and whether an id of another file is all it says: the last to be heard.
    rank: Tuple[bool, bool]
    #: The objects it means, by index.
    found: Tuple[int, ...]
    #: How a message names it.
    said: str
    entry: Dict[str, Any]
    field: str
    #: Which of the names *field* lists; ``None`` where it holds one.
    at: Optional[int]


class Stated(NamedTuple):
    """What :meth:`RecordIds.state` makes of a file's records."""

    #: What ``data_export`` holds; ``""`` where no record points at an object.
    stamp: str
    #: ``{object: its id}``: every other object holds none.
    ids: Dict[int, str]
    #: The records, by key: a copy of each, its entries holding the ids.
    records: Dict[str, Any]
    #: Each name whose object the file does not hold where its entry says it is, or
    #: whose entry does not say.
    lacking: List[str]

    def say(self, log: logging.Logger, path: Any) -> None:
        """Say in *log* which names of the file at *path* no id was written for: what
        no reader of it finds."""
        if self.lacking:
            log.warning(
                "%s: its records name what no reader of it finds, as the file does not "
                "hold the object, or the record does not say which that is: %s.",
                os.path.basename(str(path or "")) or "The file",
                ", ".join(self.lacking),
            )


class RecordIds:
    """The objects of a file, where each stands in its scene, and the id each carries.

    Parameters:
        objects: ``(id, places)`` of each: the id it carries (``None``: none), and
            where it stands in its scene, in each form an entry may state it
            (:meth:`RecordSpec.place`); no place for what is none of the scene's.
        parents: The index of the object each is under, ``None`` at the root: what
            tells the nearest of several (:meth:`find`).
    """

    #: How every reader finds what a record points at, for the generated references.
    TEXT = (
        "A record points at an object by the id that object carries in the file. Beside "
        "a field that names one (`name`) stands its id (`name_id`; beside a list of names "
        "a list of ids): a stamp drawn for that file and a number (`7f3a91c04be2.4`), the "
        "text of the object's property `data_export_id` -- a user property in an FBX, an "
        "entry of the node's `extras` in a GLB, the attribute "
        "`userProperties:data_export_id` of a prim in a USD, stated in the root layer. A "
        "USD joint is no prim: its `Skeleton` holds the attribute "
        "`userProperties:data_export_joints`, a JSON object of each id and the path of its "
        "joint, as `joints` lists it. `data_export` holds the stamp alone. No id, or an "
        "empty one in a list: the file does not hold the object. The name is a label, for a "
        "message: no reader searches for it. Several objects may carry one id "
        "(the places of an instance, a copy made since): what a record describes (a baked "
        "object, a shadow's plane, a LOD group's node, a rig by its first joint, an "
        "effect's node) is then each of them, and what an entry points at beside it (a "
        "shadow's source and contact, a group's levels, a rig's other joints, a part under "
        "its joint) the one nearest it: the one it shares the lowest object of the tree "
        "with, itself included, none where that leaves several. An id no object carries is "
        "said, with its name. An id is good for its own file: every write draws new ones, "
        "so no reader keeps one. Only a material is found by its name: the exact one, else "
        "the one of its leaf (after the last ':'), a tie never guessed. A name the format "
        "matches ignoring case (a take's, a file's) matches another where both are equal "
        "once lower-cased as Python's `str.lower` and JavaScript's `toLowerCase` "
        "lower-case them: by Unicode's full mapping, never by upper-casing or case folding"
    )

    #: The property an object's id is held in, and the stamp on ``data_export``.
    KEY = SceneRecords.OBJECT_ID
    #: The property of a USD ``Skeleton``: a JSON object, each id with the path of
    #: the joint that has it, as the skeleton's ``joints`` lists it.
    JOINTS = "data_export_joints"

    def __init__(
        self, objects: Iterable[Tuple[Any, Iterable[Optional[str]]]], parents: Sequence[Optional[int]] = ()
    ) -> None:
        self._parents = parents
        #: Where each object stands.
        self.places: List[Tuple[str, ...]] = []
        self._at: Dict[str, List[int]] = {}
        self._held: Dict[str, List[int]] = {}
        for index, (id, places) in enumerate(objects):
            self.places.append(tuple(filter(None, places)))
            for place in self.places[-1]:
                self._at.setdefault(place, []).append(index)
            if id and isinstance(id, str):
                self._held.setdefault(id, []).append(index)

    @classmethod
    def of_tree(cls, objects: Iterable[Tuple[Any, Optional[int], Any, bool]]) -> "RecordIds":
        """Those of a file that names each as its scene does: where one stands is where
        it hangs there. Each has its place from the root, and, for a host that leaves
        what is above an object out, the one that begins at it.

        Parameters:
            objects: ``(name, parent, id, bone)`` of each: its name, namespace
                included; the index of the object it is under (``None`` at the root);
                the id it carries; and whether it is a bone, which stands under its
                armature for every host.
        """
        rows = list(objects)

        def names(index: Optional[int], bones: bool) -> Iterator[Any]:
            """Those of the object at *index* and above it, with *bones* no further
            than past the bones; a cycle ends."""
            met = set()
            while index is not None and index not in met:
                met.add(index)
                name, parent, _id, bone = rows[index]
                yield name or ""
                index = parent if bone or not bones else None

        def places(index: int) -> Iterator[str]:
            for alone in (False, True):
                yield RecordSpec.place([*names(index, alone)][::-1], alone)

        return cls(((row[2], places(index)) for index, row in enumerate(rows)), [row[1] for row in rows])

    @staticmethod
    def stamp() -> str:
        """A new stamp, unlike any other file's."""
        return uuid.uuid4().hex[:12]

    @classmethod
    def holders(cls) -> List[str]:
        """The properties of a file's objects that hold ids."""
        return [cls.KEY, cls.JOINTS, *(spec.key for spec in SceneRecords.deliverable() if spec.names)]

    @classmethod
    def renewed(cls, texts: Iterable[str]) -> List[str]:
        """*texts*, all that a delivery brought in holds ids in (:meth:`holders`), under a
        stamp of its own: one file brought in twice is two, and neither's records reach
        the other's objects. That is the stamp of a data node or of a list that came with
        its object: any other is of a reference or a library, there or not, whose list
        speaks for a copy of its object."""
        texts = list(texts)
        lists = "".join(text for text in texts if text.startswith("{"))
        ids = [text for text in texts if not text.startswith("{") and ("." not in text or f'"{text}"' in lists)]
        for stamp in {id.partition(".")[0] for id in ids}:
            held, new = re.compile(rf'(^|"){re.escape(stamp)}(?=(\.\d+)?("|$))'), cls.stamp()
            texts = [held.sub(rf"\g<1>{new}", text) for text in texts]
        return texts

    @staticmethod
    def joints(table: Any) -> Dict[str, str]:
        """``{joint path: its id}``, off the text a ``Skeleton`` holds
        (:attr:`JOINTS`); empty for one that is no such table."""
        try:
            held = json.loads(table or "{}")
        except (TypeError, ValueError):
            return {}
        pairs = held.items() if isinstance(held, dict) else ()
        return {joint: id for id, joint in pairs if isinstance(joint, str)}

    def find(self, id: Any, beside: Optional[int] = None) -> List[int]:
        """The objects *id* is, by index: each that carries it (an instance's places, a
        copy made since), none for an id no object carries (:attr:`TEXT`).

        Parameters:
            beside: The entry's own object, for what it points at beside that one: of
                several the nearest, whose line up the tree meets that object's the
                lowest; none where that leaves several.
        """
        found = self._held.get(id, []) if isinstance(id, str) else []
        if beside is None or len(found) < 2:
            return list(found)
        return self.nearest(self._line(beside), {index: self._line(index) for index in found})

    @staticmethod
    def nearest(line: Iterable[Any], lines: Mapping[Any, Container[Any]]) -> List[Any]:
        """The one of *lines*, objects each by itself and all above it, whose line meets
        *line*, an object's own from itself up, the lowest: none where several do."""
        for at in line:
            near = [key for key, held in lines.items() if at in held]
            if near:
                return near if len(near) == 1 else []
        return []

    def of(self, entry: Mapping[str, Any], field: str, beside: Optional[int] = None) -> List[int]:
        """The objects *entry* means by what its *field* names: those where it says its
        node stands (:attr:`RecordSpec.PATH`: a maker's, no file's), else each that
        carries the id it holds (:meth:`find`)."""
        return self._meant(entry.get(field + RecordSpec.PATH), entry.get(field + RecordSpec.ID), beside)

    def _meant(self, stands: Any, id: Any, beside: Optional[int] = None) -> List[int]:
        return sorted({index for place in stands for index in self.at(place)}) if stands else self.find(id, beside)

    def _line(self, index: int) -> List[int]:
        """*index* and each object above it, nearest first; a cycle ends it."""
        line = [index]
        while (above := self._parents[line[-1]]) is not None and above not in line:
            line.append(above)
        return line

    def at(self, place: str) -> List[int]:
        """The objects at *place*, by index. Several where a host gives each object a name
        of its own (:meth:`RecordSpec.place`, *alone*): copies of the one of that name, as
        an instanced collection's are. Elsewhere one place holds one object, and of
        several none is told from the next: none.
        """
        found = self._at.get(place, ())
        return list(found) if len(found) == 1 or place.startswith("||") else []

    def placed(self, key: str, payload: Any) -> None:
        """Say in each entry of *payload*, the record *key* of the file, where the object
        its id is stands (:attr:`RecordSpec.PATH`), for what reads it beside another file
        made of this one: that one's ids are its own."""
        for entry, field in SceneRecords.by_key(key).pointers(payload):
            if isinstance(entry[field], str):
                entry[field + RecordSpec.PATH] = [self.places[at][0] for at in self.of(entry, field)]

    def standing(self, paths: Iterable[Sequence[str]]) -> List[List[int]]:
        """The objects at each of *paths*, an object's names from the root to its own, as
        its host gives them: the one there, else, for a write that left out what is above
        it, those of its name (:meth:`at`) that none of the others stands at."""
        paths = [list(path) for path in paths]
        exact = [self.at(RecordSpec.place(path)) for path in paths]
        taken = set().union(*exact)
        return [
            found or [index for index in self.at(RecordSpec.place(path[-1:], True)) if index not in taken]
            for path, found in zip(paths, exact)
        ]

    def state(self, records: Mapping[str, Any], stamp: Optional[str] = None) -> Stated:
        """Point *records* at the objects by ids: one pass over every place a
        record declares it names one at (:meth:`RecordSpec.pointers`).

        An entry means the objects where it says its node stands, else each that carries
        the id it holds; what it said and the old id leave it. Several objects of one
        entry share an id: an instance's places, the whole object. An entry of some of
        them alone (one place of it, lit from one side) has none, for no id tells it.

        Parameters:
            records: ``{record key: payload}`` the file holds, decoded.
            stamp: The file's own; a new one when ``None``.
        """
        stated: Dict[str, Any] = {}
        meant: List[_Pointer] = []
        for key, payload in records.items():
            spec = SceneRecords.by_key(key)
            if spec is None or not spec.names:
                continue
            stated[key] = payload = copy.deepcopy(payload)
            rest = {field: value for field, value in payload.items() if spec.nodes and field != spec.nodes[0]}
            beside = {id(entry) for entry, _ in spec.pointers(rest)}
            for entry, field in spec.pointers(payload):
                listed = isinstance(entry[field], list)
                names, places, was = (
                    value if listed else [value]
                    for value in (entry[field], *(entry.pop(field + end, None) for end in (spec.PATH, spec.ID)))
                )
                for at, name in enumerate(names):
                    if name and isinstance(name, str):
                        stands, held = (
                            each[at] if isinstance(each, list) and at < len(each) else None for each in (places, was)
                        )
                        rank, found = (id(entry) in beside, not stands), tuple(self._meant(stands, held))
                        meant.append(_Pointer(rank, found, f"{key} '{name}'", entry, field, at if listed else None))
        stamp = stamp if stamp and isinstance(stamp, str) else self.stamp()
        shared: Dict[int, Tuple[int, ...]] = {}  # each object pointed at, and all that have its id
        for at, (rank, found, *rest) in sorted(enumerate(meant), key=lambda each: (each[1].rank, -len(each[1].found))):
            if rank[1]:  # the copies an artist made carry the id too: the one already pointed at
                found = next((shared[index] for index in found if index in shared), found)
                meant[at] = _Pointer(rank, found, *rest)
            if shared.keys().isdisjoint(found):
                shared.update(dict.fromkeys(found, found))
        number = {objects: n for n, objects in enumerate(sorted(set(shared.values())), 1)}
        ids = {index: f"{stamp}.{number[shared[index]]}" for index in sorted(shared)}
        lacking: Dict[str, None] = {}
        for _, found, said, entry, field, at in meant:
            if not found or shared[found[0]] != found:
                lacking[said] = None
            elif at is None:
                entry[field + RecordSpec.ID] = ids[found[0]]
            else:
                entry.setdefault(field + RecordSpec.ID, [""] * len(entry[field]))[at] = ids[found[0]]
        return Stated(stamp if ids else "", ids, stated, list(lacking))

# !/usr/bin/python
# coding=utf-8
"""The scene records an FBX carries, and the documents at its head.

A part of :class:`~pythontk.file_utils.mesh_convert.fbx_media.FbxMedia`,
which documents each public call; the container itself is ``_codec``.
"""

from __future__ import annotations

import json
import logging
import mmap
import os
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord
from pythontk.core_utils.engines.scene_export.lightmap_record import LightmapRecord
from pythontk.core_utils.engines.scene_export.record_ids import RecordIds, Stated
from pythontk.core_utils.engines.scene_export.scene_records import Scope, SceneRecords
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.mesh_convert.fbx_file import FBX_MAGIC
from pythontk.file_utils.mesh_convert.fbx._ascii import _AsciiCarriers
from pythontk.file_utils.mesh_convert.fbx._codec import _Record, _TakeCurves

logger = logging.getLogger(__name__)


class _Records:
    """The scene records an FBX carries, and the documents at its head."""

    def __init__(self, fm):
        self._fm = fm

    def reader_records(
        self,
        channels: Iterable[Tuple[Optional[str], str, Any]],
        nodes: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.reader_records` documents."""
        read = SceneStoreBase.reader_values(
            (carrier, True, key, payload) for carrier, key, payload in channels
        )
        nodes = None if nodes is None else [name for name in nodes if name]
        records: Dict[str, Any] = {}
        for key, (payload, own) in read.items():
            spec = SceneRecords.by_key(key, Scope.DELIVERABLE)
            if not own and nodes is not None and spec is not None:
                payload = spec.narrowed(payload, nodes)
                if payload is None:
                    continue
            records[key] = payload
        return records

    def record(self, path: str, key: str, placed: bool = False) -> Optional[Any]:
        """What :meth:`FbxMedia.record` documents."""
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = self._fm._load(buf)
            found = self._fm._applied_channel(roots, key)
            if found and placed:
                sections = {record.name: record for record in roots}
                graph = self._fm._model_graph(sections[b"Objects"], sections.get(b"Connections"))
                self._fm._record_ids(graph)[1].placed(key, found[1])
        return found[1] if found else None

    def records(
        self, path: str, keys: Optional[Iterable[str]] = None
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.records` documents."""
        if keys is None:
            keys = [spec.key for spec in SceneRecords.deliverable()]
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = self._fm._load(buf)
            found = self._fm._applied_channels(roots, keys)
        return {key: hit[1] for key, hit in found.items()}

    def set_record(
        self,
        src: str,
        key: str,
        payload: Any,
        dst: Optional[str] = None,
        *,
        files: Iterable[Any] = (),
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.set_record` documents."""
        entries = [self._fm._named(path) for path in files]
        report: Dict[str, Any] = {
            "replaced": False,
            "embedded": [],
            "present": [],
            "bytes": 0,
        }
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            found = self._fm._applied_channel(roots, key)
            if found is None:
                return report
            self._fm._replace_prop(
                found[0], 4, self._fm._pack_string(json.dumps(payload).encode("utf-8"))
            )
            report["replaced"] = True
            sections = {record.name: record for record in roots}
            hlen = self._fm._header_fmt(version >= 7500)[1]
            self._point(sections, hlen, dst or src)
            report.update(self._fm._embedded._add_media(sections, entries, hlen))
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return report

    @staticmethod
    def _scene_info(roots: Iterable[_Record]) -> Optional[_Record]:
        """The ``Properties70`` of the header's ``SceneInfo`` -- the rows a
        writer states about the document (Maya's, Blender's: its application,
        its URLs) -- ``None`` where the header states none."""
        for root in roots:
            if root.name != b"FBXHeaderExtension":
                continue
            for info in root.children:
                if info.name != b"SceneInfo":
                    continue
                for block in info.children:
                    if block.name == b"Properties70":
                        return block
        return None

    def _head_document(self, roots: Iterable[_Record], key: str) -> Optional[Any]:
        """The JSON document the header's ``SceneInfo`` holds under *key*, parsed; ``None`` where it holds none."""
        props = self._scene_info(roots)
        for row in props.children if props is not None else ():
            head = self._fm._scalars(row)
            if (
                len(head) < 5
                or head[0] != key.encode()
                or not isinstance(head[4], bytes)
            ):
                continue
            try:
                return json.loads(head[4].decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
        return None

    def _put_head_document(
        self, props: _Record, key: str, text: bytes, hlen: int
    ) -> bool:
        """Hold *text* under *key* among the rows of ``SceneInfo`` (*props*), once; whether that changes them."""
        name = key.encode()
        rows = [r for r in props.children if self._fm._scalars(r)[:1] == [name]]
        held = self._fm._scalars(rows[0]) if len(rows) == 1 else []
        if len(held) >= 5 and held[4] == text:
            return False
        s = self._fm._pack_string
        props.children[:] = [r for r in props.children if r not in rows]
        props.children.append(
            self._fm._new_record(
                b"P", (s(name), s(b"KString"), s(b""), s(b"U"), s(text)), (), hlen
            )
        )
        return True

    def document(self, path: str, key: str) -> Optional[Any]:
        """What :meth:`FbxMedia.document` documents."""
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            return self._head_document(self._fm._load(buf)[1], key)

    def set_document(
        self, src: str, key: str, data: Any, dst: Optional[str] = None
    ) -> bool:
        """What :meth:`FbxMedia.set_document` documents."""
        text = json.dumps(data).encode("utf-8")
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            props = self._scene_info(roots)
            if props is None:
                return False
            changed = self._put_head_document(
                props, key, text, self._fm._header_fmt(version >= 7500)[1]
            )
            target = dst or src
            if not changed and target == src:
                return True
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return True

    def note(self, path: str) -> Optional[Dict[str, Any]]:
        """What :meth:`FbxMedia.note` documents."""
        key = SceneRecords.HANDOFF.key
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = self._fm._load(buf)
            found = self._head_document(roots, key)
            if isinstance(found, dict):
                return found
            held = self._fm._applied_channel(roots, key)
        return held[1] if held is not None and isinstance(held[1], dict) else None

    def report(self, path: str) -> List[str]:
        """What :meth:`FbxMedia.report` documents."""
        note = self._fm.note(path)
        return HandoffRecord.report(
            note, self._fm.records(path, HandoffRecord.sought(note))
        )

    def set_note(
        self, src: str, note: Mapping[str, Any], dst: Optional[str] = None
    ) -> str:
        """What :meth:`FbxMedia.set_note` documents."""
        key = SceneRecords.HANDOFF.key.encode()
        text = json.dumps(dict(note)).encode("utf-8")
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            props = self._scene_info(roots)
            if props is None:
                found = self._fm._applied_channel(roots, SceneRecords.HANDOFF.key)
                if found is None:
                    return ""
                where = "node"
                changed = found[1] != json.loads(text)
                if changed:
                    self._fm._replace_prop(found[0], 4, self._fm._pack_string(text))
            else:
                where = "header"
                hlen = self._fm._header_fmt(version >= 7500)[1]
                changed = self._put_head_document(
                    props, SceneRecords.HANDOFF.key, text, hlen
                )
                for name, model in self._fm._models(roots):
                    if not self._is_carrier(name):
                        continue
                    for block in model.children:
                        if block.name != b"Properties70":
                            continue
                        kept = [
                            r
                            for r in block.children
                            if self._fm._scalars(r)[:1] != [key]
                        ]
                        if len(kept) != len(block.children):
                            block.children[:] = kept
                            changed = True
            if not changed:
                return where
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return where

    #: Where the scene's own carrier stands in a file it is made in: at the root's place.
    PLACE = {"Lcl Translation": (0.0, 0.0, 0.0), "Lcl Rotation": (0.0, 0.0, 0.0), "Lcl Scaling": (1.0, 1.0, 1.0)}

    def state_records(
        self,
        src: str,
        records: Mapping[str, str],
        dst: Optional[str] = None,
        place: Optional[Mapping[str, Sequence[float]]] = None,
    ) -> bool:
        """What :meth:`FbxMedia.state_records` documents."""
        place = self.PLACE if place is None else place
        texts = {key: text for key, text in records.items() if text}
        keys = SceneRecords.carried_keys() | texts.keys()
        target = dst or src
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            if self._fm._is_read(buf):
                part = self._stated(buf, target, texts, keys, place)
            elif _AsciiCarriers.reads(buf):
                stated, changed = self._pointed(texts, RecordIds(()))
                if stated.lacking:
                    logger.warning(
                        "%s is written as text, which holds no object ids: no reader finds the "
                        "objects its records name. Write it as binary.",
                        os.path.basename(target),
                    )
                part = _AsciiCarriers(buf).stated(target, {**texts, **changed}, keys, place)
            else:
                logger.warning(
                    "%s is written as FBX 2010 or older: it holds the scene's records as "
                    "they were last saved, and no object ids. Write it as FBX 2011 or newer "
                    "to state them as they are now.",
                    src,
                )
                return False
        if part:
            self._fm._promote(part, target)
        return True

    def _stated(
        self, buf: Any, target: str, texts: Mapping[str, str], keys: Iterable[str], place: Mapping[str, Sequence[float]]
    ) -> Optional[str]:
        """*target*'s part, the binary FBX *buf* with *texts* on the scene's own
        carrier, made where it has none, and none of *keys* besides on any; ``None``
        where that changes nothing."""
        fm = self._fm
        version, roots, footer_id, magic = fm._load(buf)
        hlen = fm._header_fmt(version >= 7500)[1]
        sections = {record.name: record for record in roots}
        objects, wires = sections.get(b"Objects"), sections.get(b"Connections")
        if objects is None or wires is None:
            raise ValueError("an FBX without its Objects or Connections section")
        graph = fm._model_graph(objects, wires)
        carriers = {oid for oid, name in graph["names"].items() if self._is_carrier(name)}
        own = self._own_carrier(graph)
        ours = {key.encode() for key in (*keys, RecordIds.KEY)}
        said = {key.encode(): text.encode() for key, text in texts.items()}
        changed, flags, s = False, b"U", fm._pack_string
        for oid in carriers:
            block = fm._find_properties(graph["records"][oid])
            for row in list(block.children) if block is not None else ():
                head = fm._scalars(row)
                key = head[0] if head else None
                if oid in own and key in said and len(head) >= 5:
                    flags, text = head[3], said.pop(key)
                    if head[4] == text:
                        continue
                    fm._replace_prop(row, 4, s(text))
                elif key in ours:
                    block.children.remove(row)
                else:
                    continue
                changed = True
        bare = {oid for oid in carriers if not fm._user_properties(graph["records"][oid])}
        changed = self._take_out(roots, sections, graph, bare - own if said else bare, hlen) or changed
        if said:
            holder = graph["records"][min(own)] if own else self._add_carrier(roots, sections, hlen, place)
            fm._properties(holder, hlen).children.extend(
                fm._new_record(b"P", (s(key), s(b"KString"), s(b""), s(flags), s(text)), (), hlen)
                for key, text in said.items()
            )
        changed = self._point(sections, hlen, target) or changed or bool(said)
        return fm._write_part(target, version, roots, footer_id, magic) if changed else None

    @staticmethod
    def _own_carrier(graph: Mapping[str, Any]) -> set:
        """The scene's own carrier among a file's Models, by id; empty for none. One: a
        linked module's may stand at the root too, under the same name."""
        return set(
            sorted(
                oid
                for oid, name in graph["names"].items()
                if SceneStoreBase.is_scene_carrier(name, root_level=oid not in graph["parent"])
            )[:1]
        )

    def _take_ids(self, objects: _Record) -> bool:
        """Take the id each of a file's Models holds (:class:`RecordIds`) off it, and those
        a host copies onto what a Model wears, its mesh, bone or armature; whether any held one."""
        held, names = False, ([RecordIds.KEY.encode()], [RecordIds.JOINTS.encode()])
        for record in objects.children:
            worn = record.name in (b"Model", b"Geometry", b"NodeAttribute")
            block = self._fm._find_properties(record) if worn else None
            for row in list(block.children) if block is not None else ():
                if self._fm._scalars(row)[:1] in names:
                    block.children.remove(row)
                    held = True
        return held

    @staticmethod
    def _pointed(
        texts: Mapping[str, Any],
        objects: RecordIds,
    ) -> Tuple[Stated, Dict[str, str]]:
        """What :meth:`RecordIds.state` makes of the records *texts* hold, over
        *objects*, and each text that changes: the note's too, which says their sizes."""
        records = {}
        for key, text in texts.items():
            try:
                records[key] = json.loads(text)
            except (TypeError, ValueError):
                continue  # nothing a reader takes
        stated = objects.state(records)
        changed = {
            key: json.dumps(new)
            for key, new in stated.records.items()
            if new != records[key]
        }
        note = records.get(HandoffRecord.KEY)
        held = note.get("records") if isinstance(note, dict) else None
        if changed and isinstance(held, dict):
            sizes = HandoffRecord.sizes(changed)
            held.update((key, size) for key, size in sizes.items() if key in held)
            changed[HandoffRecord.KEY] = json.dumps(note)
        return stated, changed

    def _point(self, sections: Mapping[bytes, _Record], hlen: int, path: str) -> bool:
        """Point the records on the scene's own carrier at the file's Models by the ids
        each holds (:class:`RecordIds`), under a stamp of this write, any id a Model
        held before gone; whether that changed the file, *path* as the log names it."""
        fm, s = self._fm, self._fm._pack_string
        graph = fm._model_graph(sections[b"Objects"], sections.get(b"Connections"))
        uids, objects = fm._record_ids(graph)
        held, own, rows = self._take_ids(sections[b"Objects"]), self._own_carrier(graph), {}
        for oid in own:
            block = fm._find_properties(graph["records"][oid])
            for row in block.children if block is not None else ():
                head = fm._scalars(row)
                if len(head) >= 5:
                    rows[head[0].decode("utf-8", "replace")] = row, head[4]
        stated, changed = self._pointed({key: text for key, (_row, text) in rows.items()}, objects)
        stated.say(logger, path)
        for key, text in changed.items():
            fm._replace_prop(rows[key][0], 4, s(text.encode()))
        ids = {uids[index]: id for index, id in stated.ids.items()}
        ids.update(dict.fromkeys(own if ids else (), stated.stamp))
        for oid, id in ids.items():
            cells = (RecordIds.KEY.encode(), b"KString", b"", b"U", id.encode())
            row = fm._new_record(b"P", tuple(map(s, cells)), (), hlen)
            fm._properties(graph["records"][oid], hlen).children.append(row)
        return bool(held or ids or changed)

    def _add_carrier(
        self, roots: List[_Record], sections: Mapping[bytes, _Record], hlen: int, place: Mapping[str, Sequence[float]]
    ) -> _Record:
        """The scene's own carrier, made at the root of a file with none: a null at
        *place*, as a host writes the node."""
        fm, s, name = self._fm, self._fm._pack_string, SceneStoreBase.name(Scope.DELIVERABLE).encode()
        objects, wires = sections[b"Objects"], sections[b"Connections"]
        node = fm._media_id("carrier", fm._taken_ids(roots, objects))
        shape = fm._media_id("carrier attribute", {node, *fm._taken_ids(roots, objects)})
        parts = {
            b"NodeAttribute": (shape, fm._new_record(b"TypeFlags", [s(b"Null")], (), hlen)),
            b"Model": (node, fm._new_record(b"Version", [fm._pack_int(232)], (), hlen)),
        }
        for kind, (uid, child) in parts.items():
            head = [fm._pack_long(uid), s(name + b"\x00\x01" + kind), s(b"Null")]
            objects.children.append(fm._new_record(kind, head, [child], hlen))
        fm._properties(objects.children[-1], hlen).children.extend(
            fm._new_record(b"P", (*map(s, (at.encode(), at.encode(), b"", b"A")), *map(fm._pack_double, xyz)), (), hlen)
            for at, xyz in place.items()
        )
        wires.children += [fm._connection(node, 0, None, hlen), fm._connection(shape, node, None, hlen)]
        fm._shift_definitions(sections, dict.fromkeys(parts, 1), hlen)
        return objects.children[-1]

    def drop_records(self, src: str, dst: Optional[str] = None) -> List[str]:
        """What :meth:`FbxMedia.drop_records` documents."""
        with open(src, "rb") as fh:
            if fh.read(len(FBX_MAGIC)) != FBX_MAGIC:
                return []
        note = self._fm.note(src)
        held = self._drop_carriers(src, dst, Scope.DELIVERABLE)
        if held is None:
            return []
        dropped = [key for key in held if key != HandoffRecord.KEY]
        if note is not None:
            self._fm.set_note(dst or src, HandoffRecord.plain("fbx", note, dropped))
        return dropped

    def drop_private(self, src: str, dst: Optional[str] = None) -> List[str]:
        """What :meth:`FbxMedia.drop_private` documents."""
        named = SceneStoreBase.name(Scope.PRIVATE).encode()
        marker, find = LightmapRecord.MARKER.encode(), FileUtils.find_mapped
        if not os.path.getsize(src):  # which mmap refuses
            return []
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            holds, read = find(buf, named) >= 0, self._fm._is_read(buf)
            # A marker is a few hundred bytes, right behind its name.
            at, folders = find(buf, marker), False
            while at >= 0 and not folders:
                near = buf[at : at + 4096]
                folders = b'"dir"' in near or b"&quot;dir&quot;" in near  # ASCII's
                at = find(buf, marker, at + 1)
        if (holds or folders) and not read:
            logger.warning(
                "%s holds what the scene keeps private (%s), and an ASCII FBX or one "
                "of FBX 2010 or older cannot be cleaned. Write it as binary, FBX "
                "2011 or newer, to leave that out.",
                src,
                f"a '{named.decode()}' node" if holds else f"a folder in '{marker.decode()}'",
            )
            return []
        cleaned = self._drop_marker_folders(src, dst) if folders else []
        if not holds:
            return cleaned
        dropped = self._drop_carriers(dst if cleaned and dst else src, dst, Scope.PRIVATE)
        return sorted([*cleaned, *(dropped or ())])

    def _drop_marker_folders(self, src: str, dst: Optional[str]) -> List[str]:
        """Take the folder an older bake kept on an object's marker off every
        model of the binary FBX *src* (``LightmapRecord.folderless_marker``): what
        was dropped, as :meth:`drop_private` lists it."""
        key, changed = LightmapRecord.MARKER, False
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            for _name, model in self._fm._models(roots):
                for block in (c for c in model.children if c.name == b"Properties70"):
                    for prop in block.children:
                        head = self._fm._scalars(prop)
                        if len(head) < 5 or head[0] != key.encode():
                            continue
                        kept = LightmapRecord.folderless_marker(head[4])
                        if kept is not None:
                            self._fm._replace_prop(
                                prop, 4, self._fm._pack_string(kept.encode("utf-8"))
                            )
                            changed = True
            if not changed:
                return []
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return [f"{key}.dir"]

    def _drop_carriers(
        self, src: str, dst: Optional[str], scope: Scope
    ) -> Optional[List[str]]:
        """Take every carrier of *scope* out of the binary FBX *src*, with what
        it alone owns: the keys they held, sorted, or None for a file with no
        such node (not written). One with content under it stays, bare: of the
        declared records, or, a private one, of every user property. A
        deliverable's go with the embedded files only a record names."""
        shipped = scope is Scope.DELIVERABLE
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None:
                return None
            graph = self._fm._model_graph(objects, sections.get(b"Connections"))
            carriers = {
                oid
                for oid, name in graph["names"].items()
                if self._is_carrier(name, scope)
            }
            if not carriers:
                return None
            held = {
                key
                for oid in carriers
                for key in self._fm._user_properties(graph["records"][oid])
            }
            keys = held
            if shipped:
                self._take_ids(objects)  # which only the records point by
                keys = {spec.key.encode() for spec in SceneRecords.deliverable()}
                held &= keys
            hlen = self._fm._header_fmt(version >= 7500)[1]
            for oid in carriers - self._bare(graph, carriers):
                for block in graph["records"][oid].children:
                    if block.name == b"Properties70":
                        block.children[:] = [
                            r
                            for r in block.children
                            if not keys & set(self._fm._scalars(r)[:1])
                        ]
            self._take_out(roots, sections, graph, carriers, hlen, media=shipped)
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return sorted(key.decode() for key in held)

    @staticmethod
    def _bare(graph: Mapping[str, Any], carriers: Iterable[int]) -> set:
        """The ones of *carriers* with no content under them, deepest first: a carrier
        under a carrier is content of neither."""
        carriers, gone = set(carriers), set()
        while True:
            bare = {
                oid
                for oid in carriers - gone
                if not set(graph["children"].get(oid, ())) - gone
            }
            if not bare:
                return gone
            gone |= bare

    def _take_out(
        self,
        roots: List[_Record],
        sections: Mapping[bytes, _Record],
        graph: Mapping[str, Any],
        carriers: Iterable[int],
        hlen: int,
        media: bool = False,
    ) -> bool:
        """Take each of *carriers* with nothing under it (:meth:`_bare`) out of the file,
        with what it alone owns, *media* with the embedded files only a record names;
        whether that took anything."""
        gone, objects = self._bare(graph, carriers), sections[b"Objects"]
        if not (gone or media):
            return False
        takes = _TakeCurves(self._fm, roots, hlen)
        held_takes = {}
        for take, stack in takes.stacks.items():
            times = self._fm._named_times(takes.records[stack])
            if any(
                self._fm._takes._moved(takes, take, oid) for oid in gone
            ) and times.get(b"LocalStop", 0) > times.get(b"LocalStart", 0):
                held_takes[take] = (
                    times.get(b"LocalStart", 0),
                    times[b"LocalStop"],
                )
        removed = self._fm._owned_closure(graph, gone)
        # The SDK embeds a file once, in the first Video naming it, so one
        # nothing samples may hold the bytes of one a texture does.
        videos = {
            graph["id_of"][id(r)]: r
            for r in objects.children
            if r.name == b"Video" and id(r) in graph["id_of"]
        }
        loose = {
            oid
            for oid in (videos if media else ())
            if not graph["owners"].get(oid, set()) - {0}
        }
        fold = SceneRecords.GLB_MEDIA.fold  # a file name, ignoring case as readers do
        sampled = {
            fold(self._fm._video_file(r))
            for oid, r in videos.items()
            if oid not in loose
        }
        removed |= {
            oid
            for oid in loose
            if fold(self._fm._video_file(videos[oid])) not in sampled
        }
        self._fm._remove_objects(
            sections,
            graph,
            removed,
            hlen,
            also=lambda record: (
                record.name == b"Pose"
                and self._fm._drop_pose_nodes(record, removed)
            ),
        )
        if held_takes:
            self._fm._takes._hold(roots, held_takes, hlen, carrier=False)
        return bool(removed)

    def drop_redundant_properties(
        self, src: str, markers: Iterable[str] = (), dst: Optional[str] = None, marks: Iterable[str] = ()
    ) -> Dict[str, int]:
        """What :meth:`FbxMedia.drop_redundant_properties` documents."""
        everywhere = {name.encode("utf-8") for name in marks}
        names = {name.encode("utf-8") for name in markers} | everywhere
        report = {"markers": 0, "empty": 0}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            held = [(self._is_carrier(name), names, model) for name, model in self._fm._models(roots)]
            if everywhere:  # what a model holds too: its geometry, its materials, its bones' own
                held += [(False, everywhere, record) for root in roots if root.name == b"Objects" for record in root.children if record.name != b"Model"]
            for carrier, names, record in held:
                for child in record.children:
                    if child.name != b"Properties70":
                        continue
                    kept = []
                    for prop in child.children:
                        head = self._fm._scalars(prop)
                        user = len(head) >= 4 and b"U" in bytes(head[3] or b"")
                        if user and head[0] in names:
                            report["markers"] += 1
                            continue
                        if (
                            user
                            and carrier
                            and len(head) >= 5
                            and head[1] == b"KString"
                            and not head[4]
                        ):
                            report["empty"] += 1
                            continue
                        kept.append(prop)
                    child.children = kept
            if not (report["markers"] or report["empty"]):
                return report
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return report

    @staticmethod
    def _is_carrier(name: Optional[str], scope: Scope = Scope.DELIVERABLE) -> bool:
        """Whether a file being written names a carrier *name*: as every reader takes it
        (``SceneStoreBase.is_carrier``), or a linked one beside the scene's own, which
        Blender's writer names after its library (``data_export_L_module.blend``)."""
        return SceneStoreBase.is_carrier((name or "").partition("_L_")[0], scope)

    def _drop_channel(self, roots: Iterable[_Record], key: str) -> bool:
        """Remove the *key* record from every ``data_export`` carrier; whether
        one held it."""
        wanted, found = key.encode("utf-8"), False
        for name, model in self._fm._models(roots):
            if not self._is_carrier(name):
                continue
            for props in (c for c in model.children if c.name == b"Properties70"):
                kept = [
                    prop
                    for prop in props.children
                    if self._fm._scalars(prop)[:1] != [wanted]
                ]
                found = found or len(kept) != len(props.children)
                props.children = kept
        return found

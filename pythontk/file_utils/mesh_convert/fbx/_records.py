# !/usr/bin/python
# coding=utf-8
"""The scene records an FBX carries, and the documents at its head.

A part of :class:`~pythontk.file_utils.mesh_convert.fbx_media.FbxMedia`,
which documents each public call; the container itself is ``_codec``.
"""

from __future__ import annotations

import json
import mmap
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Tuple,
)

from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord
from pythontk.core_utils.engines.scene_export.scene_records import Scope, SceneRecords
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.file_utils.mesh_convert.fbx_file import FBX_MAGIC
from pythontk.file_utils.mesh_convert.fbx._codec import _Record, _TakeCurves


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

    def record(self, path: str, key: str) -> Optional[Any]:
        """What :meth:`FbxMedia.record` documents."""
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = self._fm._load(buf)
            found = self._fm._applied_channel(roots, key)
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
                    if not SceneStoreBase.is_carrier(name):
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

    def drop_records(self, src: str, dst: Optional[str] = None) -> List[str]:
        """What :meth:`FbxMedia.drop_records` documents."""
        with open(src, "rb") as fh:
            if fh.read(len(FBX_MAGIC)) != FBX_MAGIC:
                return []
        note = self._fm.note(src)
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None:
                return []
            graph = self._fm._model_graph(objects, sections.get(b"Connections"))
            carriers = {
                oid
                for oid, name in graph["names"].items()
                if SceneStoreBase.is_carrier(name)
            }
            if not carriers:
                return []
            keys = {spec.key.encode() for spec in SceneRecords.deliverable()}
            held = {
                key
                for oid in carriers
                for key in self._fm._user_properties(graph["records"][oid])
            } & keys
            # Deepest first: a carrier under a carrier is content of neither.
            gone: set = set()
            while True:
                bare = {
                    oid
                    for oid in carriers - gone
                    if not set(graph["children"].get(oid, ())) - gone
                }
                if not bare:
                    break
                gone |= bare
            for oid in carriers - gone:
                for block in graph["records"][oid].children:
                    if block.name == b"Properties70":
                        block.children[:] = [
                            r
                            for r in block.children
                            if not keys & set(self._fm._scalars(r)[:1])
                        ]
            hlen = self._fm._header_fmt(version >= 7500)[1]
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
            loose = {oid for oid in videos if not graph["owners"].get(oid, set()) - {0}}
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
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        dropped = sorted(key.decode() for key in held - {HandoffRecord.KEY.encode()})
        if note is not None:
            self._fm.set_note(target, HandoffRecord.plain("fbx", note, dropped))
        return dropped

    def drop_redundant_properties(
        self, src: str, markers: Iterable[str] = (), dst: Optional[str] = None
    ) -> Dict[str, int]:
        """What :meth:`FbxMedia.drop_redundant_properties` documents."""
        names = {name.encode("utf-8") for name in markers}
        report = {"markers": 0, "empty": 0}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            for name, model in self._fm._models(roots):
                carrier = SceneStoreBase.is_carrier(name)
                for child in model.children:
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

    def _drop_channel(self, roots: Iterable[_Record], key: str) -> bool:
        """Remove the *key* record from every ``data_export`` carrier; whether
        one held it."""
        wanted, found = key.encode("utf-8"), False
        for name, model in self._fm._models(roots):
            if not SceneStoreBase.is_carrier(name):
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

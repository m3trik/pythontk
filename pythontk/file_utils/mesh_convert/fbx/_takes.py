# !/usr/bin/python
# coding=utf-8
"""An FBX's animation takes: dropped, kept, fitted, held and merged.

A part of :class:`~pythontk.file_utils.mesh_convert.fbx_media.FbxMedia`,
which documents each public call; the container itself is ``_codec``.
"""

from __future__ import annotations

import logging
import mmap
import os
import struct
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

from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
from pythontk.file_utils.mesh_convert.fbx._codec import LOG_NAME, _Record, _TakeCurves


class _Takes:
    """An FBX's animation takes: dropped, kept, fitted, held and merged."""

    #: The objects an animation take owns, owner first: a stack holds layers,
    #: a layer holds curve nodes, a curve node holds curves.
    TAKE_CHAIN = (
        b"AnimationStack",
        b"AnimationLayer",
        b"AnimationCurveNode",
        b"AnimationCurve",
    )

    #: The channels every importer of a take reads as motion: what one of them
    #: holds, an engine plays as a clip.
    TRANSFORM_CHANNELS = ("Lcl Translation", "Lcl Rotation", "Lcl Scaling")

    #: The name :meth:`merge_takes` gives the one take it leaves: the take an
    #: unsplit export carries, so an importer meets the plain one-take file
    #: the merge has made of it (Blender names each action ``<object>|Take
    #: 001``, as for any Maya file).
    MERGED_TAKE = "Take 001"

    def __init__(self, fm):
        self._fm = fm

    def _drop_stacks(
        self, sections: Mapping[bytes, _Record], stacks: Mapping[int, str]
    ) -> Dict[str, Any]:
        """Remove the ``AnimationStack`` objects *stacks* names, and everything
        only they own -- :meth:`FbxMedia.drop_takes` on a parsed file.

        Returns:
            ``{"takes", "objects", "connections"}`` as ``drop_takes`` reports.
        """
        objects = sections[b"Objects"]
        alive = {
            name
            for uid, name in self._fm._stacks(sections).items()
            if uid not in stacks
        }
        kind_of: Dict[int, bytes] = {}
        id_of_record: Dict[int, int] = {}
        for record in objects.children:
            if (
                record.name not in self._fm.TAKE_CHAIN
                and record.name not in self._fm.SOUND_CHAIN
            ):
                continue
            head = self._fm._scalars(record)
            if not head or not isinstance(head[0], int):
                continue
            kind_of[head[0]] = record.name
            id_of_record[id(record)] = head[0]

        connections = sections.get(b"Connections")
        rows = [
            (record, self._fm._scalars(record))
            for record in (connections.children if connections else [])
        ]
        parents: Dict[int, List[int]] = {}
        for _record, row in rows:
            if len(row) >= 3 and row[1] in kind_of:
                parents.setdefault(row[1], []).append(row[2])

        # Owner-first, so every owner's verdict is settled before its
        # members are judged.
        dropped = set(stacks)
        for chain in (self._fm.TAKE_CHAIN, self._fm.SOUND_CHAIN):
            for owner, member in zip(chain, chain[1:]):
                for oid, kind in kind_of.items():
                    if kind != member:
                        continue
                    owners = [
                        p for p in parents.get(oid, ()) if kind_of.get(p) == owner
                    ]
                    if owners and all(p in dropped for p in owners):
                        dropped.add(oid)
        self._hand_on_sounds(
            [r for r in objects.children if r.name == b"Audio"],
            {uid for uid in dropped if kind_of[uid] == b"Audio"},
        )

        removed: Dict[bytes, int] = {}
        survivors = []
        for record in objects.children:
            oid = id_of_record.get(id(record))
            if oid in dropped:
                removed[record.name] = removed.get(record.name, 0) + 1
            else:
                survivors.append(record)
        objects.children = survivors

        report: Dict[str, Any] = {"takes": list(stacks.values()), "objects": {}}
        report["connections"] = 0
        if connections is not None:
            connections.children = [
                record
                for record, row in rows
                if not (len(row) >= 3 and (row[1] in dropped or row[2] in dropped))
            ]
            report["connections"] = len(rows) - len(connections.children)

        # A Takes entry is a name: it goes with the last stack of that name.
        gone = set(stacks.values()) - alive
        takes = sections.get(b"Takes")
        if takes is not None:
            takes.children = [
                child
                for child in takes.children
                if not (child.name == b"Take" and self._fm._head_string(child) in gone)
            ]
            left = [
                self._fm._head_string(c) for c in takes.children if c.name == b"Take"
            ]
            for child in takes.children:
                if child.name == b"Current" and self._fm._head_string(child) in gone:
                    if left:
                        child.replaced = self._fm._pack_string(left[0].encode("utf-8"))

        definitions = sections.get(b"Definitions")
        if definitions is not None:
            total = 0
            for object_type in definitions.children:
                if object_type.name != b"ObjectType":
                    continue
                head = self._fm._scalars(object_type)
                count = removed.get(head[0], 0) if head else 0
                if count:
                    self._fm._shift_count(object_type, -count)
                    total += count
            if total:
                self._fm._shift_count(definitions, -total)
        report["objects"] = {k.decode(): v for k, v in removed.items()}
        return report

    def _hand_on_sounds(self, clips: Sequence[_Record], dropped: set) -> None:
        """Give each sound's bytes to a clip that stays, where the clip holding
        them is *dropped* (object ids): a sound is in the file once."""
        empty: Dict[str, _Record] = {}
        for clip in clips:
            content = self._fm._audio_content(clip)
            if (
                content is not None
                and not content.payload
                and self._fm._scalars(clip)[0] not in dropped
            ):
                empty.setdefault(self._fm._audio_path(clip), content)
        for clip in clips:
            content = self._fm._audio_content(clip)
            if (
                content is None
                or not content.payload
                or self._fm._scalars(clip)[0] not in dropped
            ):
                continue
            heir = empty.pop(self._fm._audio_path(clip), None)
            if heir is not None:
                heir.replaced, heir.prop_count = bytes(content.payload), 1

    def _take_rows(
        self, objects: _Record, connections: Optional[_Record]
    ) -> Tuple[List[Tuple[str, int, str, Any]], List[Tuple[str, Any, Any, Any]]]:
        """``(rows, links)`` for :meth:`FbxFile._build_take_model`: each object
        (an ``AnimationCurve`` with its key arrays decoded) and each
        connection of a parsed file."""
        wanted = {name.encode("ascii") for name in FbxFile.CURVE_ARRAYS}
        rows = []
        for record in objects.children:
            head = self._fm._scalars(record)
            if not head or not isinstance(head[0], int):
                continue
            arrays = None
            if record.name == b"AnimationCurve":
                arrays = {
                    child.name.decode("ascii"): self._fm._decoded(child)[0]
                    for child in record.children
                    if child.name in wanted and child.prop_count
                }
            display = FbxFile.display_name(head[1]) if len(head) > 1 else None
            rows.append(
                (record.name.decode("ascii", "replace"), head[0], display or "", arrays)
            )
        links = []
        for record in connections.children if connections is not None else ():
            row = self._fm._scalars(record)
            if len(row) < 3:
                continue
            kind = (
                row[0].decode("ascii", "replace")
                if isinstance(row[0], bytes)
                else str(row[0])
            )
            prop = (
                row[3].decode("utf-8", "replace")
                if len(row) > 3 and isinstance(row[3], bytes)
                else None
            )
            links.append((kind, row[1], row[2], prop))
        return rows, links

    def _declare_component(
        self, node: _Record, donor: Optional[_Record], component: str, hlen: int
    ) -> None:
        """Give curve node *node* the ``P`` row for *component* when it has
        none: the *donor* node's (the curve's former node), else a zero."""
        wanted = component.encode("utf-8")
        block = self._fm._properties(node, hlen)
        if any(self._fm._scalars(p)[:1] == [wanted] for p in block.children):
            return
        source_block = self._fm._find_properties(donor) if donor is not None else None
        for source in source_block.children if source_block is not None else ():
            if self._fm._scalars(source)[:1] == [wanted]:
                block.children.append(
                    _Record(source.name, source.prop_count, bytes(source.payload))
                )
                return
        s = self._fm._pack_string
        block.children.append(
            self._fm._new_record(
                b"P",
                [
                    s(wanted),
                    s(b"Number"),
                    s(b""),
                    s(b"A"),
                    b"D" + struct.pack("<d", 0.0),
                ],
                (),
                hlen,
            )
        )

    def _set_times(
        self, record: _Record, times: Mapping[bytes, int], hlen: int
    ) -> None:
        """Set the ``KTime`` rows *times* names on *record*'s
        ``Properties70``, adding any it lacks."""
        block = self._fm._properties(record, hlen)
        pending = dict(times)
        s = self._fm._pack_string
        for prop in block.children:
            head = self._fm._scalars(prop)
            if len(head) >= 4 and head[0] in pending:
                value = pending.pop(head[0])
                prop.replaced = b"".join(s(h) for h in head[:4]) + self._fm._pack_long(
                    value
                )
                prop.prop_count = 5
        for key, value in pending.items():
            block.children.append(
                self._fm._new_record(
                    b"P",
                    [
                        s(key),
                        s(b"KTime"),
                        s(b"Time"),
                        s(b""),
                        self._fm._pack_long(value),
                    ],
                    (),
                    hlen,
                )
            )

    def _rename_take(
        self,
        sections: Mapping[bytes, _Record],
        stack: _Record,
        old: str,
        new: str,
        span: Sequence[int],
        hlen: int,
    ) -> None:
        """Name the take on *stack* *new* everywhere the file names it -- the
        stack, its ``Takes`` entry (file name and times, set to *span*'s
        extent) and ``Takes/Current``."""
        s = self._fm._pack_string
        self._fm._rename_object(stack, old, new, b"AnimStack")
        takes = sections.get(b"Takes")
        if takes is None:
            return
        if not takes.children and not takes.tail:
            takes.tail = b"\0" * (hlen + 1)  # it gains a child below
        times = []
        if span:
            times = [self._fm._pack_long(min(span)), self._fm._pack_long(max(span))]
        entry = next(
            (
                c
                for c in takes.children
                if c.name == b"Take" and self._fm._head_string(c) == old
            ),
            None,
        )
        if entry is None:
            entry = self._fm._new_record(b"Take", [s(b"")], [], hlen)
            takes.children.append(entry)
        entry.replaced = s(new.encode("utf-8"))
        self._set_entry_fields(
            entry,
            {
                b"FileName": [s(new.replace(" ", "_").encode("utf-8") + b".tak")],
                **({b"LocalTime": times, b"ReferenceTime": times} if times else {}),
            },
            hlen,
        )
        current = next((c for c in takes.children if c.name == b"Current"), None)
        if current is None:
            current = self._fm._new_record(b"Current", [s(b"")], (), hlen)
            takes.children.insert(0, current)
        current.replaced = s(new.encode("utf-8"))

    def _set_entry_fields(
        self, entry: _Record, fields: Mapping[bytes, List[bytes]], hlen: int
    ) -> None:
        """Set each ``{tag: packed props}`` child of a ``Takes/Take`` *entry*,
        adding any it lacks."""
        pending = dict(fields)
        for child in entry.children:
            if child.name in pending:
                props = pending.pop(child.name)
                child.replaced, child.prop_count = b"".join(props), len(props)
        if pending and not entry.children and not entry.tail:
            entry.tail = b"\0" * (hlen + 1)
        for tag, props in pending.items():
            entry.children.append(self._fm._new_record(tag, props, (), hlen))

    def _take_entry(
        self, sections: Mapping[bytes, _Record], name: str
    ) -> Optional[_Record]:
        """The ``Takes/Take`` entry of the take *name*, or None."""
        takes = sections.get(b"Takes")
        return next(
            (
                c
                for c in (takes.children if takes is not None else ())
                if c.name == b"Take" and self._fm._head_string(c) == name
            ),
            None,
        )

    def _plays_records(self, roots: Sequence[_Record]) -> bool:
        """Whether a record the file carries plays on a take: a cue of
        ``audio``, a curve of ``render_effects``."""
        plays = {SceneRecords.AUDIO.key: "cues", SceneRecords.VISIBILITY.key: "curves"}
        found = self._fm._applied_channels(roots, tuple(plays))
        return any(
            isinstance(hit[1], dict) and hit[1].get(plays[key])
            for key, hit in found.items()
        )

    def _declare(self, takes: _TakeCurves, name: str, lo: int, hi: int, hlen: int) -> None:
        """Make *name* a take of *takes*' file playing *lo* to *hi* (ticks), added
        where the file lacks it."""
        stack = takes.stack(name)
        times = {
            b"LocalStart": lo,
            b"LocalStop": hi,
            b"ReferenceStart": lo,
            b"ReferenceStop": hi,
        }
        if self._fm._named_times(stack) != times:
            self._set_times(stack, times, hlen)
        self._declare_take(takes.sections, name, lo, hi, hlen)

    def _hold(
        self,
        roots: List[_Record],
        windows: Mapping[str, Tuple[int, int]],
        hlen: int,
        carrier: bool = True,
    ) -> bool:
        """Hold a node of the parsed file over each take of *windows* (ticks) --
        :meth:`FbxMedia.hold_takes` on its records -- adding a take it lacks:
        the carrier, or with *carrier* off (a file that ships none) the first
        node none of those takes moves. ``False``, nothing changed, when there
        is no such node."""
        takes = _TakeCurves(self._fm, roots, hlen)
        if not takes.writable:
            return False
        parents = self._fm._model_parents(roots)
        nodes = [
            (name, record, self._fm._scalars(record)[0])
            for name, record in self._fm._models(roots)
        ]
        if carrier:
            nodes = [n for n in nodes if SceneStoreBase.is_carrier(n[0])]
            nodes.sort(
                key=lambda n: (
                    not SceneStoreBase.is_scene_carrier(n[0], n[2] not in parents)
                )
            )
        else:
            # One under another first: an importer may make a lone root the
            # model itself, which the hold would pin where it was exported.
            nodes = [
                n
                for n in nodes
                if not any(self._moved(takes, take, n[2]) for take in windows)
            ]
            nodes.sort(key=lambda n: n[2] not in parents)
        if not nodes:
            return False
        _name, holder, holder_id = nodes[0]
        block = self._fm._find_properties(holder)
        rest = next(
            (
                [float(v) for v in self._fm._decoded(prop)[4:7]]
                for prop in (block.children if block is not None else ())
                if self._fm._scalars(prop)[:1] == [b"Lcl Translation"]
            ),
            [0.0, 0.0, 0.0],
        )
        for name, (lo, hi) in windows.items():
            self._declare(takes, name, lo, hi, hlen)
            curve = takes.curve(
                name,
                holder_id,
                "Lcl Translation",
                "d|X",
                "T",
                dict(zip(("d|X", "d|Y", "d|Z"), rest)),
            )
            # One attribute run for both keys: linear, no tangent of its own.
            self._fm._write_curve(
                curve,
                [lo, hi],
                [rest[0]] * 2,
                [FbxFile._LINEAR],
                [(0.0, 0.0, 0.0, 0.0)],
                [2],
                hlen,
            )
        takes.close()
        return True

    @staticmethod
    def _moved(takes: _TakeCurves, take: str, model: int) -> bool:
        """Whether *take* holds a curve of *model*'s translation."""
        return any(
            takes.find(take, model, "Lcl Translation", axis) is not None
            for axis in ("d|X", "d|Y", "d|Z")
        )

    def _declare_take(
        self, sections: Mapping[bytes, _Record], name: str, lo: int, hi: int, hlen: int
    ) -> None:
        """Declare the take *name* over ``lo..hi`` (ticks) in the ``Takes``
        section, its entry added where the file has none."""
        takes = sections.get(b"Takes")
        if takes is None:
            return
        entry = self._take_entry(sections, name)
        span = [self._fm._pack_long(lo), self._fm._pack_long(hi)]
        fields = {b"LocalTime": span, b"ReferenceTime": span}
        if entry is None:
            text = name.encode("utf-8")
            entry = self._fm._new_record(
                b"Take", [self._fm._pack_string(text)], [], hlen
            )
            if not takes.children and not takes.tail:
                takes.tail = b"\0" * (hlen + 1)  # it gains a child here
            takes.children.append(entry)
            fields = {
                b"FileName": [
                    self._fm._pack_string(text.replace(b" ", b"_") + b".tak")
                ],
                **fields,
            }
        self._set_entry_fields(entry, fields, hlen)

    def _stack_times(self, record: _Record) -> List[int]:
        """The ``KTime`` values of a stack's ``Properties70``."""
        found = []
        for child in record.children:
            if child.name != b"Properties70":
                continue
            for prop in child.children:
                head = self._fm._scalars(prop)
                if len(head) >= 5 and head[1] == b"KTime" and isinstance(head[4], int):
                    found.append(head[4])
        return found

    def drop_takes(
        self,
        src: str,
        dst: Optional[str] = None,
        *,
        names: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.drop_takes` documents."""
        wanted = None if names is None else {str(name) for name in names}
        report: Dict[str, Any] = {"takes": [], "objects": {}, "connections": 0}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {record.name: record for record in roots}
            if sections.get(b"Objects") is None:
                return report
            stacks = {
                uid: name
                for uid, name in self._fm._stacks(sections).items()
                if wanted is None or name in wanted
            }
            if not stacks:
                return report
            report = self._drop_stacks(sections, stacks)
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return report

    def keep_takes(
        self,
        path: str,
        names: Iterable[str],
        logger: Any = None,
    ) -> Optional[Dict[str, Any]]:
        """What :meth:`FbxMedia.keep_takes` documents."""
        log = logger or logging.getLogger(LOG_NAME)
        # The shot/take join ignores case as every reader of it does: both
        # names lower-cased (the guide's name rule; a take is no file name).
        declared = {str(name).lower() for name in names or ()}
        if not declared or not os.path.isfile(path or ""):
            return None
        try:
            present = FbxFile.load(path, raw_payloads=False).take_names()
            drop = [name for name in present if name.lower() not in declared]
            if not drop or len(drop) == len(present):
                return None
            report = self._fm.drop_takes(path, names=drop)
        except Exception as error:  # noqa: BLE001 - the write already happened
            log.warning(
                "The takes no shot names could not be dropped; the FBX ships "
                "them beside the shot takes: %s",
                error,
                exc_info=not isinstance(error, ValueError),  # a file not read here: no fault
            )
            return None
        shipped = len(present) - len(report["takes"])
        log.info(
            f"Dropped {', '.join(report['takes'])} from the FBX: it ships "
            f"{shipped} {'take' if shipped == 1 else 'takes'}, the ones its shots hold."
        )
        return report

    def fit_take_windows(
        self, path: str, logger: Any = None
    ) -> Dict[str, Tuple[float, float]]:
        """What :meth:`FbxMedia.fit_take_windows` documents."""
        log = logger or logging.getLogger(LOG_NAME)
        if not os.path.isfile(path or ""):
            return {}
        rate = FbxFile.TICKS_PER_SECOND
        try:
            fbx = FbxFile.load(path, raw_payloads=False, span_arrays=("KeyTime",))
            held = fbx.take_ticks()
            windows = dict(fbx.take_windows())
            part = None
            with (
                open(path, "rb") as fh,
                mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
            ):
                version, roots, footer_id, magic = self._fm._load(buf)
                sections = {record.name: record for record in roots}
                hlen = self._fm._header_fmt(version >= 7500)[1]
                objects = sections.get(b"Objects")
                changed = False
                for record in objects.children if objects is not None else ():
                    if record.name != b"AnimationStack":
                        continue
                    head = self._fm._scalars(record)
                    name = FbxFile.display_name(head[1]) if len(head) > 1 else None
                    if name not in held:
                        continue
                    lo, hi = held[name]
                    windows[name] = (lo / rate, hi / rate)
                    times = {
                        b"LocalStart": lo,
                        b"LocalStop": hi,
                        b"ReferenceStart": lo,
                        b"ReferenceStop": hi,
                    }
                    if self._fm._named_times(record) != times:
                        self._set_times(record, times, hlen)
                        changed = True
                    entry = self._take_entry(sections, name)
                    if entry is None:
                        continue
                    stated = {
                        child.name: list(self._fm._scalars(child)[:2])
                        for child in entry.children
                    }
                    if any(
                        stated.get(tag) != [lo, hi]
                        for tag in (b"LocalTime", b"ReferenceTime")
                    ):
                        span = [self._fm._pack_long(lo), self._fm._pack_long(hi)]
                        self._set_entry_fields(
                            entry, {b"LocalTime": span, b"ReferenceTime": span}, hlen
                        )
                        changed = True
                if changed:
                    part = self._fm._write_part(path, version, roots, footer_id, magic)
            if part is not None:
                self._fm._promote(part, path)
        except Exception as error:  # noqa: BLE001 - the write already happened
            log.warning(
                "The FBX's takes could not be fitted to what they hold; each "
                "ships the window its writer declared: %s",
                error,
                exc_info=not isinstance(error, ValueError),
            )
            return {}
        return windows

    def hold_takes(
        self,
        path: str,
        takes: Optional[Mapping[str, Tuple[float, float]]] = None,
        *,
        shotless: bool = False,
        logger: Any = None,
    ) -> Dict[str, Tuple[float, float]]:
        """What :meth:`FbxMedia.hold_takes` documents."""
        log = logger or logging.getLogger(LOG_NAME)
        if not os.path.isfile(path or ""):
            return {}
        rate = FbxFile.TICKS_PER_SECOND

        def ticks(
            spans: Mapping[str, Tuple[float, float]],
        ) -> Dict[str, Tuple[int, int]]:
            return {
                str(n): (round(s * rate), round(e * rate))
                for n, (s, e) in spans.items()
            }

        try:
            fbx = FbxFile.load(path, raw_payloads=False, span_arrays=("KeyTime",))
            present = fbx.take_names()
            declared = ticks(fbx.take_windows())
            windows = {name: declared[name] for name in present if name in declared}
            windows.update(ticks(takes or {}))
            windows = {
                name: span for name, span in windows.items() if span[1] > span[0]
            }
            curves = fbx.take_curves()

            def plays(name: str) -> bool:
                lo, hi = windows[name]
                return declared.get(name) == (lo, hi) and any(
                    prop in self._fm.TRANSFORM_CHANNELS
                    and first is not None
                    and first <= lo + 1
                    and last >= hi - 1
                    for (_target, prop, _channel), (first, last, _count) in curves.get(
                        name, {}
                    ).items()
                )

            if all(name in present and plays(name) for name in windows):
                return {}
            with (
                open(path, "rb") as fh,
                mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
            ):
                version, roots, footer_id, magic = self._fm._load(buf)
                if shotless and not self._plays_records(roots):
                    return {}
                if not self._hold(
                    roots, windows, self._fm._header_fmt(version >= 7500)[1]
                ):
                    return {}
                part = self._fm._write_part(path, version, roots, footer_id, magic)
            self._fm._promote(part, path)
        except Exception as error:  # noqa: BLE001 - the write already happened
            log.warning(
                "The FBX's takes could not be held: a take that moves nothing "
                "may import as no clip: %s",
                error,
                exc_info=not isinstance(error, ValueError),
            )
            return {}
        log.debug(
            f"Held {', '.join(windows)} over {'its window' if len(windows) == 1 else 'their windows'}."
        )
        return {name: (lo / rate, hi / rate) for name, (lo, hi) in windows.items()}

    def merge_takes(
        self,
        src: str,
        dst: Optional[str] = None,
        *,
        takes: Optional[Iterable[str]] = None,
        name: Optional[str] = MERGED_TAKE,
        tolerance: float = 1e-4,
        keep: Iterable[str] = (),
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.merge_takes` documents."""
        report: Dict[str, Any] = {
            "path": None,
            "take": None,
            "takes": [],
            "dropped": [],
            "channels": 0,
            "keys": 0,
            "seams": 0,
            "rewired": 0,
            "objects": {},
            "connections": 0,
        }
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None:
                return report
            connections = sections.get(b"Connections")
            if connections is None:  # nothing is wired, so nothing is keyed
                return report
            hlen = self._fm._header_fmt(version >= 7500)[1]
            model = FbxFile._build_take_model(*self._take_rows(objects, connections))
            current, fps = self._fm._takes_settings(sections)
            known = [take["name"] for take in model["takes"]]
            parked = [str(take) for take in keep]
            if takes is None:
                wanted = FbxFile._layout(model, current, tolerance, fps)["live"]
                named = list(parked)
            else:
                wanted = [str(take) for take in takes]
                named = wanted + parked
            missing = [take for take in named if take not in known]
            if missing:
                raise ValueError(
                    f"FBX {src!r} has no take {', '.join(map(repr, missing))}; "
                    f"it has {', '.join(map(repr, known)) or 'none'}"
                )
            both = [take for take in parked if take in wanted]
            if both:
                raise ValueError(
                    f"FBX takes {', '.join(map(repr, both))} cannot be both merged "
                    "and kept"
                )
            chosen = [take for take in model["takes"] if take["name"] in wanted]
            if not chosen:
                return report
            for i, take in enumerate(chosen[1:], 1):
                reason = FbxFile._first_conflict(
                    take, chosen[:i], model["labels"], tolerance, fps
                )
                if reason is not None:
                    raise ValueError(
                        f"FBX takes cannot merge: {reason} -- merge only takes "
                        "that agree (FbxFile.take_layout()['live'])"
                    )
            kept = next((t for t in chosen if t["name"] == current), chosen[0])
            final = name or kept["name"]
            if final in parked:
                raise ValueError(
                    f"FBX merged take name {final!r} is a kept take's; pass another "
                    "name"
                )

            def owned(take: Mapping[str, Any]) -> set:
                """The animation objects *take* reaches: layers, nodes, curves."""
                found = set(take["layers"]) | set(take["nodes"].values())
                for channel in take["channels"].values():
                    found.update((channel["node"], channel["id"]))
                return found

            held = [t for t in model["takes"] if t["name"] in parked]
            if held:
                # A kept take sharing an object with a merged one would be
                # rewritten by the merge (a curve's keys, a node's components).
                merging = set().union(*(owned(t) for t in chosen))
                for take in held:
                    if owned(take) & merging:
                        raise ValueError(
                            f"FBX take {take['name']!r} shares animation objects "
                            "with a merged take; it cannot be kept beside the merge"
                        )

            records: Dict[int, _Record] = {}
            for record in objects.children:
                head = self._fm._scalars(record)
                if head and isinstance(head[0], int):
                    records[head[0]] = record
            components: Dict[int, Dict[str, int]] = {}
            for take in model["takes"]:
                for key, channel in take["channels"].items():
                    components.setdefault(channel["node"], {}).setdefault(
                        key[2], channel["id"]
                    )
            layers = list(kept["layers"])
            nodes = dict(kept["nodes"])

            def wire(child: int, parent: int, prop: Optional[str] = None) -> None:
                connections.children.append(
                    self._fm._connection(child, parent, prop, hlen)
                )
                report["rewired"] += 1

            order: Dict[Tuple[Any, ...], None] = {}
            for take in chosen:
                order.update(dict.fromkeys(take["channels"]))
            first = last = None
            for key in order:
                target, prop, component, index = key
                sources = [take for take in chosen if key in take["channels"]]
                while len(layers) <= index:  # a layer the kept take lacks
                    donor = next(t for t in chosen if len(t["layers"]) > len(layers))
                    layer = donor["layers"][len(layers)]
                    wire(layer, kept["stack"])
                    layers.append(layer)
                    for (t, p, i), node in donor["nodes"].items():
                        if i == len(layers) - 1:
                            nodes.setdefault((t, p, i), node)
                node = nodes.get((target, prop, index))
                if node is None:  # a property the kept take does not animate
                    node = sources[0]["channels"][key]["node"]
                    wire(node, layers[index])
                    nodes[(target, prop, index)] = node
                curve_id = components.setdefault(node, {}).get(component)
                if curve_id is None:  # a component the kept node lacks
                    donor = sources[0]["channels"][key]
                    curve_id = donor["id"]
                    wire(curve_id, node, component)
                    components[node][component] = curve_id
                    self._declare_component(
                        records[node], records.get(donor["node"]), component, hlen
                    )
                curves = [take["channels"][key]["curve"] for take in sources]
                times, values, *runs, seams = FbxFile._union_curves(curves)
                report["channels"] += 1
                report["keys"] += len(times)
                report["seams"] += seams
                if times:
                    first = times[0] if first is None else min(first, times[0])
                    last = times[-1] if last is None else max(last, times[-1])
                stored = next(
                    (
                        t["channels"][key]["curve"]
                        for t in sources
                        if t["channels"][key]["id"] == curve_id
                    ),
                    None,
                )
                unchanged = stored is not None and (
                    stored.times,
                    stored.values,
                    stored.flags,
                    stored.data,
                    [
                        b - a
                        for a, b in zip(stored.starts, stored.starts[1:] + [len(times)])
                    ],
                ) == (times, values, *runs)
                if not unchanged:
                    self._fm._write_curve(records[curve_id], times, values, *runs, hlen)

            # The union's span: every merged stack's declared times, every key.
            span = [
                t for take in chosen for t in self._stack_times(records[take["stack"]])
            ]
            span += [t for t in (first, last) if t is not None]
            if span:
                lo, hi = min(span), max(span)
                self._set_times(
                    records[kept["stack"]],
                    {
                        b"LocalStart": lo,
                        b"LocalStop": hi,
                        b"ReferenceStart": lo,
                        b"ReferenceStop": hi,
                    },
                    hlen,
                )

            # A merged take's sounds play on in the kept one, at the times
            # they state on the file's one timeline.
            audio = {uid for uid, r in records.items() if r.name == b"AudioLayer"}
            merged = {take["stack"] for take in chosen if take is not kept}
            for link in [self._fm._scalars(row) for row in connections.children]:
                if len(link) >= 3 and link[1] in audio and link[2] in merged:
                    wire(link[1], kept["stack"])

            stacks = {
                take["stack"]: take["name"]
                for take in model["takes"]
                if take is not kept and take["name"] not in parked
            }
            dropped = self._drop_stacks(sections, stacks) if stacks else {}
            self._rename_take(
                sections, records[kept["stack"]], kept["name"], final, span, hlen
            )
            for layer in kept["layers"]:  # a layer named after its take (Blender)
                if layer in records:
                    self._fm._rename_object(
                        records[layer], kept["name"], final, b"AnimLayer"
                    )

            report.update(
                take=final,
                takes=[take["name"] for take in chosen],
                dropped=[
                    t["name"]
                    for t in model["takes"]
                    if t not in chosen and t["name"] not in parked
                ],
                objects=dropped.get("objects", {}),
                connections=dropped.get("connections", 0),
            )
            target = dst or src
            report["path"] = target
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return report

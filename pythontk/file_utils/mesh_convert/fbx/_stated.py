# !/usr/bin/python
# coding=utf-8
"""FBX's own forms written from a record or a statement: material rows, presence,
lights, LOD heights.

A part of :class:`~pythontk.file_utils.mesh_convert.fbx_media.FbxMedia`,
which documents each public call; the container itself is ``_codec``.
"""

from __future__ import annotations

import logging
import mmap
import struct
from typing import (
    Any,
    Collection,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from pythontk.core_utils.engines.scene_export._effect_keys import EffectKeys
from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.engines.scene_export.scene_records import NodeNames, SceneRecords
from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
from pythontk.file_utils.mesh_convert.fbx._codec import LOG_NAME, _Record, _TakeCurves

logger = logging.getLogger(LOG_NAME)


class _Stated:
    """FBX's own forms written from a record or a statement: material rows, presence,
    lights, LOD heights."""

    #: The legacy ``Properties70`` rows :meth:`state_materials` writes, each
    #: with the type, label and flags Maya's FBX writer declares it under.
    LEGACY_MATERIAL_ROWS: Dict[str, Tuple[str, str, str]] = {
        "DiffuseColor": ("Color", "", "A"),
        "DiffuseFactor": ("Number", "", "A"),
        "EmissiveColor": ("Color", "", "A"),
        "EmissiveFactor": ("Number", "", "A"),
        "TransparentColor": ("Color", "", "A"),
        "TransparencyFactor": ("Number", "", "A"),
        "Opacity": ("double", "Number", ""),
        # The writer's computed products: set where it wrote them, never added.
        "Diffuse": ("Vector3D", "Vector", ""),
        "Emissive": ("Vector3D", "Vector", ""),
    }
    _COMPUTED_MATERIAL_ROWS = frozenset({"Diffuse", "Emissive"})

    #: The row types an FBX stores as an integer.
    _INTEGER_ROW_TYPES = frozenset({"enum", "bool", "int"})

    #: The ``Properties70`` rows :meth:`state_lights` writes, each with the
    #: type, label and flags the FBX SDK declares it under.
    LIGHT_ROWS: Dict[str, Tuple[str, str, str]] = {
        "LightType": ("enum", "", ""),
        "Color": ("Color", "", "A"),
        "Intensity": ("Number", "", "A"),
        "DecayType": ("enum", "", ""),
        "InnerAngle": ("Number", "", "A"),
        "OuterAngle": ("Number", "", "A"),
        "CastShadows": ("bool", "", ""),
    }

    def __init__(self, fm):
        self._fm = fm

    def _model_paths(self, roots: Iterable[_Record]) -> Tuple[List[int], List[str]]:
        """Every Model's id and its path from the root (``"|grp|a:Box"``), in
        file order: what a record's target is joined to
        (``SceneRecords.TRANSPORT.join``)."""
        roots = list(roots)
        names: Dict[int, str] = {}
        for name, record in self._fm._models(roots):
            head = self._fm._scalars(record)
            if head and isinstance(head[0], int):
                names[head[0]] = name or ""
        above: Dict[int, int] = {}
        for root in roots:
            if root.name != b"Connections":
                continue
            for row in map(self._fm._scalars, root.children):
                if (
                    len(row) >= 3
                    and row[0] == b"OO"
                    and row[1] in names
                    and row[2] in names
                ):
                    above[row[1]] = row[2]

        def path(uid: int) -> str:
            steps, seen = [], set()
            while uid in names and uid not in seen:  # cycle-safe
                seen.add(uid)
                steps.append(names[uid])
                uid = above.get(uid, 0)
            return "|" + "|".join(reversed(steps))

        return list(names), [path(uid) for uid in names]

    @staticmethod
    def legacy_material_values(
        entry: Mapping[str, Any], record: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Tuple[float, ...]]:
        """What :meth:`FbxMedia.legacy_material_values` documents."""
        pbr = entry.get("pbrMetallicRoughness") or {}
        base = MaterialFamilies.as_floats(pbr.get("baseColorFactor"), 4, 1.0)
        glow = MaterialFamilies.emission(entry)
        files = MaterialFamilies.material_files(record, entry)

        def color(rgb, mapped):
            if mapped:
                return (1.0, 1.0, 1.0), sum(rgb) / 3.0
            return tuple(rgb), 1.0

        diffuse, diffuse_factor = color(base[:3], files.get("baseColorTexture"))
        emissive, emissive_factor = color(glow, files.get("emissiveTexture"))
        alpha = min(1.0, max(0.0, base[3]))
        clear = 1.0 - alpha
        return {
            "DiffuseColor": diffuse,
            "DiffuseFactor": (diffuse_factor,),
            "Diffuse": tuple(c * diffuse_factor for c in diffuse),
            "EmissiveColor": emissive,
            "EmissiveFactor": (emissive_factor,),
            "Emissive": tuple(c * emissive_factor for c in emissive),
            "TransparentColor": (1.0 if clear else 0.0,) * 3,
            "TransparencyFactor": (clear,),
            "Opacity": (alpha,),
        }

    def state_materials(self, src: str, dst: Optional[str] = None) -> Dict[str, Any]:
        """What :meth:`FbxMedia.state_materials` documents."""
        key = SceneRecords.MATERIALS.key
        stated: List[str] = []
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            record = self._fm.reader_records(
                self._fm._carrier_channels(roots, (key,))
            ).get(key)
            record, refusal = SceneRecords.accepted(SceneRecords.MATERIALS, record)
            if refusal:
                # Another version (the flat version 1): a reader refuses it.
                logger.warning("FBX materials not stated: %s", refusal)
                return {"materials": stated}
            entries: Dict[str, Mapping[str, Any]] = {}
            for entry in (record or {}).get("materials") or ():
                if isinstance(entry, Mapping) and isinstance(entry.get("name"), str):
                    entries.setdefault(entry["name"], entry)
            if not entries:
                return {"materials": stated}
            hlen = self._fm._header_fmt(version >= 7500)[1]
            materials: Dict[str, List[Any]] = {}
            for root in roots:
                if root.name != b"Objects":
                    continue
                for material in root.children:
                    if material.name != b"Material":
                        continue
                    head = self._fm._scalars(material)
                    name = FbxFile.display_name(head[1]) if len(head) > 1 else None
                    if name:
                        materials.setdefault(name, []).append(material)
            for name, entry in self._material_entries(entries, materials).items():
                for material in materials[name]:
                    self._set_material_rows(
                        material, self._fm.legacy_material_values(entry, record), hlen
                    )
                stated.append(name)
            if not stated:
                return {"materials": stated}
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return {"materials": stated}

    @staticmethod
    def _material_entries(
        entries: Mapping[str, Mapping[str, Any]], materials: Mapping[str, Any]
    ) -> Dict[str, Mapping[str, Any]]:
        """Each of the file's *materials* (by name) the ``materials`` record
        *entries* (by name) state, by the format's one rule
        (:meth:`NodeNames.resolve`): an entry binds the materials of its name,
        else the one name its leaf matches. A tie is never guessed, each said
        in the log: a leaf several materials share binds none, and a material
        several entries bind alike (an exact name ranks over a leaf) takes
        none."""
        names = {name: [name] for name in materials}
        leaf_index: Dict[str, List[str]] = {}
        for name in materials:
            leaf_index.setdefault(name.rsplit(":", 1)[-1], []).append(name)
        claims: Dict[str, Dict[str, List[str]]] = {}
        for entry_name in entries:
            found, status, leaves = NodeNames.resolve(entry_name, names, leaf_index)
            if status == "ambiguous":
                logger.warning(
                    "FBX materials: %s is stated on none of %s, which share its leaf.",
                    entry_name,
                    ", ".join(leaves),
                )
            for name in found or ():
                claims.setdefault(name, {}).setdefault(status, []).append(entry_name)
        joined: Dict[str, Mapping[str, Any]] = {}
        for name, ranked in claims.items():
            best = ranked.get("exact") or ranked.get("leaf") or []
            if len(best) == 1:
                joined[name] = entries[best[0]]
            elif best:
                logger.warning(
                    "FBX materials: %s takes none of %s, which name it alike.",
                    name,
                    ", ".join(best),
                )
        return {name: joined[name] for name in materials if name in joined}

    def state_presence(self, src: str, dst: Optional[str] = None) -> Dict[str, Any]:
        """What :meth:`FbxMedia.state_presence` documents."""
        from pythontk.file_utils.mesh_convert._visibility import _Visibility

        spec = SceneRecords.VISIBILITY
        stated: Dict[str, None] = {}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            record = self._fm.reader_records(
                self._fm._carrier_channels(roots, (spec.key,))
            ).get(spec.key)
            record, refusal = SceneRecords.accepted(spec, record)
            if refusal:
                logger.warning("FBX visibility not stated: %s", refusal)
                return {"models": []}
            curves = _Visibility.record_curves(record)
            if not any(
                channel in ("visibility", "opacity")
                for clip in curves.values()
                for _t, channel in clip
            ):
                return {"models": []}
            hlen = self._fm._header_fmt(version >= 7500)[1]
            takes = _TakeCurves(self._fm, roots, hlen)
            windows: Dict[str, Tuple[int, int]] = {}
            for name, uid in takes.stacks.items():
                times = self._fm._named_times(takes.records[uid])
                lo, hi = times.get(b"LocalStart", 0), times.get(b"LocalStop", 0)
                if hi > lo:
                    windows[name] = (lo, hi)
            _current, fps = self._fm._takes_settings(takes.sections)
            ids, paths = self._model_paths(roots)
            prop, component = "Visibility", "d|Visibility"
            runs: Dict[str, Dict[str, List[Tuple[float, int]]]] = {}
            for clip, channels in _Visibility.in_takes(curves, windows).items():
                for target in dict.fromkeys(
                    t for t, c in channels if c in ("visibility", "opacity")
                ):
                    stated_by = (
                        channels.get((target, "visibility")),
                        channels.get((target, "opacity")),
                    )
                    runs.setdefault(target, {})[clip] = EffectKeys.presence(*stated_by)
            for target, clips in runs.items():
                clips = {clip: r for clip, r in clips.items() if clip in windows}
                nodes, status = SceneRecords.TRANSPORT.join(target, paths)
                if not nodes:
                    if clips:
                        logger.warning(
                            "FBX visibility: %s's presence plays on no one object (%s).",
                            target,
                            status,
                        )
                    continue
                hidden = any(not on for r in clips.values() for _t, on in r)
                for index in nodes:
                    for clip, found in clips.items():
                        lo, hi = windows[clip]
                        curve = takes.find(clip, ids[index], prop, component)
                        if curve is None and not hidden:
                            continue
                        keys = self._switch_keys(found, lo, hi, fps)
                        if curve is not None and self._says_switch(curve, keys):
                            continue
                        if curve is None:
                            curve = takes.curve(
                                clip,
                                ids[index],
                                prop,
                                component,
                                prop,
                                {component: 1.0},
                            )
                        self._fm._write_curve(
                            curve,
                            [t for t, _v in keys],
                            [v for _t, v in keys],
                            [FbxFile._CONSTANT],
                            [(0.0, 0.0, 0.0, 0.0)],
                            [len(keys)],
                            hlen,
                        )
                        stated[paths[index].rsplit("|", 1)[-1]] = None
            if not stated:
                return {"models": []}
            takes.close()
            target_path = dst or src
            part = self._fm._write_part(target_path, version, roots, footer_id, magic)
        self._fm._promote(part, target_path)
        return {"models": list(stated)}

    @staticmethod
    def _switch_keys(
        runs: Sequence[Tuple[float, int]], lo: int, hi: int, fps: float
    ) -> List[Tuple[int, float]]:
        """*runs* (seconds from a take's start) as stepped ``(ticks, 0|1)`` keys
        over ``lo..hi``, a key at each end. A record's seconds are rounded: a
        time within a thousandth of a frame is that frame, to the tick."""
        rate = FbxFile.TICKS_PER_SECOND
        keys: Dict[int, float] = {}
        for seconds, on in runs:
            frames = seconds * fps
            whole = round(frames)
            at = (
                round(whole * rate / fps)
                if abs(frames - whole) < 1e-3
                else round(seconds * rate)
            )
            keys[min(max(lo + at, lo), hi)] = float(on)
        keys.setdefault(hi, keys[max(keys)])
        return sorted(keys.items())

    def _says_switch(self, curve: _Record, keys: Sequence[Tuple[int, float]]) -> bool:
        """Whether *curve* already is the stepped *keys*."""
        wanted = (b"KeyTime", b"KeyValueFloat", b"KeyAttrFlags")
        arrays = {
            c.name: self._fm._decoded(c)[0] for c in curve.children if c.name in wanted
        }
        times, values, flags = (list(arrays.get(name) or ()) for name in wanted)
        held = FbxFile._INTERPOLATION | FbxFile._CONSTANT_NEXT
        return list(zip(times, values)) == list(keys) and {f & held for f in flags} == {
            FbxFile._CONSTANT
        }

    def _set_material_rows(
        self, material: _Record, values: Mapping[str, Tuple[float, ...]], hlen: int
    ) -> None:
        """Set *values* on *material*'s ``Properties70`` rows, as their
        declared type (:attr:`LEGACY_MATERIAL_ROWS`), adding the rows it lacks
        but the writer's computed products."""
        self._set_rows(
            material,
            values,
            self._fm.LEGACY_MATERIAL_ROWS,
            hlen,
            self._COMPUTED_MATERIAL_ROWS,
        )

    def _set_rows(
        self,
        record: _Record,
        values: Mapping[str, Any],
        declared: Mapping[str, Tuple[str, str, str]],
        hlen: int,
        computed: Collection[str] = (),
    ) -> None:
        """Set *values* (a number or several a row) on *record*'s
        ``Properties70`` rows, each as the type *declared* gives it
        (``{name: (type, label, flags)}``), adding the rows it lacks but
        those of *computed*."""
        block = self._fm._properties(record, hlen)
        s = self._fm._pack_string
        pending = {
            name.encode("utf-8"): tuple(v) if isinstance(v, (tuple, list)) else (v,)
            for name, v in values.items()
        }

        def packed(name: bytes, numbers: Sequence[Any]) -> List[bytes]:
            if declared[name.decode("utf-8")][0] in self._INTEGER_ROW_TYPES:
                return [self._fm._pack_int(int(n)) for n in numbers]
            return [b"D" + struct.pack("<d", float(n)) for n in numbers]

        for prop in block.children:
            head = self._fm._scalars(prop)
            if len(head) < 4 or head[0] not in pending:
                continue
            numbers = packed(head[0], pending.pop(head[0]))
            prop.replaced = b"".join(s(h) for h in head[:4]) + b"".join(numbers)
            prop.prop_count = 4 + len(numbers)
        for name, numbers in pending.items():
            label = name.decode("utf-8")
            if label in computed:
                continue
            kind, sub, flags = declared[label]
            block.children.append(
                self._fm._new_record(
                    b"P",
                    [s(name), s(kind.encode()), s(sub.encode()), s(flags.encode())]
                    + packed(name, numbers),
                    (),
                    hlen,
                )
            )

    def state_lights(
        self,
        src: str,
        lights: Mapping[str, Optional[Mapping[str, Any]]],
        dst: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """What :meth:`FbxMedia.state_lights` documents."""
        report: Dict[str, List[str]] = {
            "stated": [],
            "unstated": [],
            "ambiguous": [],
            "animated": [],
        }
        if not lights:
            return report
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            attributes: Dict[int, _Record] = {}
            for root in roots:
                if root.name != b"Objects":
                    continue
                for record in root.children:
                    head = (
                        self._fm._scalars(record)
                        if record.name == b"NodeAttribute"
                        else ()
                    )
                    if len(head) > 2 and head[2] == b"Light":
                        attributes[head[0]] = record
            if not attributes:
                return report
            holder: Dict[int, int] = {}
            animated: Set[int] = set()
            for root in roots:
                if root.name != b"Connections":
                    continue
                for row in map(self._fm._scalars, root.children):
                    if len(row) >= 3 and row[0] == b"OO" and row[1] in attributes:
                        holder[row[2]] = row[1]
                    elif (
                        len(row) >= 4
                        and row[0] == b"OP"
                        and row[2] in attributes
                        and isinstance(row[3], bytes)
                        and row[3].decode("utf-8", "replace") in self._fm.LIGHT_ROWS
                    ):
                        animated.add(row[2])
            # Each entry joins a Model by the format guide's name rule
            # (``NodeNames.TEXT``), as every reader binds a record's name
            # (``_Media.resolve_entries``): every Model a candidate, the exact
            # name first, else the leaf, namespace-blind, a tie broken by the
            # path's trailing names. A tie whose Models all hold one light (an
            # instance) is that light; any other binds none.
            from pythontk.file_utils.mesh_convert._media import _Media

            by_name: Dict[str, List[dict]] = {}
            lineage: Dict[int, Tuple[str, ...]] = {}
            held_at: Dict[str, Set[Optional[int]]] = {}
            for uid, model_path in zip(*self._model_paths(roots)):
                steps = tuple(model_path.split("|")[1:])
                node = {"uid": uid}
                by_name.setdefault(steps[-1], []).append(node)
                lineage[id(node)] = steps
                held_at.setdefault("/".join(steps), set()).add(holder.get(uid))
            leaves: Dict[str, List[str]] = {}
            for full in by_name:
                leaves.setdefault(full.rsplit(":", 1)[-1], []).append(full)
            paths = list(lights)
            hierarchies = [[step for step in path.split("|") if step] for path in paths]
            joined = _Media(None).resolve_entries(
                [{"name": h[-1] if h else "", "hierarchy": h} for h in hierarchies],
                by_name,
                leaves,
                lineage,
            )
            hlen = self._fm._header_fmt(version >= 7500)[1]
            for path, (nodes, status, tied) in zip(paths, joined):
                rows = lights[path]
                if nodes:
                    found = {holder.get(node["uid"]) for node in nodes}
                elif status == "ambiguous":
                    found = set().union(*(held_at.get(at, {None}) for at in tied))
                    if len(found) > 1 or None in found:  # a tie is never guessed
                        report["ambiguous"].append(path)
                        continue
                else:
                    continue
                if None in found:  # a Model that holds no light
                    continue
                (attribute,) = found
                if rows is None:
                    report["unstated"].append(path)
                elif attribute in animated:
                    report["animated"].append(path)
                else:
                    self._set_rows(
                        attributes[attribute],
                        {
                            name: value
                            for name, value in rows.items()
                            if name in self._fm.LIGHT_ROWS
                        },
                        self._fm.LIGHT_ROWS,
                        hlen,
                    )
                    report["stated"].append(path)
            if not report["stated"]:
                return report
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return report

    @staticmethod
    def lod_heights(fbx: Any) -> Dict[str, List[float]]:
        """What :meth:`FbxMedia.lod_heights` documents."""
        from pythontk.file_utils.lod_chain import LodChain

        if not isinstance(fbx, FbxFile):
            fbx = FbxFile.load(fbx)
        attributes: Dict[int, List[float]] = {}
        names: Dict[int, str] = {}
        for record in fbx.iter_objects():
            props = record.get("props") or []
            if not props or not isinstance(props[0], int):
                continue
            if record["name"] == "Model":
                names[props[0]] = fbx.object_name(record) or ""
                continue
            kind = props[2] if len(props) > 2 else b""
            if record["name"] != "NodeAttribute" or kind not in (
                b"LodGroup",
                "LodGroup",
            ):
                continue
            percent, thresholds = False, {}
            for child in record.get("children") or []:
                if child["name"] != "Properties70":
                    continue
                for entry in child.get("children") or []:
                    values = entry.get("props") or []
                    key = (
                        values[0].decode("latin-1")
                        if isinstance(values[0], bytes)
                        else str(values[0])
                    )
                    if key == "ThresholdsUsedAsPercentage" and len(values) > 4:
                        percent = bool(values[4])
                    elif key.startswith("Thresholds|Level") and len(values) > 4:
                        try:
                            thresholds[int(key.rsplit("Level", 1)[-1])] = float(
                                values[4]
                            )
                        except ValueError:
                            continue
            if percent and thresholds:
                attributes[props[0]] = LodChain.from_fbx_thresholds(
                    [thresholds[i] for i in sorted(thresholds)]
                )
        heights: Dict[str, List[float]] = {}
        for _kind, child, parent, *_rest in fbx.connections():
            if child in attributes and parent in names:
                heights[names[parent]] = attributes[child]
        return heights

    @staticmethod
    def lod_group_rows(heights: Sequence[float]) -> List[Tuple[Any, ...]]:
        """What :meth:`FbxMedia.lod_group_rows` documents."""
        from pythontk.file_utils.lod_chain import LodChain

        thresholds = LodChain.to_fbx_thresholds(heights)
        rows: List[Tuple[Any, ...]] = [
            ("ThresholdsUsedAsPercentage", "bool", "", "", 1),
            ("WorldSpace", "bool", "", "", 1),
        ]
        rows += [
            (f"Thresholds|Level{i}", "Distance", "", "", float(t), "cm")
            for i, t in enumerate(thresholds)
        ]
        rows += [
            (f"DisplayLevels|Level{i}", "enum", "", "", 0)
            for i in range(len(thresholds))
        ]
        return rows

    def set_lod_thresholds(
        self,
        src: str,
        heights: Mapping[str, Sequence[float]],
        dst: Optional[str] = None,
    ) -> List[str]:
        """What :meth:`FbxMedia.set_lod_thresholds` documents."""
        from pythontk.file_utils.lod_chain import LodChain

        for wanted in heights.values():
            if len(wanted) >= 2:
                LodChain.check_heights(wanted)
        stated: List[str] = []
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            hlen = self._fm._header_fmt(version >= 7500)[1]
            names: Dict[int, str] = {}
            attributes: Dict[int, _Record] = {}
            for root in roots:
                if root.name != b"Objects":
                    continue
                for record in root.children:
                    head = self._fm._scalars(record)
                    if record.name == b"Model" and len(head) > 1:
                        names[head[0]] = FbxFile.display_name(head[1]) or ""
                    elif (
                        record.name == b"NodeAttribute"
                        and len(head) > 2
                        and head[2] == b"LodGroup"
                    ):
                        attributes[head[0]] = record
            s, d = (
                self._fm._pack_string,
                (lambda value: b"D" + struct.pack("<d", float(value))),
            )
            for root in roots:
                if root.name != b"Connections":
                    continue
                for connection in root.children:
                    row = self._fm._scalars(connection)
                    if (
                        len(row) < 3
                        or row[0] != b"OO"
                        or row[1] not in attributes
                        or row[2] not in names
                    ):
                        continue
                    name = names[row[2]]
                    wanted = heights.get(name)
                    if not wanted or len(wanted) < 2:
                        continue
                    block = self._fm._properties(attributes[row[1]], hlen)
                    if any(
                        bytes((self._fm._scalars(p) or [b""])[0] or b"").startswith(
                            b"Thresholds|"
                        )
                        for p in block.children
                    ):
                        continue
                    rows = [
                        [
                            s(v.encode())
                            if isinstance(v, str)
                            else d(v)
                            if isinstance(v, float)
                            else self._fm._pack_int(v)
                            for v in row
                        ]
                        for row in self._fm.lod_group_rows(wanted)
                    ]
                    block.children.extend(
                        self._fm._new_record(b"P", props, (), hlen) for props in rows
                    )
                    stated.append(name)
            if not stated:
                return stated
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return stated

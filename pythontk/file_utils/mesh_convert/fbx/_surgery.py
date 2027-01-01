# !/usr/bin/python
# coding=utf-8
"""What a delivery removes or repairs in an FBX's scene: pivots, normals,
materials, light names, apparatus, machine paths.

A part of :class:`~pythontk.file_utils.mesh_convert.fbx_media.FbxMedia`,
which documents each public call; the container itself is ``_codec``.
"""

from __future__ import annotations

import mmap
import re
import struct
from typing import (
    AbstractSet,
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Tuple,
)

from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.file_dependencies import FileDependencies
from pythontk.file_utils.mesh_convert.fbx_file import FBX_MAGIC, FbxFile
from pythontk.file_utils.mesh_convert.fbx._codec import _Record, _TakeCurves


class _Surgery:
    """What a delivery removes or repairs in an FBX's scene: pivots, normals, materials,
    light names, apparatus, machine paths."""

    #: The Model properties an importer moves a mesh by: an engine's (the FBX
    #: SDK's pivot reset) brings each node's pivots to its origin THROUGH its
    #: mesh, so every instance of one geometry must agree on them. The
    #: offsets (``RotationOffset``, ``ScalingOffset``) are translations the
    #: node keeps -- measured, instances that differ only in those land right.
    GEOMETRY_PIVOTS: Tuple[bytes, ...] = (
        b"RotationPivot",
        b"ScalingPivot",
        b"GeometricTranslation",
        b"GeometricRotation",
        b"GeometricScaling",
    )
    _PIVOT_DEFAULTS = {b"GeometricScaling": (1.0, 1.0, 1.0)}

    #: Material slots that hold the host's own lighting, not the asset's:
    #: Maya's StingrayPBS wires Autodesk's environment cubes and BRDF table
    #: into every material. No engine samples them -- each lights its scene
    #: its own way.
    HOST_LIGHTING_SLOTS: Tuple[bytes, ...] = (
        b"Maya|TEX_global_diffuse_cube",
        b"Maya|TEX_global_specular_cube",
        b"Maya|TEX_brdf_lut",
    )

    #: The per-corner vector layers a mesh carries, by the array holding them.
    _VECTOR_LAYERS = {
        b"LayerElementNormal": b"Normals",
        b"LayerElementBinormal": b"Binormals",
        b"LayerElementTangent": b"Tangents",
    }

    #: The objects a material is made of beside its textures: a hardware
    #: shader's binding to its effect (what a DCC writes for a shader of its own).
    SHADER_OBJECTS = (b"Implementation", b"BindingTable", b"BindingOperator")

    #: The fields naming a ``Video``'s file.
    _VIDEO_FIELDS = (b"Filename", b"RelativeFilename")

    #: The fields naming a ``Texture``'s file.
    _TEXTURE_FIELDS = (b"FileName", b"RelativeFilename")

    #: An ASCII FBX line opening a block (``Video: 101, "Video::wood", "Clip" {``),
    #: a ``C: "OO",child,parent`` connection, and a quoted value.
    _ASCII_OPEN = re.compile(r"^\s*([\w|]+):\s*(-?\d+)?")
    _ASCII_LINK = re.compile(r'^\s*C:\s*"OO"\s*,\s*(-?\d+)\s*,\s*(-?\d+)')
    _ASCII_QUOTED = re.compile(r'"([^"]*)"')

    #: Model classes that draw nothing and bind nothing by themselves -- a
    #: group or locator (``Null``), a joint (``LimbNode``, and the older
    #: ``Limb`` / ``Root``) and a curve (``Line`` is how Maya writes a NURBS
    #: curve). Only these may go: a mesh, a camera, a light -- or a class this
    #: writer does not know -- is content, and keeps every ancestor holding it.
    INERT_MODEL_CLASSES = (
        b"Null",
        b"LimbNode",
        b"Limb",
        b"Root",
        b"Line",
        b"NurbsCurve",
    )

    def __init__(self, fm):
        self._fm = fm

    def _pivot_set(self, model: _Record) -> Tuple[Tuple[float, ...], ...]:
        """*model*'s :attr:`GEOMETRY_PIVOTS`, each its default where it writes none."""
        found: Dict[bytes, Tuple[float, ...]] = {}
        for child in model.children:
            if child.name != b"Properties70":
                continue
            for prop in child.children:
                head = self._fm._scalars(prop)
                if head and head[0] in self._fm.GEOMETRY_PIVOTS:
                    found[head[0]] = tuple(
                        float(v) for v in self._fm._decoded(prop)[4:7]
                    )
        return tuple(
            found.get(key, self._PIVOT_DEFAULTS.get(key, (0.0, 0.0, 0.0)))
            for key in self._fm.GEOMETRY_PIVOTS
        )

    def split_pivot_instances(
        self, src: str, dst: Optional[str] = None, *, tolerance: float = 1e-3
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.split_pivot_instances` documents."""
        report: Dict[str, Any] = {"models": [], "geometries": 0, "deformed": []}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            connections = sections.get(b"Connections")
            if objects is None or connections is None:
                return report
            graph = self._fm._model_graph(objects, connections)
            kinds, models = graph["kinds"], graph["records"]
            geometries = {
                graph["id_of"][id(record)]: record
                for record in objects.children
                if record.name == b"Geometry" and id(record) in graph["id_of"]
            }
            users: Dict[int, List[int]] = {}
            driven = set()
            for child, parent in graph["links"]:
                if child in geometries and parent in models:
                    users.setdefault(child, []).append(parent)
                elif parent in geometries and kinds.get(child) == b"Deformer":
                    driven.add(parent)
            taken = self._fm._taken_ids(roots, objects)
            moves: Dict[Tuple[int, int], int] = {}  # (geometry, model) -> its copy
            after: Dict[int, List[_Record]] = {}  # source record -> its copies
            for gid, owners in users.items():
                sets: List[Tuple[Tuple[Tuple[float, ...], ...], List[int]]] = []
                for mid in owners:
                    pivots = self._pivot_set(models[mid])
                    for known, members in sets:
                        if all(
                            abs(a - b) <= tolerance
                            for mine, theirs in zip(pivots, known)
                            for a, b in zip(mine, theirs)
                        ):
                            members.append(mid)
                            break
                    else:
                        sets.append((pivots, [mid]))
                if len(sets) < 2:
                    continue
                source = geometries[gid]
                if gid in driven:
                    head = self._fm._scalars(source)
                    label = (
                        head[1] if len(head) > 1 and isinstance(head[1], bytes) else b""
                    )
                    report["deformed"].append(FbxFile.display_name(label) or str(gid))
                    continue
                raw = bytes(source.payload)
                start, end = self._fm._prop_span(raw, 0)
                for _pivots, members in sets[1:]:
                    oid = self._fm._media_id(f"pivot-split:{gid}:{members[0]}", taken)
                    taken.add(oid)
                    after.setdefault(id(source), []).append(
                        _Record(
                            source.name,
                            source.prop_count,
                            raw[:start] + self._fm._pack_long(oid) + raw[end:],
                            source.children,
                            source.tail,
                        )
                    )
                    for mid in members:
                        moves[(gid, mid)] = oid
                        report["models"].append(graph["names"][mid])
            report["deformed"].sort()
            if not moves:
                return report
            objects.children = [
                kept
                for record in objects.children
                for kept in (record, *after.get(id(record), ()))
            ]
            for record, row in graph["rows"]:
                if len(row) >= 3 and row[0] == b"OO" and (row[1], row[2]) in moves:
                    self._fm._replace_prop(
                        record, 1, self._fm._pack_long(moves[(row[1], row[2])])
                    )
            report["geometries"] = sum(len(copies) for copies in after.values())
            report["models"].sort()
            self._fm._shift_definitions(
                sections,
                {b"Geometry": report["geometries"]},
                self._fm._header_fmt(version >= 7500)[1],
            )
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return report

    def repair_null_normals(
        self, src: str, dst: Optional[str] = None
    ) -> Dict[str, int]:
        """What :meth:`FbxMedia.repair_null_normals` documents."""
        report: Dict[str, int] = {}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None:
                return report
            graph = self._fm._model_graph(objects, sections.get(b"Connections"))
            model_of: Dict[int, str] = {}
            for child, parent in graph["links"]:
                if parent in graph["names"]:
                    model_of.setdefault(child, graph["names"][parent])
            for record in objects.children:
                if record.name != b"Geometry":
                    continue
                filled = self._fill_null_vectors(record)
                if filled:
                    gid = graph["id_of"].get(id(record))
                    head = self._fm._scalars(record)
                    name = (
                        model_of.get(gid)
                        or (FbxFile.display_name(head[1]) if len(head) > 1 else "")
                        or f"Geometry {gid}"
                    )
                    report[name] = report.get(name, 0) + filled
            if not report:
                return report
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return report

    def _fill_null_vectors(self, geometry: _Record) -> int:
        """:meth:`repair_null_normals` for one ``Geometry``; how many it filled."""

        def text(record):
            value = self._fm._decoded(record)[0] if record is not None else b""
            return value.encode() if isinstance(value, str) else bytes(value or b"")

        parts = {child.name: child for child in geometry.children}
        index = parts.get(b"PolygonVertexIndex")
        corners = (
            [i if i >= 0 else ~i for i in self._fm._decoded(index)[0]]
            if index is not None
            else []
        )
        filled = 0
        for layer in geometry.children:
            array_name = self._VECTOR_LAYERS.get(layer.name)
            if array_name is None:
                continue
            fields = {child.name: child for child in layer.children}
            array = fields.get(array_name)
            if array is None:
                continue
            values = list(self._fm._decoded(array)[0])
            vectors = [
                values[i : i + 3] for i in range(0, len(values) - len(values) % 3, 3)
            ]
            nulls = [k for k, vector in enumerate(vectors) if not any(vector)]
            if not nulls:
                continue
            # The vertex each vector belongs to, where the layer says: another
            # corner on that vertex lends its vector.
            owner = None
            mapping = text(fields.get(b"MappingInformationType"))
            if (
                mapping == b"ByPolygonVertex"
                and text(fields.get(b"ReferenceInformationType")) == b"Direct"
                and len(vectors) == len(corners)
            ):
                owner = corners
            donors: Dict[int, List[float]] = {}
            if owner is not None:
                for k, vector in enumerate(vectors):
                    if any(vector):
                        donors.setdefault(owner[k], vector)
            for k in nulls:
                vectors[k] = donors.get(owner[k]) if owner is not None else None
                vectors[k] = vectors[k] or [0.0, 0.0, 1.0]
            flat = [c for vector in vectors for c in vector] + values[
                len(vectors) * 3 :
            ]
            code = bytes(array.payload)[:1].decode("ascii")
            self._fm._replace_prop(array, 0, self._fm._pack_array(code, flat))
            filled += len(nulls)
        return filled

    def _sole_media(
        self, roots: List[_Record], graph: Mapping[str, Any], textures: set
    ) -> Tuple[set, List[str]]:
        """The ``Video`` objects only *textures* sample, and the file names of
        those holding bytes (sorted): what leaves with them.

        The SDK embeds a file's bytes once, in the first ``Video`` naming it: a
        file a kept ``Video`` names (another texture's) or a record names (a
        probe plugged into a slot) may ride here alone, so its ``Video`` stays,
        wired to nothing.
        """
        owners = graph["owners"]
        videos = {
            graph["id_of"][id(record)]: record
            for root in roots
            if root.name == b"Objects"
            for record in root.children
            if record.name == b"Video" and id(record) in graph["id_of"]
        }
        sole = {oid for oid in videos if owners.get(oid) and owners[oid] <= textures}
        fold = SceneRecords.GLB_MEDIA.fold  # as a reader joins a file's name
        held = {fold(name) for name in self._fm._embedded._dependency_names(roots)}
        held |= {
            fold(self._fm._video_name(record))
            for oid, record in videos.items()
            if oid not in sole
        }
        held.discard("")
        media = {
            oid
            for oid in sole
            if fold(self._fm._video_name(videos[oid])) not in held
        }
        going = {id(child) for oid in media for child in videos[oid].children}
        names = sorted(
            name
            for name, content in self._fm._embedded._video_records(roots)
            if id(content) in going
        )
        return media, names

    def drop_host_lighting_media(
        self, src: str, dst: Optional[str] = None
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.drop_host_lighting_media` documents."""
        report: Dict[str, Any] = {"textures": 0, "media": []}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            connections = sections.get(b"Connections")
            if objects is None or connections is None:
                return report
            graph = self._fm._model_graph(objects, connections)
            kinds = graph["kinds"]
            slots: Dict[int, List[Optional[bytes]]] = {}
            for _record, row in graph["rows"]:
                if len(row) >= 3 and kinds.get(row[1]) == b"Texture":
                    slot = row[3] if row[0] == b"OP" and len(row) > 3 else None
                    slots.setdefault(row[1], []).append(slot)
            doomed = {
                texture
                for texture, used in slots.items()
                if all(slot in self._fm.HOST_LIGHTING_SLOTS for slot in used)
            }
            if not doomed:
                return report
            media, report["media"] = self._sole_media(roots, graph, doomed)
            counts = self._fm._remove_objects(
                sections,
                graph,
                doomed | media,
                self._fm._header_fmt(version >= 7500)[1],
            )
            report["textures"] = counts.get(b"Texture", 0)
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return report

    def drop_materials(self, src: str, dst: Optional[str] = None) -> Dict[str, Any]:
        """What :meth:`FbxMedia.drop_materials` documents."""
        report: Dict[str, Any] = {"materials": 0, "textures": 0, "media": []}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None:
                return report
            graph = self._fm._model_graph(objects, sections.get(b"Connections"))
            kinds, owners = graph["kinds"], graph["owners"]
            layers = (b"Texture", b"LayeredTexture")
            shading = {oid for oid, kind in kinds.items() if kind == b"Material"}
            shading |= {
                oid for oid, kind in kinds.items() if kind in self._fm.SHADER_OBJECTS
            }
            # A texture sits under its material, or under a layered one that does.
            grew = True
            while grew:
                grew = False
                for oid, kind in kinds.items():
                    if (
                        kind in layers
                        and oid not in shading
                        and owners.get(oid, set()) <= shading
                    ):
                        shading.add(oid)
                        grew = True
            indices = sum(
                self._drop_layer_element(record, b"LayerElementMaterial")
                for record in objects.children
                if record.name == b"Geometry"
            )
            stated = self._fm._records._drop_channel(roots, SceneRecords.MATERIALS.key)
            if not (shading or indices or stated):
                return report
            media, report["media"] = self._sole_media(
                roots, graph, {oid for oid in shading if kinds[oid] in layers}
            )
            counts = self._fm._remove_objects(
                sections,
                graph,
                self._fm._owned_closure(graph, shading) | media,
                self._fm._header_fmt(version >= 7500)[1],
            )
            report["materials"] = counts.get(b"Material", 0)
            report["textures"] = counts.get(b"Texture", 0)
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return report

    def rename_materials(
        self, src: str, names: Mapping[str, str], dst: Optional[str] = None
    ) -> int:
        """What :meth:`FbxMedia.rename_materials` documents."""
        renamed = 0
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            for record in (
                child
                for root in roots
                if root.name == b"Objects"
                for child in root.children
            ):
                if record.name != b"Material":
                    continue
                head = self._fm._scalars(record)
                old = FbxFile.display_name(head[1]) if len(head) > 1 else None
                if old in names and names[old] != old:
                    self._fm._rename_object(record, old, names[old], b"Material")
                    renamed += record.replaced is not None
            if not renamed:
                return 0
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return renamed

    #: A light attribute's head as a binary FBX spells it: the end of its
    #: display name, then its subclass. Two lights must be in a file for two
    #: to share a name, so a file holding fewer is never parsed.
    _LIGHT_HEAD = b"\x00\x01NodeAttributeS\x05\x00\x00\x00Light"

    def name_lights(self, src: str, dst: Optional[str] = None) -> int:
        """What :meth:`FbxMedia.name_lights` documents."""
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            if bytes(buf[: len(FBX_MAGIC)]) != FBX_MAGIC:
                raise ValueError("not a binary FBX")  # as the parse refuses one
            first = FileUtils.find_mapped(buf, self._LIGHT_HEAD)
            if first < 0 or FileUtils.find_mapped(buf, self._LIGHT_HEAD, first + 1) < 0:
                return 0
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {root.name: root.children for root in roots}
            heads = [
                (record, self._fm._scalars(record))
                for record in sections.get(b"Objects", ())
            ]
            lights = [
                (record, head)
                for record, head in heads
                if record.name == b"NodeAttribute"
                and len(head) >= 3
                and head[2] == b"Light"
            ]
            names = [FbxFile.display_name(head[1]) for _record, head in lights]
            shared = {name for name in names if names.count(name) > 1}
            if not shared:
                return 0
            models = {
                head[0]: FbxFile.display_name(head[1])
                for record, head in heads
                if record.name == b"Model" and len(head) >= 2
            }
            holder: Dict[int, str] = {}
            for row in (
                self._fm._scalars(link) for link in sections.get(b"Connections", ())
            ):
                if len(row) >= 3 and row[0] == b"OO" and row[2] in models:
                    holder.setdefault(row[1], models[row[2]])
            taken = set(names) - shared  # every shared name is given anew
            renamed = 0
            for (record, head), old in zip(lights, names):
                if old not in shared:
                    continue
                base = holder.get(head[0]) or old or "light"
                new, count = base, 1
                while new in taken:
                    count += 1
                    new = f"{base}{count}"
                taken.add(new)
                self._fm._rename_object(record, old, new, b"NodeAttribute")
                renamed += record.replaced is not None
            if not renamed:
                return 0
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return renamed

    def _show_hidden(self, src: str, dst: str) -> int:
        """Write *src* to *dst* with every Model's resting ``Visibility`` on.

        For a reader that takes nothing but the node of a Model that rests hidden, or
        of one under it: FBX2glTF reads no mesh, light, camera or user property there
        (v0.13.1). What no take shows, and all under it, is let go of what it draws,
        so it still arrives as a node alone.

        Parameters:
            src: The binary FBX to read.
            dst: Where to write.

        Returns:
            How many Models rested hidden. At none the file is not written.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        prop = "Visibility"
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            takes = _TakeCurves(self._fm, roots, self._fm._header_fmt(version >= 7500)[1])
            if not takes.writable:
                return 0
            connections = takes.sections[b"Connections"]
            graph = self._fm._model_graph(takes.sections[b"Objects"], connections)
            hidden = set()
            for uid, model in graph["records"].items():
                block = self._fm._find_properties(model)
                for row in block.children if block is not None else ():
                    if self._fm._scalars(row)[:1] != [prop.encode()] or all(map(FbxFile._shown, self._fm._decoded(row)[4:5])):
                        continue
                    raw = bytes(row.payload)
                    kind = raw[self._fm._prop_span(raw, 4)[0] :][:1]
                    shown = kind + struct.pack(FbxFile._SCALAR_PROPS[kind][0], 1)
                    self._fm._replace_prop(row, 4, shown)
                    hidden.add(uid)
            if not hidden:
                return 0
            played = {
                model
                for model, curve in takes.of(prop)
                for child in curve.children
                if child.name == b"KeyValueFloat" and any(map(FbxFile._shown, self._fm._decoded(child)[0]))
            }
            dark, below = set(), list(hidden - played)
            while below:
                uid = below.pop()
                if uid not in dark:
                    dark.add(uid)
                    below.extend(graph["children"].get(uid, ()))
            drawn = {
                uid
                for uid, kind in graph["kinds"].items()
                if kind in (b"Geometry", b"NodeAttribute")
                and graph["classes"].get(uid) not in self._fm.INERT_MODEL_CLASSES
            }
            connections.children = [
                record
                for record, row in graph["rows"]
                if len(row) < 3 or row[1] not in drawn or row[2] not in dark
            ]
            part = self._fm._write_part(dst, version, roots, footer_id, magic)
        self._fm._promote(part, dst)
        return len(hidden)

    def _drop_layer_element(self, geometry: _Record, kind: bytes) -> bool:
        """Remove *geometry*'s *kind* layer elements and its layers' entries
        naming them; whether it had any."""
        kept = [child for child in geometry.children if child.name != kind]
        if len(kept) == len(geometry.children):
            return False
        geometry.children = kept

        def names_it(entry: _Record) -> bool:
            return entry.name == b"LayerElement" and any(
                child.name == b"Type" and self._fm._scalars(child)[:1] == [kind]
                for child in entry.children
            )

        for layer in kept:
            if layer.name == b"Layer":
                layer.children = [
                    entry for entry in layer.children if not names_it(entry)
                ]
        return True

    def strip_machine_paths(
        self, src: str, dst: Optional[str] = None
    ) -> Dict[str, List[str]]:
        """What :meth:`FbxMedia.strip_machine_paths` documents."""
        report: Dict[str, Any] = {
            "document": set(),
            "media": set(),
            "kept": set(),
            "audio": set(),
        }
        target = dst or src
        if not FbxFile.is_fbx(src):
            with open(src, "rb") as fh:
                data = fh.read()
            text = data.decode("utf-8", "surrogateescape")
            if not text.lstrip("\ufeff").startswith("; FBX"):
                raise ValueError("not an FBX")
            stripped = self._strip_ascii(text, report)
            if stripped != text:
                encoded = stripped.encode("utf-8", "surrogateescape")

                def write(part: str) -> None:
                    with open(part, "wb") as out:
                        out.write(encoded)

                FileUtils.atomic_write(target, write)
            return {key: sorted(names) for key, names in report.items()}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            if not self._strip_records(roots, report):
                return {key: sorted(names) for key, names in report.items()}
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return {key: sorted(names) for key, names in report.items()}

    @staticmethod
    def _carried(
        files: Mapping[Any, str], content: Iterable[Any], names: Mapping[Any, str]
    ) -> Dict[Any, str]:
        """``{media id: bare file name}`` of the media whose file the FBX
        carries: its own ``Content``, or another ``Video``'s naming the same
        file (the SDK embeds a file's bytes once, in the first naming it).
        *files* tells which file each names (its source path); the name is
        the one a reader binds it by, the last segment of *names*' field (a
        Video's ``RelativeFilename``, an Audio's ``RelPath``), else of its
        source path where that field names none."""

        def key(text: str) -> str:
            return text.replace("\\", "/").casefold()

        content = set(content)
        held = {key(files[oid]) for oid in content if files.get(oid)}
        def name(oid: Any, text: str) -> str:
            return FileDependencies.file_name(
                names.get(oid, "")
            ) or FileDependencies.file_name(text)

        return {
            oid: name(oid, text)
            for oid, text in files.items()
            if name(oid, text) and (oid in content or key(text) in held)
        }

    def _strip_records(self, roots: List[_Record], report: Dict[str, set]) -> bool:
        """:meth:`strip_machine_paths` over a binary FBX's *roots*, in place;
        whether anything changed."""
        changed = False
        sections = {record.name: record for record in roots}
        header = sections.get(b"FBXHeaderExtension")
        for info in header.children if header is not None else ():
            if info.name != b"SceneInfo":
                continue
            for block in info.children:
                if block.name != b"Properties70":
                    continue
                for row in block.children:
                    head = self._fm._scalars(row)
                    value = head[4] if len(head) >= 5 else None
                    if isinstance(value, bytes) and FileUtils.is_absolute(
                        value.decode("utf-8", "replace")
                    ):
                        self._fm._replace_prop(row, 4, self._fm._pack_string(b""))
                        report["document"].add(head[0].decode("utf-8", "replace"))
                        changed = True
        objects = sections.get(b"Objects")
        records: Dict[bytes, Dict[int, _Record]] = {
            b"Video": {},
            b"Texture": {},
            b"Audio": {},
        }
        for record in objects.children if objects is not None else ():
            if record.name in records:
                head = self._fm._scalars(record)
                if head and isinstance(head[0], int):
                    records[record.name][head[0]] = record

        def text(record: _Record, index: int = 0) -> str:
            head = self._fm._scalars(record)
            value = head[index] if len(head) > index else None
            return value.decode("utf-8", "replace") if isinstance(value, bytes) else ""

        def fields(record: _Record, names, rows=()) -> List[Tuple[_Record, int]]:
            """``(record, property index)`` of each field naming a file."""
            found = [(child, 0) for child in record.children if child.name in names]
            for child in record.children:
                if child.name == b"Properties70":
                    found += [
                        (row, 4)
                        for row in child.children
                        if self._fm._scalars(row)[:1]
                        and self._fm._scalars(row)[0] in rows
                    ]
            return found

        videos = records[b"Video"]
        files = {
            oid: next((text(c) for c in video.children if c.name == b"Filename"), "")
            for oid, video in videos.items()
        }
        content = [
            oid
            for oid, video in videos.items()
            if any(
                child.name == b"Content"
                and bytes(child.payload[:1]) == b"R"
                and struct.unpack_from("<I", bytes(child.payload), 1)[0] > 0
                for child in video.children
                if len(child.payload) >= 5
            )
        ]
        carried = self._carried(
            files, content, {oid: self._fm._video_name(v) for oid, v in videos.items()}
        )

        def rename(found, name: str) -> bool:
            renamed = False
            for record, index in found:
                value = text(record, index)
                if value and value != name:
                    self._fm._replace_prop(
                        record, index, self._fm._pack_string(name.encode("utf-8"))
                    )
                    renamed = True
            return renamed

        for oid, video in videos.items():
            found = fields(video, self._VIDEO_FIELDS, self._fm._VIDEO_ROWS)
            if oid in carried:
                if rename(found, carried[oid]):
                    report["media"].add(carried[oid])
                    changed = True
            elif any(FileUtils.is_absolute(text(record, index)) for record, index in found):
                report["kept"].add(FileDependencies.file_name(files[oid]))
        # A sound the file carries is named as its maps are; one it only names
        # is a timeline clip a reader finds beside the file, by its RelPath.
        clips = records[b"Audio"]
        paths = {oid: self._fm._audio_path(clip) for oid, clip in clips.items()}
        contents = {oid: self._fm._audio_content(clip) for oid, clip in clips.items()}
        inside = self._carried(
            paths,
            [
                oid
                for oid, c in contents.items()
                if c is not None and len(c.payload) > 5
            ],
            {oid: self._fm._audio_name(clip) for oid, clip in clips.items()},
        )
        for oid, clip in clips.items():
            rows = self._fm._audio_rows(clip)
            if oid in inside:
                if rename([(row, 4) for row in rows.values()], inside[oid]):
                    report["media"].add(inside[oid])
                    changed = True
            elif b"Path" in rows and FileUtils.is_absolute(text(rows[b"Path"], 4)):
                report["audio"].add(FileDependencies.file_name(text(rows[b"Path"], 4)))
                self._fm._replace_prop(rows[b"Path"], 4, self._fm._pack_string(b""))
                changed = True
        connections = sections.get(b"Connections")
        for row in connections.children if connections is not None else ():
            link = self._fm._scalars(row)
            if len(link) >= 3 and link[0] == b"OO" and link[1] in carried:
                texture = records[b"Texture"].get(link[2])
                if texture is not None and rename(
                    fields(texture, self._TEXTURE_FIELDS), carried[link[1]]
                ):
                    report["media"].add(carried[link[1]])
                    changed = True
        return changed

    def _strip_ascii(self, text: str, report: Dict[str, set]) -> str:
        """:meth:`strip_machine_paths` over an ASCII FBX's *text*."""
        lines = text.splitlines(keepends=True)

        def quoted(index: int) -> List[Any]:
            return list(self._ASCII_QUOTED.finditer(lines[index]))

        def put(index: int, nth: int, value: str) -> None:
            match = quoted(index)[nth]
            line = lines[index]
            lines[index] = line[: match.start(1)] + value + line[match.end(1) :]

        stack: List[str] = []
        objects: Dict[str, Dict[int, Dict[str, Any]]] = {
            "Video": {},
            "Texture": {},
            "Audio": {},
        }
        current: Optional[Dict[str, Any]] = None
        links: List[Tuple[int, int]] = []
        awaiting = None  # the object whose ``Content:`` value may be on the next line
        for index, line in enumerate(lines):
            body = line.rstrip("\r\n")
            bare = self._ASCII_QUOTED.sub('""', body).strip()
            head = self._ASCII_OPEN.match(body)
            field = head.group(1) if head else None
            if awaiting is not None:
                if bare.startswith('""') and any(m.group(1) for m in quoted(index)):
                    awaiting["content"] = True
                awaiting = None
            if bare.endswith("{"):
                if (
                    stack == ["Objects"]
                    and field in objects
                    and head.group(2) is not None
                ):
                    current = {"fields": [], "content": False, "file": "", "name": ""}
                    objects[field][int(head.group(2))] = current
                stack.append(field or "")
                continue
            if bare == "}":
                if stack:
                    stack.pop()
                if len(stack) < 2:
                    current = None
                continue
            if (
                stack[-3:] == ["FBXHeaderExtension", "SceneInfo", "Properties70"]
                and field == "P"
            ):
                values = quoted(index)
                if len(values) >= 5 and FileUtils.is_absolute(values[4].group(1)):
                    put(index, 4, "")
                    report["document"].add(values[0].group(1))
                continue
            link = self._ASCII_LINK.match(body)
            if link:
                links.append((int(link.group(1)), int(link.group(2))))
                continue
            if current is None or field is None:
                continue
            values = quoted(index)
            if field in ("Filename", "FileName", "RelativeFilename") and values:
                current["fields"].append((index, 0))
                if field in ("Filename", "FileName"):
                    current["file"] = values[0].group(1)
                else:  # the field a reader binds a Video's file by
                    current["name"] = values[0].group(1)
            elif (
                field == "P"
                and len(values) >= 5
                and values[0].group(1) in ("Path", "RelPath")
            ):
                current["fields"].append((index, 4))
                current["file"] = current["file"] or values[4].group(1)
                if values[0].group(1) == "RelPath":  # a reader binds a sound by it
                    current["name"] = values[4].group(1)
            elif field == "Content":
                if any(m.group(1) for m in values):
                    current["content"] = True
                else:
                    awaiting = current

        videos = objects["Video"]
        carried = self._carried(
            {oid: video["file"] for oid, video in videos.items()},
            [oid for oid, video in videos.items() if video["content"]],
            {oid: video["name"] for oid, video in videos.items()},
        )

        def rename(record: Dict[str, Any], name: str) -> bool:
            renamed = False
            for index, nth in record["fields"]:
                value = quoted(index)[nth].group(1)
                if value and value != name:
                    put(index, nth, name)
                    renamed = True
            return renamed

        for oid, video in videos.items():
            if oid in carried:
                if rename(video, carried[oid]):
                    report["media"].add(carried[oid])
            elif any(
                FileUtils.is_absolute(quoted(index)[nth].group(1))
                for index, nth in video["fields"]
            ):
                report["kept"].add(FileDependencies.file_name(video["file"]))
        for child, parent in links:
            texture = objects["Texture"].get(parent)
            if (
                child in carried
                and texture is not None
                and rename(texture, carried[child])
            ):
                report["media"].add(carried[child])
        clips = objects["Audio"]
        inside = self._carried(
            {oid: clip["file"] for oid, clip in clips.items()},
            [oid for oid, clip in clips.items() if clip["content"]],
            {oid: clip["name"] for oid, clip in clips.items()},
        )
        for oid, clip in clips.items():
            if oid in inside:
                if rename(clip, inside[oid]):
                    report["media"].add(inside[oid])
                continue
            for index, nth in clip["fields"]:  # a reader finds it by its RelPath
                values = quoted(index)
                if values[0].group(1) == "Path" and FileUtils.is_absolute(
                    values[nth].group(1)
                ):
                    report["audio"].add(
                        FileDependencies.file_name(values[nth].group(1))
                    )
                    put(index, nth, "")
        return "".join(lines)

    def drop_apparatus(
        self,
        src: str,
        dst: Optional[str] = None,
        *,
        section: Mapping[str, str],
        separator: str = "|",
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.drop_apparatus` documents."""
        from pythontk.core_utils.engines.rig_graph.rig_machinery import (
            RigMachinery,
        )

        report: Dict[str, Any] = {
            "models": 0,
            "kinds": {},
            "refused": [],
            "objects": {},
            "connections": 0,
        }
        if not section:
            return report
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
            graph = self._fm._model_graph(objects, connections)
            carried = self._fm._applied_channels(roots, [spec.key for spec in SceneRecords.deliverable()])
            bound = SceneRecords.bound_names({key: payload for key, (_prop, payload) in carried.items()})
            doomed, refused = RigMachinery.select(
                section,
                self._families(graph, section, separator),
                protected=self._load_bearing(graph, section, separator, bound),
                separator=separator,
            )
            names = graph["names"]
            children = graph["children"]
            skinned = self._skinned(graph)
            dropped = {oid for oid, name in names.items() if name in doomed}
            # A Model only goes with its whole subtree -- one that left a
            # survivor behind would re-root it at the scene origin -- and an
            # influence only with every Model its skin deforms, or that skin's
            # cluster would dangle. What stays re-checks its own parent on the
            # next pass.
            kept = set()
            while True:
                keep = {
                    oid
                    for oid in dropped
                    if any(child not in dropped for child in children.get(oid, ()))
                    or any(
                        not graph["owners"].get(g, set()) <= dropped
                        for g in skinned.get(oid, ())
                    )
                }
                if not keep:
                    break
                dropped -= keep
                kept |= keep
            report["refused"] = sorted(set(refused) | {names[oid] for oid in kept})
            if not dropped:
                return report

            removed = self._fm._owned_closure(graph, dropped)
            before = len(connections.children) if connections is not None else 0
            # A bind pose whose every member went describes nothing, and
            # Maya's importer, handed one, binds the skins that stayed at the
            # wrong pose: 6 of 7 production wire looms 97-327 cm off, exact
            # once the 7 emptied poses were gone.
            counts = self._fm._remove_objects(
                sections,
                graph,
                removed,
                self._fm._header_fmt(version >= 7500)[1],
                also=lambda record: (
                    record.name == b"Pose"
                    and self._fm._drop_pose_nodes(record, removed)
                ),
            )
            if connections is not None:
                report["connections"] = before - len(connections.children)

            report["models"] = len(dropped)
            report["kinds"] = RigMachinery.tally(
                {oid: doomed[names[oid]] for oid in dropped}
            )
            report["objects"] = {k.decode(): v for k, v in counts.items()}
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return report

    @staticmethod
    def _skinned(graph: Dict[str, Any]) -> Dict[int, List[int]]:
        """``{influence Model: [geometry its skins deform]}``.

        A skin binds through its sub-deformers: each ``Cluster`` is wired
        under its ``Skin``, the Skin under the geometry it deforms, and the
        influence Model under the Cluster.
        """
        kinds, classes, owners = graph["kinds"], graph["classes"], graph["owners"]
        skinned: Dict[int, List[int]] = {}
        for child, parent in graph["links"]:
            if child not in graph["names"] or classes.get(parent) != b"Cluster":
                continue
            for skin in owners.get(parent, ()):
                if kinds.get(skin) == b"Deformer":
                    skinned.setdefault(child, []).extend(owners.get(skin, ()))
        return skinned

    @staticmethod
    def _families(
        graph: Dict[str, Any], section: Mapping[str, str], separator: str
    ) -> Dict[str, List[str]]:
        """``{name: [that Model and its descendants' names]}`` for every Model
        *section* could name -- the ``subtrees`` :meth:`RigMachinery.select`
        judges. A name several Models share collects all their subtrees, so a
        refusal of one is a refusal of the name."""
        leaves = {str(path).rsplit(separator, 1)[-1] for path in section}
        names, children = graph["names"], graph["children"]
        families: Dict[str, List[str]] = {}
        for oid, name in names.items():
            if name not in leaves and name.rsplit(".", 1)[0] not in leaves:
                continue
            family = families.setdefault(name, [])
            stack = [oid]
            while stack:
                node = stack.pop()
                family.append(names[node])
                stack.extend(children.get(node, ()))
        return families

    def _load_bearing(
        self, graph: Dict[str, Any], section: Mapping[str, str], separator: str, bound: AbstractSet[str]
    ) -> set:
        """The Model names this file says must survive, whatever *section* says.

        Content (a Model class outside :attr:`INERT_MODEL_CLASSES`); every
        influence of a skin that stays -- one deforming content geometry, or a
        curve whose own Model is not being dropped (its sub-deformer would
        dangle); a carrier of in-band data (a scene-record channel), whose loss would silently cost the deliverable its
        records; a node such a record may mean by its name (*bound*: ``SceneRecords.bound_names``);
        and a Model wired to an object this writer does not own.
        """
        kinds, classes, names = graph["kinds"], graph["classes"], graph["names"]
        owners = graph["owners"]
        leaves = {str(path).rsplit(separator, 1)[-1] for path in section}
        channels = {spec.key.encode("utf-8") for spec in SceneRecords.all()}
        partners = set(self._fm.OWNED_OBJECTS) | {b"Model"}

        protected = set()
        for oid, name in names.items():
            if classes.get(oid, b"") not in self._fm.INERT_MODEL_CLASSES:
                protected.add(name)
            elif self._fm._user_properties(graph["records"][oid]) & channels:
                protected.add(name)
            elif name in bound or name.rsplit(":", 1)[-1] in bound:
                protected.add(name)
        for child, parent in graph["links"]:
            for mine, other in ((child, parent), (parent, child)):
                if mine in names and other and kinds.get(other) not in partners:
                    protected.add(names[mine])

        def survives(geometry: int) -> bool:
            if classes.get(geometry) not in self._fm.INERT_MODEL_CLASSES:
                return True  # a mesh (or anything but a curve) is content
            return any(
                names[model] not in leaves
                for model in owners.get(geometry, ())
                if model in names
            )

        for influence, geometry in self._skinned(graph).items():
            if any(survives(g) for g in geometry):
                protected.add(names[influence])
        return protected

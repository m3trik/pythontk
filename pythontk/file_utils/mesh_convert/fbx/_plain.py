# !/usr/bin/python
# coding=utf-8
"""An FBX less what its importers read each their own way: a node's place and motion.

A part of :class:`~pythontk.file_utils.mesh_convert.fbx_media.FbxMedia`,
which documents the public call; the container itself is ``_codec``.
"""

from __future__ import annotations

import mmap
import ntpath
import os
from typing import Any, Callable, Dict, List, Mapping, Optional

from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
from pythontk.file_utils.mesh_convert.fbx._codec import _Record


class _Plain:
    """The copy of a file an importer reads for its meshes, skins, materials and
    hierarchy alone, each node telling which of the file it is."""

    #: The custom property by which a node of the copy says its id in the file.
    NODE_ID = "fbx_node_id"

    #: What a skeleton at the scene's root is put under.
    ROOT_SKELETON = "Armature"

    #: A node's place, as FBX composes it: rows of its ``Properties70``.
    _PLACE = FbxFile.NODE_PROPERTIES - {"DefaultAttributeIndex", "NegativePercentShapeSupport"} | {
        "Lcl Translation",
        "Lcl Rotation",
        "Lcl Scaling",
    }

    def __init__(self, fm):
        self._fm = fm

    def plain_copy(
        self,
        src: str,
        dst: str,
        *,
        file_of: Optional[Callable[[str], str]] = None,
        properties: bool = True,
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.plain_copy` documents."""
        fm = self._fm
        place = {name.encode("utf-8") for name in self._PLACE}

        def kept(rows: List[_Record]) -> List[_Record]:
            """*rows* less a node's place, and less what no person gave it: the
            format's own settings an earlier importer made properties of."""
            stated = [(fm._scalars(row) + [b""] * 4)[:4] for row in rows]
            persons = {head[0] for head in stated if isinstance(head[3], bytes) and b"U" in head[3]}
            gone = {
                name.encode("utf-8")
                for name in FbxFile.own_properties(name.decode("utf-8", "replace") for name in persons)
            }
            return [
                row
                for row, head in zip(rows, stated)
                if head[0] not in place
                and not (head[0] in persons and (head[0] in gone or not properties))
            ]

        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = fm._load(buf)
            hlen = fm._header_fmt(version >= 7500)[1]
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None:
                raise ValueError(f"No objects in this FBX: {src}")
            fm._takes._drop_stacks(sections, fm._stacks(sections))
            graph = fm._model_graph(objects, sections.get(b"Connections"))
            for uid, record in graph["records"].items():
                block = fm._properties(record, hlen)
                block.children = kept(block.children)
                s = fm._pack_string
                block.children.append(
                    fm._new_record(
                        b"P",
                        [s(fm.NODE_ID.encode()), s(b"KString"), s(b""), s(b"U"), s(str(uid).encode())],
                        (),
                        hlen,
                    )
                )
            skeleton = self._house_root_joints(sections, graph, hlen)
            self._name_files(objects, os.path.abspath(src), file_of)
            part = fm._write_part(dst, version, roots, footer_id, magic)
        fm._promote(part, dst)
        return {"path": dst, "root_skeleton": skeleton}

    def _house_root_joints(
        self, sections: Mapping[bytes, _Record], graph: Mapping[str, Any], hlen: int
    ) -> Optional[int]:
        """Put the joints that stand at the scene's root under one group of
        their own; its id, or ``None`` where no joint stands there."""
        fm, connections = self._fm, sections.get(b"Connections")
        joints = {
            uid
            for uid in graph["names"]
            if graph["classes"].get(uid) in (b"LimbNode", b"Limb", b"Root") and uid not in graph["parent"]
        }
        if not joints or connections is None:
            return None
        s, long = fm._pack_string, fm._pack_long
        group = fm._media_id("root skeleton", fm._taken_ids(sections.values(), sections[b"Objects"]))
        sections[b"Objects"].children.append(
            fm._new_record(
                b"Model",
                [long(group), s(fm.ROOT_SKELETON.encode() + b"\x00\x01Model"), s(b"Null")],
                [fm._new_record(b"Version", [fm._pack_int(232)], (), hlen)],
                hlen,
            )
        )
        fm._shift_definitions(sections, {b"Model": 1}, hlen)
        for record, row in graph["rows"]:
            if len(row) > 2 and row[1] in joints and row[2] == 0:
                record.replaced = s(row[0]) + long(row[1]) + long(group)
        connections.children.append(fm._connection(group, 0, None, hlen))
        return group

    def _name_files(self, objects: _Record, src: str, file_of: Optional[Callable[[str], str]]) -> None:
        """Name each picture by its full path, for a path beside the file means
        nothing to a copy elsewhere: where the file says it is from itself, where
        it says it was, beside it, or where its embedded files are written out, the
        first that is there. One that is there is not carried as well."""
        fm = self._fm
        folder, written = os.path.dirname(src), os.path.splitext(src)[0] + ".fbm"
        for record in objects.children:
            if record.name not in (b"Video", b"Texture"):
                continue
            rows = {
                child.name: child
                for child in record.children
                if child.name in (b"RelativeFilename", b"FileName", b"Filename")
            }
            stated = {name: (fm._head_string(row) or "").strip() for name, row in rows.items()}
            relative = stated.get(b"RelativeFilename", "").lstrip("/\\")
            whole = stated.get(b"FileName") or stated.get(b"Filename") or ""
            name = ntpath.basename(whole or relative)
            ways = [
                os.path.normpath(os.path.join(base, text.replace("\\", os.sep)))
                for base, text in ((folder, relative), (folder, whole), (folder, name), (written, name))
                if text
            ]
            if not ways:
                continue
            found = next((way for way in ways if os.path.isfile(way)), None)
            named = ways[0] if found is None else found if file_of is None else file_of(found)
            for row in rows.values():
                row.replaced = fm._pack_string(named.encode("utf-8"))
            if found is not None:
                record.children = [child for child in record.children if child.name != b"Content"]

# !/usr/bin/python
# coding=utf-8
"""A mesh's deformation, sampled by its host, stated in an FBX as blend shapes.

A part of :class:`~pythontk.file_utils.mesh_convert.fbx_media.FbxMedia`,
which documents the public call; the container itself is ``_codec``.
"""

from __future__ import annotations

import logging
import mmap
import struct
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
from pythontk.file_utils.mesh_convert.fbx._codec import LOG_NAME, _Record, _TakeCurves
from pythontk.math_utils.point_motion import PointMotion


class _Deformation:
    """The fewest blend shapes that play a mesh's sampled points (``PointMotion``), as
    the objects that state them in a written FBX."""

    DEFORMATION = PointMotion.DEFORMATION

    #: How much of the mesh's size a point of the file may stand off the host's for
    #: the two to be one pose.
    SAME_POSE = 1e-3

    def __init__(self, fm):
        self._fm = fm

    # ------------------------------------------------------------------ shapes
    @staticmethod
    def _normals(points: Any, corners: Any) -> Any:
        """Each point's normal, its faces' weighed by their area; *corners* is a
        ``PolygonVertexIndex`` (a face's last corner stored negative)."""
        ends = corners < 0
        at = np.where(ends, -corners - 1, corners)
        last = np.flatnonzero(ends)
        first = np.concatenate(([0], last[:-1] + 1))
        after = np.arange(len(at)) + 1
        after[last] = first
        crossed = np.cross(points[at], points[at[after]])
        faces = np.add.reduceat(crossed, first, axis=0)
        normals = np.zeros_like(points)
        np.add.at(normals, at, np.repeat(faces, last - first + 1, axis=0))
        size = np.linalg.norm(normals, axis=1, keepdims=True)
        return np.divide(normals, size, out=np.zeros_like(normals), where=size > 0)

    # -------------------------------------------------------------------- file
    def play_deformation(
        self,
        path: str,
        moving: Mapping[str, Tuple[Sequence[str], str]],
        sample: Callable[[List[str]], Tuple[Mapping[str, Mapping[str, Any]], Mapping[str, str]]],
        *,
        take: str = "Take 001",
        logger: Any = None,
    ) -> Dict[str, int]:
        """What :meth:`FbxMedia.play_deformation` documents."""
        log = logger or logging.getLogger(LOG_NAME)
        if not moving:
            return {}
        try:
            held = set(FbxFile.load(path, raw_payloads=False).object_names("Model"))
            shipped = {t: said for t, said in moving.items() if t.rsplit("|", 1)[-1] in held}
            still = {t: why for t, (_by, why) in shipped.items() if why}
            samples, refused = sample([t for t in shipped if t not in still]) if len(still) < len(shipped) else ({}, {})
            report = self._fm.state_deformation(path, samples, take=take)
            still.update({**refused, **report["still"]})
        except Exception:  # noqa: BLE001 - the write already happened
            log.warning(
                "How these deform could not be stated in the FBX, which holds each still: %s",
                ", ".join(sorted(t.rsplit("|", 1)[-1] for t in moving)),
                exc_info=True,
            )
            return {}

        def said(names: Iterable[str], words: Callable[[str], str]) -> str:
            return "; ".join(f"{t.rsplit('|', 1)[-1]}: {words(t)}" for t in sorted(names))

        by = {t: ", ".join(nodes) for t, (nodes, _why) in shipped.items()}
        shapes, near = report["shapes"], report["near"]
        if shapes:
            log.info("FBX states no such deformer, so it plays as blend shapes: "
                     + said(shapes, lambda t: f"{by[t]}, {shapes[t]} shape(s)"))
        if near:
            log.warning("Deforms in more ways than one mesh's blend shapes hold, and plays near the scene: "
                        + said(near, lambda t: f"{by[t]}, up to {near[t]:.3g} units off"))
        if still:
            log.warning("The FBX leaves out how these deform: " + said(still, lambda t: f"{by[t]} ({still[t]})"))
        return dict(shapes)

    def state_deformation(
        self,
        src: str,
        meshes: Mapping[str, Mapping[str, Any]],
        dst: Optional[str] = None,
        *,
        tolerance: float = 1e-4,
        take: str = "Take 001",
    ) -> Dict[str, Dict[str, Any]]:
        """What :meth:`FbxMedia.state_deformation` documents."""
        report: Dict[str, Dict[str, Any]] = {"shapes": {}, "still": {}, "near": {}}
        if not meshes:
            return report
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            hlen = self._fm._header_fmt(version >= 7500)[1]
            curves = _TakeCurves(self._fm, roots, hlen)
            ids, paths = self._fm._stated._model_paths(roots)
            graph = self._fm._model_graph(
                curves.sections[b"Objects"], curves.sections.get(b"Connections")
            ) if curves.writable else {"links": [], "kinds": {}}
            geometry: Dict[int, int] = {}
            deformed: Dict[int, set] = {}
            for child, parent in graph["links"]:
                if graph["kinds"].get(child) == b"Geometry" and parent in graph["names"]:
                    geometry.setdefault(parent, child)
                elif graph["kinds"].get(child) == b"Deformer":
                    deformed.setdefault(parent, set()).add(graph["classes"].get(child))
            for target, sampled in meshes.items():
                nodes, status = SceneRecords.TRANSPORT.join(target, paths)
                held = {geometry[ids[n]] for n in nodes if ids[n] in geometry}
                if len(held) != 1:
                    report["still"][target] = (
                        "the file holds no mesh of that name" if not held else f"its name is {status} in the file"
                    )
                    continue
                uid = held.pop()
                if deformed.get(uid, set()) - ({b"Skin"} if sampled.get("skinned") else set()):
                    report["still"][target] = "the file already deforms it, by a skin or shapes of its own"
                    continue
                fitted = self._fitted(curves.records[uid], sampled, tolerance)
                if isinstance(fitted, str):
                    report["still"][target] = fitted
                    continue
                moved, base, within = fitted
                weights, shapes, off = PointMotion.shapes(moved, within)
                if not len(shapes):
                    continue
                deformed.setdefault(uid, set()).add(b"BlendShape")
                self._write(
                    curves, uid, target.rsplit("|", 1)[-1], base, sampled["times"], weights, shapes, take, hlen
                )
                report["shapes"][target] = len(shapes)
                if off > within:
                    report["near"][target] = off
            if not report["shapes"]:
                return report
            curves.close()
            target_path = dst or src
            part = self._fm._write_part(target_path, version, roots, footer_id, magic)
        self._fm._promote(part, target_path)
        return report

    def _array(self, record: _Record, name: bytes) -> Any:
        """*record*'s child array *name*, or ``None``."""
        child = next((c for c in record.children if c.name == name), None)
        return None if child is None else np.asarray(self._fm._decoded(child)[0])

    def _fitted(self, record: _Record, sampled: Mapping[str, Any], tolerance: float):
        """``(moved, base, within)``: how far each sampled point stands from
        where the file's mesh rests, in the file's units, and the distance that
        is *tolerance* of its size; or, in words, why the samples do not fit it."""
        flat = self._array(record, b"Vertices")
        base = np.zeros((0, 3)) if flat is None else np.asarray(flat, dtype=np.float64).reshape(-1, 3)
        points = np.asarray(sampled["points"], dtype=np.float64)
        if points.shape[1:] != base.shape or not len(base):
            return f"the file holds {len(base)} points of it and the scene {points.shape[1]}"
        extent = float(np.linalg.norm(base.max(axis=0) - base.min(axis=0)))
        for rest in np.asarray(sampled["rest"], dtype=np.float64).reshape(-1, *base.shape):
            # A host's unit for a mesh's own points is not always the file's.
            size = float((rest * rest).sum())
            scale = float((rest * base).sum()) / size if size else 1.0
            if np.abs(rest * scale - base).max() <= self.SAME_POSE * extent:
                return points * scale - base, base, tolerance * extent
        return "the file holds it in a pose the scene does not"

    def _write(
        self,
        curves: _TakeCurves,
        mesh: int,
        name: str,
        base: Any,
        times: Sequence[float],
        weights: Any,
        shapes: Any,
        take: str,
        hlen: int,
    ) -> None:
        """Hang *shapes* on the geometry *mesh* as one ``BlendShape``, a channel
        each, and key each channel's percent in every take over its window."""
        fm = self._fm
        s, i, d = fm._pack_string, fm._pack_int, lambda v: b"D" + struct.pack("<d", float(v))

        def rec(kind: bytes, props: Sequence[bytes] = (), children: Sequence[_Record] = ()) -> _Record:
            return fm._new_record(kind, props, children, hlen)

        def add(kind: bytes, label: str, cls: bytes, sub: bytes, children: List[_Record]) -> int:
            uid = fm._media_id(f"{kind.decode()}:{mesh}:{label}", curves._taken)
            named = label.encode("utf-8") + b"\x00\x01" + cls
            return curves.adopt(kind, uid, rec(kind, [fm._pack_long(uid), s(named), s(sub)], children))

        corners = self._array(curves.records[mesh], b"PolygonVertexIndex")
        rested = None if corners is None or not len(corners) else self._normals(base, corners)
        blend = add(b"Deformer", f"{name}{fm.DEFORMATION}", b"Deformer", b"BlendShape", [rec(b"Version", [i(100)])])
        curves._wire(blend, mesh)
        ticks = [round(float(t) * FbxFile.TICKS_PER_SECOND) for t in times]
        windows = self._windows(curves, take, ticks[0], ticks[-1], hlen)
        for number, (played, shape) in enumerate(zip(weights, shapes), 1):
            label = f"{name}_deform{number}"
            still = np.abs(shape).max(axis=1) <= 1e-9 * max(1.0, float(np.abs(base).max()))
            at = np.flatnonzero(~still)
            turned = np.zeros_like(shape) if rested is None else self._normals(base + shape, corners) - rested
            geometry = add(
                b"Geometry",
                label,
                b"Geometry",
                b"Shape",
                [
                    rec(b"Version", [i(100)]),
                    rec(b"Indexes", [fm._pack_array("i", at.tolist())]),
                    rec(b"Vertices", [fm._pack_array("d", shape[at].ravel().tolist())]),
                    rec(b"Normals", [fm._pack_array("d", turned[at].ravel().tolist())]),
                ],
            )
            percent = rec(b"P", [s(b"DeformPercent"), s(b"Number"), s(b""), s(b"A"), d(0.0)])
            channel = add(
                b"Deformer",
                label,
                b"SubDeformer",
                b"BlendShapeChannel",
                [
                    rec(b"Version", [i(100)]),
                    rec(b"DeformPercent", [d(0.0)]),
                    rec(b"FullWeights", [fm._pack_array("d", [100.0])]),
                    rec(b"Properties70", (), [percent]),
                ],
            )
            curves._wire(geometry, channel)
            curves._wire(channel, blend)
            for clip, (lo, hi) in windows.items():
                keys = [(t, 100.0 * float(v)) for t, v in zip(ticks, played) if lo - 1 <= t <= hi + 1]
                # A run that holds one value is its two ends.
                keys = [
                    key
                    for n, key in enumerate(keys)
                    if not 0 < n < len(keys) - 1 or not keys[n - 1][1] == key[1] == keys[n + 1][1]
                ]
                if not keys:
                    continue
                prop = "DeformPercent"
                curve = curves.curve(clip, channel, prop, f"d|{prop}", prop, {f"d|{prop}": 0.0})
                fm._write_curve(
                    curve,
                    [t for t, _v in keys],
                    [v for _t, v in keys],
                    [FbxFile._LINEAR],
                    [(0.0, 0.0, 0.0, 0.0)],
                    [len(keys)],
                    hlen,
                )

    def _windows(
        self, curves: _TakeCurves, take: str, first: int, last: int, hlen: int
    ) -> Dict[str, Tuple[int, int]]:
        """Each take of the file and the ticks it plays; a file with none (no
        node of it moves) is given *take*, over *first* to *last*."""
        windows = {}
        for name, uid in curves.stacks.items():
            times = self._fm._named_times(curves.records[uid])
            lo, hi = times.get(b"LocalStart", 0), times.get(b"LocalStop", 0)
            windows[name] = (lo, hi) if hi > lo else (first, last)
        if not windows:
            windows[take] = (first, last)
            self._fm._takes._declare(curves, take, first, last, hlen)
        return windows

# !/usr/bin/python
# coding=utf-8
"""The list of a combine that a version before it recorded.

Those versions kept, for each mesh, its original UVs and the material of each face, and
found the mesh again by the host's key, else by its objects' names. :class:`ReleasedMap`
makes the list (:class:`~pythontk.geo_utils.uv._combine_map.CombineMap`) of it in memory
from the meshes found the same way, each island held against its original: it is a scaled
copy of that, and the picture shows there what the source did. What fails is not in the
list, so it is left where it is, and named. The record stays as it was: a restore or an
update ends it.
"""

import base64
import os
import zlib
from functools import cached_property
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np

from pythontk.geo_utils.uv._combine_map import CombineMap
from pythontk.geo_utils.uv.combine import RESIDUAL_TOLERANCE
from pythontk.geo_utils.uv.pack import UvPack
from pythontk.geo_utils.uv.transfer import UvTransfer
from pythontk.str_utils._str_utils import StrUtils


class ReleasedMap(CombineMap):
    """A record entry of each mesh's originals, read as a layout.

    Parameters:
        host: The scene (a :class:`pythontk.TextureCombineHost`).
        name: The combine's name, which its maps are named by.
        entry: Its record entry.
    """

    #: No material says it shows one: it is told by the picture it reads.
    number = ""
    NO_PIECE = "are not found as an older version combined them (renamed, edited or packed since)"
    #: How many places the islands of few triangles are looked at for their colors, in all.
    LOOKS = 4000000
    #: How far the average color of an island in the picture may be from its source's
    #: (0-1): the most a change of the law's own measure is.
    COLOR_TOLERANCE = 24 / 255

    def __init__(self, host: Any, name: str, entry: Mapping[str, Any]) -> None:
        self.host, self.entry = host, entry
        meshes = entry.get("meshes") or {}
        worn = [m for mesh in meshes.values() for look in self._looks(mesh) for m in look[0]]
        sources = {**dict.fromkeys(worn, {"maps": {}}), **(entry.get("sources") or {})}
        super().__init__(
            {
                "settings": {
                    **(entry.get("settings") or {}),
                    "uv_set": next((mesh.get("uv_set") for mesh in meshes.values()), None),
                },
                "sources": [{**spec, "name": source} for source, spec in sources.items()],
                "pictures": entry.get("pictures") or self._painted(name, list(sources)),
            }
        )

    @staticmethod
    def reads(entry: Mapping[str, Any]) -> bool:
        """Whether *entry* is one of those versions'."""
        return "meshes" in entry

    @property
    def record(self) -> Dict[str, Any]:
        first = self.pictures[0]
        return {
            **self.entry,
            "material": first.get("material"),
            "maps": first["maps"],
            "pictures": self.pictures,
            "sources": {spec["name"]: spec for spec in self.sources},
        }

    def _painted(self, name: str, sources: List[str]) -> List[Dict[str, Any]]:
        """The pictures: they recorded one. Where faces overlapped in several materials
        there is one a source, named beside it the same way."""
        maps, material = self.entry.get("maps") or {}, self.entry.get("material")
        every = list(range(len(sources)))
        one = [{"label": "", "sources": every, "maps": maps, "material": material}]
        stem = StrUtils.sanitize(name, preserve_case=True)
        settings = self.entry.get("settings") or {}
        labels = UvTransfer.output_labels(
            sources,
            stem,
            prefix=settings.get("assign_prefix") or "",
            suffix=settings.get("assign_suffix") or "",
        )
        several = []
        for source in sources:
            named = f"{stem}_{StrUtils.sanitize(labels[source], preserve_case=True)}"
            files = {
                channel: f"{path.rpartition('/')[0]}/{named}_{UvTransfer.CHANNEL_TOKENS[channel]}.png"
                for channel, path in maps.items()
            }
            if files == maps:
                one = []  # it is this source's own
            several.append({"label": source, "sources": [sources.index(source)], "maps": files})
        return one or several

    # -------------------------------------------------------- the list, made
    @property
    def geometry(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self._made[0].geometry

    @property
    def moves(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._made[0].moves

    @property
    def lost(self) -> List[str]:
        """The recorded meshes no object gives whole any more, by name."""
        return self._made[1]

    @cached_property
    def _made(self) -> Tuple[CombineMap, List[str]]:
        """The layout of the islands found, those left out that show something else, and
        :attr:`lost`."""
        reads, pieces, moves, given = {}, {}, [], []
        for number, (mesh, now) in enumerate(self._found()):
            read = self._original(mesh, now)
            if read is None:
                continue
            reads[number] = read
            of = np.asarray(now["shell_ids"])
            given.append((mesh, {(number, island) for island in np.unique(of).tolist()}))
            for _number, island in sorted(given[-1][1]):
                move = UvPack.solve_similarity(read["uvs"][of == island], now["uvs"][of == island])
                if move[5] <= RESIDUAL_TOLERANCE:
                    pieces[(number, island)] = len(moves)
                    moves.append(move)
        made = CombineMap.of(reads, pieces, moves, self.sources, self.settings)
        wrong, of = self._others(made), self._one_a_move(made)
        pieces = {at: of[piece] for at, piece in pieces.items() if piece not in wrong}
        whole = [mesh for mesh, islands in given if islands <= pieces.keys()]
        lost = [
            self.host.leaf_name((mesh.get("transforms") or [key])[0])
            for key, mesh in self.entry["meshes"].items()
            if not any(mesh is each for each in whole)
        ]
        return CombineMap.of(reads, pieces, moves, self.sources, self.settings), lost

    @staticmethod
    def _one_a_move(made: CombineMap) -> List[int]:
        """For each piece of *made*, the largest that the same move laid: islands that lay
        over each other were packed as one."""
        src, _dst, _ids, piece = made.geometry
        linear, shift = made.moves
        low, high = np.full(shift.shape, np.inf), np.full(shift.shape, -np.inf)
        np.minimum.at(low, piece, src.min(axis=1))
        np.maximum.at(high, piece, src.max(axis=1))
        corners = np.stack([low, high, np.column_stack([low[:, 0], high[:, 1]])], axis=1)
        of, largest = list(range(len(shift))), []
        shown = np.unique(piece)
        for each in shown[np.argsort(-(high - low)[shown].max(axis=1), kind="stable")].tolist():
            laid = np.einsum("pij,kj->pki", linear[[each, *largest]], corners[each])
            laid += shift[[each, *largest]][:, None]
            same = np.abs(laid[1:] - laid[0]).max(axis=(1, 2)) <= 1e-5
            if same.any():
                of[each] = largest[int(np.argmax(same))]
            else:
                largest.append(each)
        return of

    def _found(self) -> Iterator[Tuple[Mapping[str, Any], Dict[str, Any]]]:
        """Each recorded mesh with each of the scene it may be, as it is now: first those
        their keys tell, then by its names those no key does. So no name another mesh took
        gives that one's place in the picture away."""
        paths = [path for picture in self.pictures for path in picture["maps"].values()]
        shown = {m for materials in self.host.readers(paths).values() for m in materials}
        worn = {t for objects in self.host.wearing(shown).values() for t in objects}
        meshes = self.entry["meshes"]
        keyed = [(mesh, objects) for key, mesh in meshes.items() for objects in self.host.keyed(key)]
        told = {t for _mesh, objects in keyed for t in objects}
        named = [
            (mesh, objects)
            for mesh in meshes.values()
            for objects in dict.fromkeys(
                tuple(self.host.sharing(t)) for t in mesh.get("transforms") or () if t not in told
            )
        ]
        for mesh, objects in [*keyed, *named]:
            if not worn.isdisjoint(objects):
                try:
                    yield mesh, self.host.read_mesh(objects[0], self.uv_set)
                except ValueError:  # it has no UVs any more
                    continue

    def _original(self, mesh: Mapping[str, Any], now: Dict[str, Any]) -> Any:
        """*now* with the UVs and materials recorded as *mesh*; ``None`` where its UV
        points are others by now."""
        ids = np.asarray(now["uv_ids"], dtype=np.int64)
        uvs = self._array(mesh["uvs"], np.float32).reshape(-1, 2).astype(np.float64)
        first, *others = self._looks(mesh)
        if self._fingerprint(now) != list(mesh.get("fingerprint") or ()):
            return None
        read = ids[ids >= 0]
        was = np.array(now["uvs"], dtype=np.float64)
        was[read] = uvs[read]
        return {
            **now,
            "uvs": was,
            "materials": first[0],
            "face_material": first[1],
            "transforms": [""],
            "own": dict(enumerate(others)),
        }

    @staticmethod
    def _fingerprint(read: Mapping[str, Any]) -> List[int]:
        """``[faces, UV points, crc of the point each corner reads]``, as they took it."""
        ids = np.asarray(read["uv_ids"], dtype=np.int64)
        counts = np.bincount(read["tri_face"], minlength=len(read["face_material"])) + 2
        face = np.repeat(np.arange(len(counts)), counts)
        mapped = np.bincount(face[ids >= 0], minlength=len(counts)).astype(np.int32)
        crc = zlib.crc32(ids[ids >= 0].astype(np.int32).tobytes(), zlib.crc32(mapped.tobytes()))
        return [len(counts), len(read["uvs"]), crc]

    @staticmethod
    def _array(text: str, dtype: Any) -> np.ndarray:
        return np.frombuffer(zlib.decompress(base64.b64decode(text)), dtype=dtype)

    @classmethod
    def _looks(cls, mesh: Mapping[str, Any]) -> List[Tuple[List[str], np.ndarray]]:
        """What the faces of a recorded *mesh* wore, and those of each object of its own."""
        return [
            (list(held["materials"]), cls._array(held["face_material"], np.int32).astype(np.int64))
            for held in (mesh, *(mesh.get("own") or {}).values())
        ]

    @staticmethod
    def _colors(path: Optional[str], at: np.ndarray) -> Optional[np.ndarray]:
        """The colors (0-1) at the UV points *at* of the picture at *path*; ``None``
        without one."""
        if not path or not os.path.isfile(path):
            return None
        image, most = UvTransfer.load_map(path)
        u, v = np.mod(at, 1.0).astype(np.float32).T[:, None]
        return UvTransfer._sample_dense(image, u, v, True, ("repeat", "repeat"))[0] / most

    def _others(self, made: CombineMap) -> set:
        """The pieces of *made* whose picture shows another color than their source there:
        a mesh that has another's name, or was packed again. One whose files are gone, or
        revised since, cannot be asked."""
        src, dst, ids, piece = made.geometry
        area = np.abs(np.linalg.det(np.diff(dst, axis=1))) + 1e-12
        # An island of few triangles is looked at all over: one place each does not tell a
        # print or a grain from another picture.
        few = np.bincount(piece, minlength=1)[piece] < 64
        n = int(np.clip(np.sqrt(self.LOOKS / max(few.sum(), 1)), 4, 14))
        spots = np.array([(i, j, n - 1 - i - j) for i in range(n) for j in range(n - i)]) / n + 1 / (3 * n)
        at = np.concatenate([np.flatnonzero(~few), np.repeat(np.flatnonzero(few), len(spots))])
        by = np.concatenate([np.full((int((~few).sum()), 3), 1 / 3), np.tile(spots, (int(few.sum()), 1))])
        src, dst = (np.einsum("nj,njk->nk", by, tri[at]) for tri in (src, dst))
        ids, piece, area = ids[at], piece[at], area[at]
        away = set()
        for picture in self.pictures:
            channel = next((c for c in picture["maps"] if c not in UvTransfer.NORMAL_CHANNELS), None)
            shown = self._colors(picture["maps"].get(channel), dst)
            for i in picture["sources"] if shown is not None else ():
                path, mine = self.sources[i]["maps"].get(channel), ids == i
                revised = path in self.stale([self.sources[i]])
                read = None if revised else self._colors(path, src[mine])
                if read is None or read.shape[1] != shown.shape[1]:
                    continue
                for each in np.unique(piece[mine]).tolist():
                    on = piece[mine] == each
                    off = np.average(shown[mine][on] - read[on], axis=0, weights=area[mine][on])
                    if np.abs(off).max() > self.COLOR_TOLERANCE:
                        away.add(each)
        return away

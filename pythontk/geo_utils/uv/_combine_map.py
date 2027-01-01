# !/usr/bin/python
# coding=utf-8
"""What each spot of a combine's pictures was painted from, read both ways.

A texture combine paints one picture from several. The texel transfer that paints
it takes the answer as its job list, triangle by triangle: the source, where in it,
and where in the picture. :class:`CombineMap` is that list, kept:

- read forward (:meth:`CombineMap.jobs`) it paints the pictures, again once a source
  was revised, and asks no mesh;
- read backward (:meth:`CombineMap.back`) it says of a mesh that shows a picture
  which source each face shows and where in it. So the mesh is never asked which one
  it is: a copy, a part of one, or one renamed or home from a file reads the same.

One law holds for the way back: **no face shows anything else afterward**. A UV island
goes back whole, by the one rigid move of the piece every corner of it lies on, or it
is left as it is and said.
"""

import base64
import os
import uuid
import zlib
from collections import Counter
from functools import cached_property
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from pythontk.geo_utils.uv.pack import UvPack
from pythontk.geo_utils.uv.transfer import UvTransfer
from pythontk.math_utils._math_utils import MathUtils

#: What faces wear: ``(materials, each face's index into them)``, ``-1`` for none.
Look = Tuple[List[str], np.ndarray]


class CombineMap:
    """One layout of a combine: its sources, its pictures, and the list between them.

    Every triangle has a source and a place in it, and belongs to a **piece**: the
    islands the packer moved as one, by one move. A **picture** is painted from some of
    the sources; there are several where faces that overlap wear different ones.

    Parameters:
        data: The plain values a scene records: ``number`` (this layout's, unlike any
            other's; :meth:`family`), ``settings``, ``sources`` (the transfer's specs, in order),
            ``pictures`` (``label``, ``sources`` by index, once painted the ``material``
            and ``maps``, and ``over`` where their files held an earlier layout; the one
            with most triangles first) and the list itself, encoded.
    """

    #: Where a triangle is looked at for the sources under it, by its corners.
    SPOTS = np.array([(i, j, 3 - i - j) for i in range(4) for j in range(4 - i)]) / 4 + 1 / 12
    #: Points looked up at a time.
    CHUNK = 200000
    #: Why an island is left, with how many of its faces show a picture.
    NO_PIECE = "lie on no one piece of the combine (unwrapped, packed or joined since)"
    TWO = "are in one UV island with a face merged from faces of two materials"
    OTHERS = "are in one UV island with faces that wear another material"
    NO_UVS = "have no UVs"
    GONE = "show {}, which is gone from the scene, or reads other maps now"
    #: The meshes this list is short of: one a scene records is of all.
    lost: Sequence[str] = ()

    def __init__(self, data: Mapping[str, Any]) -> None:
        # What a run revises is this map's own.
        revised = {key: [dict(each) for each in data.get(key) or ()] for key in ("sources", "pictures")}
        self.data = {**data, **revised}

    # ------------------------------------------------------------- the record
    @staticmethod
    def _encode(array: Any, dtype: Any) -> str:
        raw = np.ascontiguousarray(array, dtype=dtype).tobytes()
        return base64.b64encode(zlib.compress(raw, 6)).decode("ascii")

    def _decode(self, key: str, dtype: Any) -> np.ndarray:
        return np.frombuffer(zlib.decompress(base64.b64decode(self.data[key])), dtype=dtype)

    @classmethod
    def of(
        cls,
        reads: Mapping[str, Mapping[str, Any]],
        pieces: Mapping[Tuple[str, int], int],
        moves: Sequence[tuple],
        sources: Sequence[Mapping[str, Any]],
        settings: Mapping[str, Any],
    ) -> "CombineMap":
        """The map of a layout just packed.

        Parameters:
            reads: ``{mesh: its read}`` (:meth:`TextureCombineHost.read_mesh`), its
                points where the sources are read.
            pieces: ``{(mesh, island): its piece}``; an island not in it stays out.
            moves: Each piece's, as :meth:`pythontk.UvPack.solve_similarity` gives it.
            sources: The specs of what the faces wear, by name.
            settings: What the combine was asked for, with the ``uv_set`` it moves.
        """
        index = {spec["name"]: i for i, spec in enumerate(sources)}
        rows = [np.zeros((0, 8))]
        for key, read in reads.items():
            tri, face, island = cls.triangles(read)
            piece = np.full(int(island.max(initial=-1)) + 1, -1)
            for each in np.unique(island).tolist():
                piece[each] = pieces.get((key, each), -1)
            at = np.asarray(read["uvs"], dtype=np.float32)[tri].reshape(-1, 6)
            for materials, faces in cls.looks(read).values():
                ids = np.array([*(index.get(m, -1) for m in materials), -1])[faces][face]
                held = (piece[island] >= 0) & (ids >= 0)
                rows.append(np.column_stack([piece[island], ids, at])[held])
        # The copies of a stack show one place: it is listed once.
        rows = np.unique(np.concatenate(rows), axis=0)
        corners = np.column_stack([np.repeat(rows[:, 0], 3), rows[:, 2:].reshape(-1, 2)])
        points, tri = np.unique(corners, axis=0, return_inverse=True)
        unit = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        affine = np.array([UvPack.apply_similarity(unit, move) for move in moves])
        made = cls(
            {
                "number": uuid.uuid4().hex,
                "settings": dict(settings),
                "sources": [dict(spec) for spec in sources],
                "points": cls._encode(points[:, 1:].T, "<f4"),
                "pieces": cls._encode(np.bincount(points[:, 0].astype(int)), "<i4"),
                "triangles": cls._encode(np.diff(tri.reshape(-1), prepend=0), "<i4"),
                "ids": cls._encode(rows[:, 1], "<i2"),
                "moves": cls._encode(affine, "<f8"),
            }
        )
        # One picture, or one a source where two overlap: the transfer's own rule.
        src, dst, ids, _piece = made.geometry
        parts = [
            {"material": spec["name"], "uv_set": "", "src": src[ids == i], "dst": dst[ids == i]}
            | {"ids": ids[ids == i], "members": [i]}
            for i, spec in enumerate(sources)
            if (ids == i).any()
        ]
        jobs = UvTransfer.layout_jobs(parts, sources).items()
        made.data["pictures"] = [
            {"label": label, "sources": job["members"], "maps": {}}
            for label, job in sorted(jobs, key=lambda each: -len(each[1]["ids"]))
        ]
        return made

    @cached_property
    def geometry(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(src, dst, ids, piece)`` of every triangle: its corners in its source and
        in the picture (``(n, 3, 2)``), its source and its piece."""
        points = self._decode("points", "<f4").reshape(2, -1).T.astype(np.float64)
        counts = self._decode("pieces", "<i4")
        tri = np.cumsum(self._decode("triangles", "<i4"), dtype=np.int64).reshape(-1, 3)
        piece = np.repeat(np.arange(len(counts)), counts)[tri[:, 0]]
        linear, shift = self.moves
        src = points[tri]
        dst = np.einsum("tij,tkj->tki", linear[piece], src) + shift[piece][:, None]
        return src, dst, self._decode("ids", "<i2").astype(np.int64), piece

    @cached_property
    def moves(self) -> Tuple[np.ndarray, np.ndarray]:
        """Each piece's move from source to picture: ``place = linear @ uv + shift``."""
        at = self._decode("moves", "<f8").reshape(-1, 3, 2)
        return (at[:, 1:] - at[:, :1]).transpose(0, 2, 1), at[:, 0]

    @property
    def record(self) -> Dict[str, Any]:
        """What the scene keeps of it."""
        return self.data

    @property
    def number(self) -> str:
        return self.data["number"]

    @staticmethod
    def family(number: str) -> str:
        """What the *number* of every layout of one combine, and of its pictures, begins
        with: its first layout's."""
        return number.partition(".")[0]

    @property
    def settings(self) -> Mapping[str, Any]:
        return self.data["settings"]

    @property
    def uv_set(self) -> Optional[str]:
        """The UV set the combine moved."""
        return self.settings.get("uv_set")

    @property
    def sources(self) -> List[Dict[str, Any]]:
        return self.data["sources"]

    @property
    def pictures(self) -> List[Dict[str, Any]]:
        return self.data["pictures"]

    @property
    def reach(self) -> float:
        """How far off a piece a corner still lies on it: the gutter it is padded by,
        at least a texel."""
        size, padding = self.settings["map_size"], self.settings.get("padding")
        if padding is None:
            padding = MathUtils.calculate_uv_padding(size)
        return max(float(padding), 1.0) / size

    @staticmethod
    def stamp(path: str) -> Optional[List[float]]:
        """What tells the file at *path* from a revision of it; ``None`` for no file."""
        try:
            held = os.stat(path)
        except OSError:
            return None
        return [round(held.st_mtime, 3), int(held.st_size)]

    @classmethod
    def stale(cls, sources: Iterable[Mapping[str, Any]]) -> Set[str]:
        """The maps of *sources* revised, or gone, since they were read."""
        return {
            path
            for spec in sources
            for path, stamp in (spec.get("stamps") or {}).items()
            if cls.stamp(path) != (list(stamp) if stamp else None)
        }

    # --------------------------------------------------------------- forward
    def jobs(self) -> List[Dict[str, Any]]:
        """Each picture as a job of :meth:`pythontk.UvTransfer.transfer_materials`,
        with the ``number`` its material is found again by."""
        src, dst, ids, _piece = self.geometry
        jobs = []
        for k, picture in enumerate(self.pictures):
            own = np.isin(ids, picture["sources"])
            job = {"src": src[own], "dst": dst[own], "ids": ids[own].astype(np.int32)}
            jobs.append({**job, "sources": self.sources, "number": f"{self.number}.{k}"})
        return jobs

    # -------------------------------------------------------------- backward
    @cached_property
    def _grid(self) -> Tuple[int, np.ndarray, np.ndarray]:
        """``(cells a side, the triangles of each cell one after the other, where each
        cell starts)``; a triangle is in every cell its box, widened by the
        :attr:`reach`, touches."""
        dst = self.geometry[1]
        low, high = dst.min(axis=1) - self.reach, dst.max(axis=1) + self.reach
        n = int(np.clip(np.sqrt(len(dst)), 8, 1024))
        while True:
            first, last = (np.clip((at * n).astype(int), 0, n - 1) for at in (low, high))
            wide = last - first + 1
            count = wide[:, 0] * wide[:, 1]
            if n == 8 or count.sum() <= 32 * len(dst):
                break
            n = max(n // 2, 8)  # long slivers: their boxes cover far more than they do
        tri = np.repeat(np.arange(len(dst)), count)
        k = np.arange(len(tri)) - np.repeat(np.cumsum(count) - count, count)
        column, row = first[tri, 0] + k % wide[tri, 0], first[tri, 1] + k // wide[tri, 0]
        order = np.argsort(row * n + column, kind="stable")
        starts = np.searchsorted((row * n + column)[order], np.arange(n * n + 1))
        return n, tri[order], starts

    @staticmethod
    def _off(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
        """How far each point *p* is from its triangle of *tri*, 0 inside it."""

        def cross(u, v):
            return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

        def segment(u, v):
            along = v - u
            length = (along * along).sum(axis=1)
            t = ((p - u) * along).sum(axis=1) / np.where(length > 0, length, 1)
            return np.linalg.norm(p - u - along * np.clip(t, 0, 1)[:, None], axis=1)

        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        side = np.stack([cross(b - a, p - a), cross(c - b, p - b), cross(a - c, p - c)])
        inside = (side >= 0).all(axis=0) | (side <= 0).all(axis=0)
        off = np.minimum(np.minimum(segment(a, b), segment(b, c)), segment(c, a))
        return np.where(inside & (np.abs(cross(b - a, c - a)) > 1e-20), 0.0, off)

    def find(self, points: Any, picture: Any, piece: Any = None) -> np.ndarray:
        """The triangle each of *points* of a picture lies on, else the nearest within
        the :attr:`reach`; ``-1`` for none. *picture* and *piece* say of which each
        point asks (*piece* ``None``: of any)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        found = np.full(len(points), -1)
        n, tris, starts = self._grid
        _src, dst, ids, pieces = self.geometry
        shown_in = np.full(len(self.sources), -1)
        for k, each in enumerate(self.pictures):
            shown_in[each["sources"]] = k
        cell = np.clip((points * n).astype(int), 0, n - 1)
        cell = cell[:, 1] * n + cell[:, 0]
        for start in range(0, len(points), self.CHUNK):
            at = np.arange(start, min(start + self.CHUNK, len(points)))
            count = starts[cell[at] + 1] - starts[cell[at]]
            q = np.repeat(at, count)
            k = np.arange(len(q)) - np.repeat(np.cumsum(count) - count, count)
            t = tris[starts[cell[q]] + k]
            asked = shown_in[ids[t]] == np.asarray(picture)[q]
            if piece is not None:
                asked &= pieces[t] == np.asarray(piece)[q]
            q, t = q[asked], t[asked]
            off = self._off(points[q], dst[t])
            near = off <= self.reach
            q, t, off = q[near], t[near], off[near]
            order = np.lexsort((off, q))
            q, first = np.unique(q[order], return_index=True)
            found[q] = t[order][first]
        return found

    @classmethod
    def back(
        cls,
        read: Mapping[str, Any],
        shown: Mapping[str, Optional[Tuple["CombineMap", int]]],
        stands: Callable[[Mapping[str, Any]], Optional[str]],
    ) -> Tuple[Dict[str, Any], "Counter[str]"]:
        """A mesh as it was before it showed the pictures of *shown*.

        An island goes back where every corner of its faces that show a picture lies on
        one piece, its whole tiles taken off, and nothing else in it shows another: a
        face in no material, or in one without a map, shows nothing and moves along.
        Each face takes the one source that all of it lies on.

        Parameters:
            read: The mesh (:meth:`TextureCombineHost.read_mesh`), ``own`` what each
                object that wears other materials than the first does.
            shown: ``{material: (map, picture)}`` of what a combine made, ``None`` for a
                material that shows nothing. Any other shows what no combine made.
            stands: The material of the scene a recorded source is, or ``None``.

        Returns:
            ``(read, left)``: *read* with its ``uvs`` and materials as they were, the
            ``pieces`` of the islands that went back (``{island: (map, piece)}``); and
            ``{why: how many faces}`` of what did not.
        """
        uvs = np.array(read["uvs"], dtype=np.float64)
        tri, face, island = cls.triangles(read)
        corners = uvs[tri]
        area = UvPack._triangle_uv_areas(uvs, tri)
        made = list(dict.fromkeys(at for at in shown.values() if at))
        looks = cls.looks(read)
        #: Of each look, what each face shows: a picture of *made*, -1 nothing, -2 other.
        shows = {
            who: np.array(
                [*(-2 if m not in shown else made.index(shown[m]) if shown[m] else -1 for m in ms), -1]
            )[faces]
            for who, (ms, faces) in looks.items()
        }
        count = int(np.max(read["shell_ids"], initial=-1)) + 1
        why = np.full(count, "", dtype=object)
        ours = np.zeros(count, dtype=bool)
        left: "Counter[str]" = Counter()
        mapped = np.zeros(len(read["face_material"]), dtype=bool)
        mapped[face] = True
        for faces in shows.values():
            ours[island[faces[face] >= 0]] = True
            left[cls.NO_UVS] += int(((faces >= 0) & ~mapped).sum())
        for faces in shows.values():
            why[island[(faces[face] == -2) & ours[island]]] = cls.OTHERS

        # The largest triangle of an island says its tile and its piece.
        rows = np.concatenate([np.flatnonzero(f[face] >= 0) for f in shows.values()])
        code = np.concatenate([f[face][f[face] >= 0] for f in shows.values()])
        order = np.lexsort((-area[rows], island[rows]))
        islands, first = np.unique(island[rows][order], return_index=True)
        lead = order[first]
        tile = np.zeros((count, 2))
        tile[islands] = np.floor(corners[rows[lead]].mean(axis=1))
        maps = list(dict.fromkeys(m for m, _k in made))
        of_map = np.array([maps.index(m) for m, _k in made], dtype=np.int64)
        picture = np.array([k for _m, k in made], dtype=np.int64)
        layout, piece = np.full(count, -1), np.full(count, -1)
        layout[islands] = of_map[code[lead]]
        why[island[rows][of_map[code] != layout[island[rows]]]] = cls.NO_PIECE
        names: Dict[str, List[Any]] = {who: list(look[0]) for who, look in looks.items()}
        worn = {who: np.array(look[1]) for who, look in looks.items()}
        for m in np.unique(layout[islands]).tolist():
            held = maps[m]
            _src, _dst, ids, pieces = held.geometry
            mine = islands[layout[islands] == m]
            at = lead[layout[islands] == m]
            on = held.find(corners[rows[at]].mean(axis=1) - tile[mine], picture[code[at]])
            piece[mine] = np.append(pieces, -1)[on]
            # Every corner, a point once a picture.
            own = layout[island[rows]] == m
            asked = np.column_stack([np.repeat(code[own], 3), tri[rows[own]].reshape(-1)])
            asked = np.unique(asked, axis=0)
            of = np.asarray(read["shell_ids"])[asked[:, 1]]
            on = held.find(uvs[asked[:, 1]] - tile[of], picture[asked[:, 0]], piece[of])
            why[of[(on < 0) & (why[of] == "")]] = held.NO_PIECE
            of_one = np.full((2, int(pieces.max(initial=0)) + 1), ids.max(initial=0) + 1)
            np.minimum.at(of_one[0], pieces, ids)
            np.minimum.at(of_one[1], pieces, -ids)
            several = of_one.sum(axis=0) < 0
            for who, faces in shows.items():
                pick = np.flatnonzero((faces[face] >= 0) & (layout[island] == m))
                pick = pick[np.lexsort((-area[pick], face[pick]))]
                each, first = np.unique(face[pick], return_index=True)
                pick, every = pick[first], pick
                on = held.find(
                    corners[pick].mean(axis=1) - tile[island[pick]],
                    picture[faces[each]],
                    piece[island[pick]],
                )
                why[island[pick][(on < 0) & (why[island[pick]] == "")]] = held.NO_PIECE
                source_of = np.full(len(faces), -1)
                source_of[each] = np.append(ids, -1)[on]
                every = every[several[piece[island[every]]]]
                asks = np.repeat(every, len(cls.SPOTS))
                at = held.find(
                    (cls.SPOTS @ corners[every]).reshape(-1, 2) - tile[island[asks]],
                    picture[faces[face[asks]]],
                    piece[island[asks]],
                )
                other = asks[(at >= 0) & (ids[at] != source_of[face[asks]])]
                why[island[other][why[island[other]] == ""]] = cls.TWO
                for i in np.unique(ids[on[on >= 0]]).tolist():
                    source = stands(held.sources[i])
                    takes = (on >= 0) & (ids[on] == i)
                    if source is None:
                        why[island[pick][takes]] = cls.GONE.format(held.sources[i]["name"])
                    worn[who][each[takes]] = len(names[who])
                    names[who].append(source or "")

        goes = ours & (why == "")
        for who, faces in shows.items():
            of = np.full(len(faces), -1)
            of[face] = island
            stays = (of < 0) | ~goes[of]
            worn[who][stays] = looks[who][1][stays]
            faces = np.bincount(of[(faces >= 0) & (of >= 0) & stays], minlength=count)
            for each in np.flatnonzero(faces).tolist():
                left[why[each]] += int(faces[each])
        for m in np.unique(layout[goes]).tolist():
            linear, shift = maps[m].moves
            of = np.asarray(read["shell_ids"])
            at = np.flatnonzero(goes[of] & (layout[of] == m))
            p, of = piece[of[at]], of[at]
            inverse = np.linalg.inv(linear)
            uvs[at] = np.einsum("nij,nj->ni", inverse[p], uvs[at] - tile[of] - shift[p])
        first, *rest = [cls.worn(names[who], worn[who]) for who in looks]
        return (
            {
                **read,
                "uvs": uvs,
                "materials": first[0],
                "face_material": first[1],
                "own": dict(zip(list(looks)[1:], rest)),
                "pieces": {
                    i: (maps[layout[i]], int(piece[i])) for i in np.flatnonzero(goes).tolist()
                },
            },
            +left,
        )

    # -------------------------------------------------------- reading a mesh
    @staticmethod
    def triangles(read: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(the points, the face, the UV island)`` of each triangle of *read* that has
        UVs at every corner."""
        tri = np.asarray(read["uv_ids"])[np.asarray(read["tri_corners"]).reshape(-1, 3)]
        mapped = (tri >= 0).all(axis=1)
        tri = tri[mapped]
        return tri, np.asarray(read["tri_face"])[mapped], np.asarray(read["shell_ids"])[tri[:, 0]]

    @staticmethod
    def looks(read: Mapping[str, Any]) -> Dict[str, Look]:
        """``{object: what its faces wear}`` of *read*: the first object that shows the
        mesh, for every one that looks the same, and each that does not."""
        first = (read["materials"], np.asarray(read["face_material"]))
        return {read["transforms"][0]: first, **(read.get("own") or {})}

    @staticmethod
    def worn(materials: Iterable[str], faces: Any) -> Look:
        """A look with what no face wears left out, each name once."""
        materials, faces = list(materials), np.asarray(faces, dtype=np.int64)
        used = [materials[i] for i in np.unique(faces).tolist() if i >= 0]
        names = list(dict.fromkeys(used))
        at = [names.index(m) if m in names else -1 for m in materials]
        return names, np.array([*at, -1], dtype=np.int64)[faces]

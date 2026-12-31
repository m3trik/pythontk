# !/usr/bin/python
# coding=utf-8
"""What a ``SurfaceCheck`` works out of each mesh it is given, once."""

import zlib
from functools import cached_property
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np

from pythontk.geo_utils.mesh_corners import MeshCorners
from pythontk.geo_utils.surface_pins import SurfacePins

if TYPE_CHECKING:
    from pythontk.geo_utils.surface_check import SurfaceReading
    from pythontk.geo_utils.surface_report import SurfaceLimits

#: What one thing a surface carries is known by: ``normals``, ``materials``, ``values`` or ``lines``, and its name.
Key = Tuple[str, str]
NORMALS: Key = ("normals", "")
#: By corner, the number of the material's name (:attr:`SurfaceCarried.names`): alike in any two readings.
MATERIALS: Key = ("materials", "")
#: Where a normal has no direction, 1. Not a thing it carries: read whatever the limits.
BROKEN: Key = ("broken", "")


class SurfaceCarried:
    """One ``SurfaceReading``, checked and measured as the check asks it."""

    def __init__(self, reading: "SurfaceReading"):
        self.points = np.asarray(reading.points, dtype=float).reshape(-1, 3, 3)
        count = len(self.points)
        self.of_face = np.asarray(reading.of_face, dtype=np.int64).reshape(-1)
        self.vertices = np.asarray(reading.vertices, dtype=np.int64).reshape(-1, 3)
        given = {name: getattr(reading, name) for name in ("of_face", "vertices", "normals", "materials", "locked")}
        for name, rows in [*given.items(), *reading.values.items()]:
            if rows is not None and len(rows) != count:
                raise ValueError(f"The surface has {count} triangles, but {len(rows)} rows of {name!r}.")
        #: One past the last vertex number.
        self.wide = int(self.vertices.max(initial=-1)) + 1
        #: Each corner by its face and vertex, however the face is cut.
        self.corners = (self.of_face[:, None] * self.wide + self.vertices).reshape(-1)
        cross = np.cross(self.points[:, 1] - self.points[:, 0], self.points[:, 2] - self.points[:, 0])
        twice = np.linalg.norm(cross, axis=1)
        longest = np.linalg.norm(self.points - np.roll(self.points, -1, axis=1), axis=2).max(axis=1, initial=0.0)
        spots = self.points[np.isfinite(self.points).all(axis=(1, 2))].reshape(-1, 3)
        #: Its box's diagonal, and how far apart two places here can read in single precision and be one.
        self.size = float(np.linalg.norm(np.ptp(spots, axis=0))) if len(spots) else 0.0
        self.near = 4 * 2.0**-23 * max(self.size, float(np.abs(spots).max(initial=0.0)))
        #: The triangles that have a width: the rest are never drawn, and their normals mean nothing.
        with np.errstate(invalid="ignore"):
            self.solid = twice > self.near * longest
        self.areas = np.where(self.solid, twice, 0.0)
        self.at = np.zeros((self.wide, 3))
        self.at[self.vertices.reshape(-1)] = self.points.reshape(-1, 3)
        self.layers: Dict[Key, np.ndarray] = {BROKEN: np.zeros((count, 3, 1))}
        #: The faces with a corner that is no number, so that they stand nowhere.
        self.nowhere = np.unique(self.of_face[~np.isfinite(self.points).all(axis=(1, 2))])
        if reading.normals is not None:
            normals = np.asarray(reading.normals, dtype=float).reshape(count, 3, 3)
            long = np.linalg.norm(normals, axis=2, keepdims=True)
            none = ~((long > 1e-6) & np.isfinite(long))
            untold = none | self._rounded(reading.locked)[..., None]
            self.layers[NORMALS] = np.where(untold, np.nan, normals / np.where(none, 1.0, long))
            self.layers[BROKEN] = none.astype(float)
        #: Each material's name by its number.
        self.names: Dict[int, str] = {}
        if reading.materials is not None:
            names, which = np.unique(np.asarray(reading.materials, dtype=str), return_inverse=True)
            numbers = [zlib.crc32(name.encode()) for name in names.tolist()]
            self.names = dict(zip(numbers, names.tolist()))
            rows = np.array(numbers, dtype=float)[which.reshape(-1)] if count else np.zeros(0)
            self.layers[MATERIALS] = np.repeat(rows, 3).reshape(count, 3, 1)
        for name, value in reading.values.items():
            self.layers["values", name] = np.asarray(value, dtype=float).reshape(count, 3, -1)
        ends = np.sort(np.stack([self.vertices, np.roll(self.vertices, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
        edges, uses = np.unique(ends @ [self.wide, 1], return_counts=True)
        #: The edges only one face has, by vertex.
        self.borders = self._ends(edges[uses == 1])
        self.lines: Dict[str, np.ndarray] = {}
        inner = edges[uses > 1]
        for name, rows in reading.lines.items():
            rows = np.sort(np.asarray(rows, dtype=np.int64).reshape(-1, 2), axis=1)
            rows = np.unique(rows[((rows >= 0) & (rows < self.wide)).all(axis=1)] @ [self.wide, 1])
            self.lines[name] = self._ends(rows[np.isin(rows, inner)])

    def _rounded(self, locked: Optional[np.ndarray]) -> np.ndarray:
        """The corners whose normal is rounding: soft, at a vertex that an edge of no length joins to another.
        Past a few times what single precision tells apart it leans by less than a degree."""
        fan = MeshCorners(self.at, np.full(len(self.vertices), 3), self.vertices.reshape(-1), self.vertices)
        rounded = np.isin(self.vertices, fan.joined_in_place(4 * self.near))
        return rounded if locked is None else rounded & ~np.asarray(locked, dtype=bool).reshape(-1, 3)

    def _ends(self, edges: np.ndarray) -> np.ndarray:
        """The two vertices of each of *edges*, a number each."""
        return np.stack(np.divmod(edges, max(self.wide, 1)), axis=1)

    @cached_property
    def pins(self) -> SurfacePins:
        """The surface, to find places of."""
        return SurfacePins(self.points)

    @cached_property
    def whole(self) -> np.ndarray:
        """The triangles of a face that has a width somewhere: another cut of it uses other corners."""
        return np.bincount(self.of_face, self.solid)[self.of_face] > 0

    @cached_property
    def used(self) -> np.ndarray:
        """The vertices of such faces."""
        return np.unique(self.vertices[self.whole])

    @cached_property
    def places(self) -> Tuple[np.ndarray, np.ndarray]:
        """Where those stand, each place once; and the row of it that each vertex is at, ``-1`` for others."""
        place_of = np.full(self.wide, -1)
        spots, at = np.unique(self.at[self.used], axis=0, return_inverse=True)
        place_of[self.used] = at.reshape(-1)
        return spots, place_of

    @property
    def keys(self) -> List[Key]:
        """All that it carries."""
        return [*(key for key in self.layers if key != BROKEN), *(("lines", name) for name in self.lines)]

    def corner(self, key: Key) -> np.ndarray:
        """What it carries of *key*, a row a corner."""
        return self.layers[key].reshape(3 * len(self.points), -1)

    def faces_on(self, places: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Its faces with a corner at each of three *places*, ``(n, 3)`` rows of :attr:`places`, that go
        round them the same way: ``(asked, corners)``, the row of *places* and the corner at each of its
        three, one pair a face. Told by the corners alone, as a bent face cut another way looks another way."""
        count, corners = len(self.places[0]), np.flatnonzero(np.repeat(self.whole, 3))
        held = np.repeat(self.of_face, 3)[corners] * count + self.places[1][self.vertices.reshape(-1)[corners]]
        keys, first, row = np.unique(held, return_index=True, return_inverse=True)
        turn, sides = self._turns(keys // count, row.reshape(-1, 3))
        by_place = np.argsort(keys % count, kind="stable")
        starts = np.searchsorted(keys[by_place] % count, np.arange(count + 1))
        size = np.where((places >= 0).all(axis=1), np.diff(starts)[places[:, 0]], 0)
        asked = np.repeat(np.arange(len(places)), size)
        faces = keys[by_place][np.arange(len(asked)) + np.repeat(starts[places[:, 0]] - np.cumsum(size) + size, size)]
        wanted = (faces // count)[:, None] * count + places[asked]
        found = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
        after = (turn[found[:, 1:]] - turn[found[:, :1]]) % sides[found[:, :1]]
        fits = (keys[found] == wanted).all(axis=1) & (after[:, 0] < after[:, 1])
        return asked[fits], corners[first[found[fits]]]

    @staticmethod
    def _turns(faces: np.ndarray, triangles: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """How many corners each corner is on from its face's first, going round, and how many the face has:
        *faces* is each corner's, in order, and *triangles* are the rows of three corners it is cut to."""
        many, start, end = len(faces), triangles.reshape(-1), np.roll(triangles, -1, axis=1).reshape(-1)
        rim = ~np.isin(start * many + end, end * many + start)  # a cut is gone along both ways
        after, turn = np.arange(many), np.zeros(many, dtype=np.int64)
        after[start[rim]] = end[rim]
        _, at, size = np.unique(faces, return_index=True, return_counts=True)
        sides = np.repeat(size, size)
        for step in range(1, int(size.max())):
            at = after[at[size > step]]
            size = size[size > step]
            turn[at] = step
        return turn, sides

    def read(self, key: Key, triangles: np.ndarray, shares: np.ndarray) -> np.ndarray:
        """What it carries of *key* on each of *triangles*, where its corners count by *shares*."""
        held = self.layers[key][triangles]
        none = np.isnan(held).any(axis=2)
        without = (none & (shares > 1e-3)).any(axis=1)
        value = np.einsum("ni,nik->nk", shares, np.nan_to_num(held))
        whole = np.linalg.norm(value, axis=1) if key == NORMALS else shares.sum(axis=1)
        value /= np.maximum(whole, 1e-300)[:, None]
        value[without] = np.nan
        return value

    @staticmethod
    def limit(limits: "SurfaceLimits", key: Key, same: bool) -> Optional[float]:
        """How far two may be apart in *key* and agree; ``None`` for one the limits leave unread. Two
        materials are one or are not, and what their limit holds is how much of the surface wears another."""
        if key == BROKEN:
            return 0.5
        given = limits.of(*key, same)
        return 0.5 if key == MATERIALS and given is not None else given

    @staticmethod
    def apart(key: Key, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """How far two rows of what *key* names are apart; ``inf`` where one of them has none."""
        wide = max(before.shape[-1], after.shape[-1])
        before, after = (SurfaceCarried.widened(rows, wide) for rows in (before, after))
        lacks = np.isnan(before).any(axis=-1), np.isnan(after).any(axis=-1)
        gap = np.nan_to_num(before) - np.nan_to_num(after)
        if key == NORMALS:  # by the chord, which tells small angles apart where a cosine does not
            far = np.degrees(2 * np.arcsin(np.minimum(np.linalg.norm(gap, axis=-1) / 2, 1.0)))
            return np.where(lacks[0] | lacks[1], 0.0, far)  # one of no direction is told as broken
        if key == BROKEN:  # what was so before is no fault
            return np.maximum(-gap[..., 0], 0.0)
        return np.where(lacks[0] & lacks[1], 0.0, np.where(lacks[0] | lacks[1], np.inf, np.abs(gap).max(axis=-1)))

    @staticmethod
    def widened(rows: np.ndarray, wide: int) -> np.ndarray:
        """*rows* of values, each *wide* numbers: a color of three gets its alpha.

        Raises:
            ValueError: They are not as wide, and are not colors.
        """
        if rows.shape[-1] == wide:
            return rows
        if (rows.shape[-1], wide) != (3, 4):
            raise ValueError(f"A value holds {rows.shape[-1]} numbers a corner here and {wide} there.")
        alpha = np.where(np.isnan(rows).any(axis=-1, keepdims=True), np.nan, 1.0)
        return np.concatenate([rows, alpha], axis=-1)

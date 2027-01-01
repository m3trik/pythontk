# !/usr/bin/python
# coding=utf-8
"""What :class:`~pythontk.geo_utils.deform_check.DeformCheck` stands on: a mesh as it deforms, and how far
apart two skins take a vertex."""

import math
from functools import cached_property
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from pythontk.core_utils.hierarchy_utils.hierarchy_matching import HierarchyMatching
from pythontk.core_utils.hierarchy_utils.hierarchy_path import HierarchyPath
from pythontk.geo_utils.deform_report import DeformTurn
from pythontk.geo_utils.surface_pins import SurfacePins


class Runs:
    """Rows kept in one list, each key's run after the one before."""

    @staticmethod
    def spread(starts: np.ndarray, counts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The places of every run in one list, and which run each is of."""
        run = np.repeat(np.arange(len(counts)), counts)
        return starts[run] + np.arange(len(run)) - np.repeat(np.cumsum(counts) - counts, counts), run

    @staticmethod
    def summed(keys: np.ndarray, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The rows of each key added up: ``(keys, sums)``, by key."""
        keys, back = np.unique(keys, return_inverse=True)
        back = back.reshape(-1)
        return keys, np.stack([np.bincount(back, column, len(keys)) for column in rows.T], axis=1)

    @staticmethod
    def greatest(points: np.ndarray, values: np.ndarray) -> np.ndarray:
        """The row of the greatest value of each point, by point."""
        order = np.lexsort((-values, points))
        return order[np.unique(points[order], return_index=True)[1]]


class DeformedMesh:
    """One ``DeformReading``, as the check asks it."""

    def __init__(self, reading: Any):
        self.labels, self.skin = [str(label) for label in reading.poses], reading.skin
        if not self.labels:
            raise ValueError("A mesh is read in one pose at least.")
        poses = [np.asarray(p, dtype=float).reshape(-1, 3) for p in reading.poses.values()]
        if any(len(p) != len(poses[0]) for p in poses):
            raise ValueError("It has other vertices in another pose.")
        self.poses = np.stack(poses)
        self.rest, self.count = self.poses[0], self.poses.shape[1]
        rows = np.asarray(reading.triangles, dtype=np.int64).reshape(-1, 3)
        faces = np.arange(len(rows)) if reading.of_face is None else np.asarray(reading.of_face, dtype=np.int64)
        #: Each face with each vertex of it, however it is cut into triangles.
        self.faces = np.unique(np.repeat(faces, 3) * self.count + rows.reshape(-1))
        finite = np.isfinite(self.poses).all(axis=(0, 2))
        if self.skin is not None:
            self.vertices = np.asarray(self.skin.vertices, dtype=np.int64)
            self.which = np.asarray(self.skin.which, dtype=np.int64)
            self.weights = np.asarray(self.skin.weights, dtype=float)
            #: Where each influence turns, ``(m, j, 3)``: a table a mesh, and which each vertex is of.
            self.pivots = np.asarray(self.skin.pivots, dtype=float)
            if self.pivots.ndim < 3:
                self.pivots = self.pivots.reshape(1, len(self.skin.influences), 3)
            self.mesh = np.zeros(self.count, np.int64) if self.skin.mesh is None else np.asarray(self.skin.mesh)
            #: How much of each vertex dual quaternions blend.
            self.dual = np.broadcast_to(np.asarray(self.skin.dual, dtype=float), self.count)
            sound = np.isfinite(self.weights)
            if self.skin.alone is not None:
                sound = sound & np.isfinite(np.asarray(self.skin.alone, dtype=float).reshape(-1, 3)).all(axis=1)
            # A pivot that is not may be of an influence that all the others hang under.
            sound = sound & np.isfinite(self.pivots).all(axis=(1, 2))[self.mesh[self.vertices]]
            finite[self.vertices[~sound]] = False
            finite &= np.isfinite(self.dual)
            self.weights = np.where(sound, self.weights, 0.0)
        #: The vertices with a place, or a weight, that is no number.
        self.broken = np.flatnonzero(~finite).tolist()
        self.rows = rows[finite[rows].all(axis=1)]
        #: The vertices of its surface.
        self.used = np.unique(self.rows)
        seen = np.abs(self.poses[:, self.used])
        #: How far apart two places can read in single precision, in any of the poses, and be one.
        self.near = 4 * 2.0**-23 * float(seen.max(initial=0.0))
        self.moves = float(np.abs(self.poses[:, self.used] - self.rest[self.used]).max(initial=0.0)) > self.near
        if self.skin is not None:
            #: The weights by vertex: those of vertex v are ``entries[starts[v]:starts[v + 1]]``.
            self.entries = np.argsort(self.vertices, kind="stable")
            self.starts = np.searchsorted(self.vertices[self.entries], np.arange(self.count + 1))

    @cached_property
    def pins(self) -> SurfacePins:
        return SurfacePins(self.rest[self.rows])

    @cached_property
    def alone(self) -> np.ndarray:
        """Where each weight's influence alone puts its vertex, in the first pose."""
        given = self.skin.alone
        return self.rest[self.vertices] if given is None else np.asarray(given, dtype=float).reshape(-1, 3)

    @cached_property
    def middles(self) -> np.ndarray:
        """Where each influence turns, and the middle of the surface it holds, ``(j, 6)``: by how much of it
        each vertex has, so that another number of them says the same. No number for one that holds nothing."""
        a, b, c = (self.rest[self.rows[:, k]] for k in range(3))
        area = np.repeat(np.linalg.norm(np.cross(b - a, c - a), axis=1), 3)
        much = np.bincount(self.rows.reshape(-1), area, self.count)[self.vertices] * self.weights
        turns = self.pivots[self.mesh[self.vertices], self.which]
        at = np.nan_to_num(np.hstack([turns, self.rest[self.vertices]]), posinf=0.0, neginf=0.0)
        count = len(self.skin.influences)
        with np.errstate(invalid="ignore", divide="ignore"):
            held = np.stack([np.bincount(self.which, much * column, count) for column in at.T], axis=1)
            return held / np.bincount(self.which, much, count)[:, None]

    @cached_property
    def shared(self) -> np.ndarray:
        """Whether more than one influence holds each vertex: how they are blended is nothing to the others."""
        return np.bincount(self.vertices, self.weights > 1e-3, self.count) > 1

    def looks(self) -> np.ndarray:
        """Which way the surface looks at each vertex, in the first pose."""
        a, b, c = (self.rest[self.rows[:, k]] for k in range(3))
        cross = np.repeat(np.cross(b - a, c - a), 3, axis=0)
        return np.stack([np.bincount(self.rows.reshape(-1), cross[:, k], self.count) for k in range(3)], axis=1)

    def frames(self, triangles: np.ndarray) -> np.ndarray:
        """The axes of each triangle in each pose, as the rows of a matrix: ``(poses, n, 3, 3)``."""
        a, b, c = (self.poses[:, self.rows[triangles, k]] for k in range(3))
        x, z = b - a, np.cross(b - a, c - a)
        with np.errstate(invalid="ignore", divide="ignore"):
            x, z = (v / np.linalg.norm(v, axis=-1, keepdims=True) for v in (x, z))
        return np.nan_to_num(np.stack([x, np.cross(z, x), z], axis=-2))

    def unheld(self, sums: Optional[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Whether no influence holds each vertex, and whether its weights add up to more than *sums* off 1
        (``None`` for never); neither without a skin."""
        if self.skin is None:
            return np.zeros(self.count, dtype=bool), np.zeros(self.count, dtype=bool)
        total = np.bincount(self.vertices, self.weights, self.count)
        none = total <= 1e-6
        return none, ~none & (np.abs(total - 1) > (math.inf if sums is None else sums))

    def crowded(self, most: Optional[int]) -> Tuple[List[int], float]:
        """The vertices with more than *most* influences, and the most weight one loses when it is cut to
        its strongest."""
        if most is None or self.skin is None:
            return [], 0.0
        order = np.lexsort((-self.weights, self.vertices))
        vertices, weights = self.vertices[order], self.weights[order]
        over = (np.arange(len(order)) - np.searchsorted(vertices, vertices) >= most) & (weights > 1e-6)
        return np.unique(vertices[over]).tolist(), float(np.bincount(vertices[over], weights[over]).max(initial=0.0))

    def held_by(self, triangles: np.ndarray, shares: np.ndarray, only: Optional[Dict[int, str]]) -> Dict[str, int]:
        """How many of the places given each influence of *only* holds, by the name given there; every one
        of the skin where ``None``."""
        if only is None:
            short = HierarchyPath.shortest(self.skin.influences)
            only = {i: short[name] for i, name in enumerate(self.skin.influences)}
        spots, corners = np.nonzero(shares > 1e-6)
        vertices = self.rows[triangles[spots], corners]
        at, of = Runs.spread(self.starts[vertices], self.starts[vertices + 1] - self.starts[vertices])
        entries = self.entries[at]
        asked = np.isin(self.which[entries], list(only)) & (self.weights[entries] > 1e-6)
        pairs = np.unique(np.stack([self.which[entries[asked]], spots[of[asked]]]), axis=1)[0]
        held: Dict[str, int] = {}
        for i, n in zip(*(part.tolist() for part in np.unique(pairs, return_counts=True))):
            held[only[i]] = held.get(only[i], 0) + n
        return held


class SkinPair:
    """Two skins, and how far a vertex of the second would be from where the first takes its place, with one
    influence turned about whichever axis shows it most.

    Turning an influence moves what it and all under it hold by twice the sine of half the turn times
    ``sum(w (q - pivot))`` over them, ``q`` being where each alone puts the vertex. So no pose is made: the
    length of the difference of the two sums is how far off the vertex would be. That is exact for a linear
    skin; one of dual quaternions is within a few percent of it.

    Parameters:
        old: The original.
        new: The changed mesh.
        near: How far apart an influence and one of another name may turn and be one.
        degrees: How far each is turned; ``None`` for not at all.
    """

    #: The most rows opened up at a time: one for each influence a vertex moves with.
    _ROWS = 1_000_000

    def __init__(self, old: DeformedMesh, new: DeformedMesh, near: float, degrees: Optional[float]):
        self._old, self._new, self._turn = old, new, 2 * math.sin(math.radians(degrees or 0) / 2)
        paths = [[str(name) for name in mesh.skin.influences] for mesh in (old, new)]
        same = dict(HierarchyMatching.pair_by_tail(*paths))
        renamed = self._renamed(same, near)
        same.update(renamed)
        back = {theirs: mine for mine, theirs in same.items()}
        count = len(paths[0])
        own = [i for i in range(len(paths[1])) if i not in back]
        #: The place of each influence of either skin among those of both.
        places = {**back, **{i: count + k for k, i in enumerate(own)}}
        self._place = [np.arange(count), np.array([places[i] for i in range(len(paths[1]))], dtype=np.int64)]
        listed = paths[0] + [paths[1][i] for i in own]
        short = HierarchyPath.shortest(listed)
        self.names = [short[name] for name in listed]
        shown = HierarchyPath.shortest(paths[1])
        #: Influences of the first in the second by another name: the two names.
        self.renamed = {self.names[mine]: shown[paths[1][theirs]] for mine, theirs in renamed.items()}
        #: Those not in it at all: ``{place in the first: name}``.
        self.missing = {i: self.names[i] for i in range(count) if i not in same}
        # Each turns about its own side's place; one the other side lacks, about the one there is.
        self._pivots, self._lacks = [], np.ones((2, len(listed)), dtype=bool)
        above = np.full(len(listed), -1)
        for side, mesh in ((1, new), (0, old)):  # what hangs under what is the original's word
            place, parents = self._place[side], np.asarray(mesh.skin.parents, dtype=np.int64)
            pivots = np.zeros((len(mesh.pivots), len(listed), 3))
            pivots[:, place] = mesh.pivots
            self._pivots.insert(0, pivots)
            self._lacks[side, place] = False
            above[place] = np.where(parents >= 0, place[parents], -1) if len(place) else above[place]
        above = above.tolist()
        chains = []  # each, and every one it hangs under
        for i in range(len(listed)):
            chain = []
            while i >= 0 and i not in chain:
                chain.append(i)
                i = above[i]
            chains.append(chain)
        self._chains = np.array([i for chain in chains for i in chain], dtype=np.int64)
        self._long = np.array([len(chain) for chain in chains], dtype=np.int64)
        self._first = np.cumsum(self._long) - self._long
        #: How many rows each vertex opens up to, on either side.
        self._opens = [
            np.bincount(mesh.vertices, self._long[place[mesh.which]], mesh.count)
            for mesh, place in zip((old, new), self._place)
        ]
        paired = np.array(sorted(same.items()), dtype=np.int64).reshape(-1, 2)
        turns = old.middles[paired[:, 0], :3], new.middles[paired[:, 1], :3]
        #: Where those that hold something in both turn, on either side: ``(j, 3)`` each.
        self.turns_at = tuple(at[np.isfinite(np.hstack(turns)).all(axis=1)] for at in turns)

    def _renamed(self, same: Dict[int, int], near: float) -> Dict[int, int]:
        """Of the influences no name pairs, those that turn at one place; of several there, the two that are
        each the nearest to what the other holds. What they hold is compared as a pair's is."""
        mine = [i for i in range(len(self._old.skin.influences)) if i not in same]
        theirs = [i for i in range(len(self._new.skin.influences)) if i not in set(same.values())]
        if not mine or not theirs:
            return {}
        apart = self._old.middles[mine][:, None] - self._new.middles[theirs][None]
        turn, hold = np.linalg.norm(apart[..., :3], axis=2), np.linalg.norm(apart[..., 3:], axis=2)
        gaps = np.where(turn <= near, hold, np.inf)  # so is one that holds nothing
        nearest = gaps.argmin(axis=1)
        return {
            mine[i]: theirs[j] for i, j in enumerate(nearest) if gaps[i, j] < np.inf and gaps[:, j].argmin() == i
        }

    def _pivots_of(self, points: np.ndarray, triangles: np.ndarray, turned: np.ndarray) -> List[np.ndarray]:
        """Where each of *turned* turns, a row a point: to its place on the original, and to it."""
        meshes = self._old.mesh[self._old.rows[triangles, 0]], self._new.mesh[points]
        both = [pivots[mesh, turned] for pivots, mesh in zip(self._pivots, meshes)]
        for side in (0, 1):
            both[side] = np.where(self._lacks[side, turned][:, None], both[1 - side], both[side])
        return both

    def _parts(self, points: np.ndarray, triangles: np.ndarray) -> Iterator[slice]:
        """Those measured at a time."""
        opens = np.cumsum(self._opens[1][points] + self._opens[0][self._old.rows[triangles]].sum(axis=1))
        steps = np.arange(1, int(opens[-1]) // self._ROWS + 1) * self._ROWS if len(opens) else []
        ends = np.unique(np.r_[0, np.searchsorted(opens, steps, side="right"), len(points)]).tolist()
        yield from (slice(*ends_) for ends_ in zip(ends, ends[1:]))

    def _sums(self, points: np.ndarray, triangles: np.ndarray, shares: np.ndarray):
        """*points* are vertices of the second mesh, each at the place given of the first: ``(point, influence,
        what the second holds of it, what the first does)``, and ``(point, influence turned, how far off)``."""
        old, new, count = self._old, self._new, len(self.names)
        spot, rows = new.rest[points], old.rows[triangles]
        target, corner = np.nonzero(shares > 0)
        corners = old.rest[rows[target, corner]]
        told = []
        # What holds the vertex, and what holds its place, which may lie between three: each influence is taken to
        # put that as far from where it stands as it puts the three. How far these stand from it is kept beside.
        bow = corners - np.einsum("ni,nik->nk", shares, old.rest[rows])[target]
        for side, vertices, scale, row, stood, beside, sign in (
            (1, points, np.ones(len(points)), np.arange(len(points)), spot, np.zeros((len(points), 3)), 1),
            (0, rows[target, corner], shares[target, corner], target, corners, bow, -1),
        ):
            mesh = (old, new)[side]
            at, of = Runs.spread(mesh.starts[vertices], mesh.starts[vertices + 1] - mesh.starts[vertices])
            entries = mesh.entries[at]
            weights = mesh.weights[entries] * scale[of]
            held = np.zeros((len(entries), 8))
            held[:, :3] = (mesh.alone[entries] - stood[of]) * (sign * weights)[:, None]
            held[:, 3 + side] = weights
            held[:, 5:] = beside[of] * (sign * weights)[:, None]
            told.append((row[of] * count + self._place[side][mesh.which[entries]], held))
        key, held = Runs.summed(*(np.concatenate(part) for part in zip(*told)))
        point, which = key // count, key % count
        at, of = Runs.spread(self._first[which], self._long[which])
        key, moved = Runs.summed(point[of] * count + self._chains[at], held[of])
        row, turned = key // count, key % count
        old_arm, new_arm = (spot[row] - at for at in self._pivots_of(points[row], triangles[row], turned))
        off = moved[:, :3] + new_arm * moved[:, 4:5] - old_arm * moved[:, 3:4]
        # A vertex made on a face goes as the weights there would take it, or stays on the face as that bends.
        far = np.minimum(np.linalg.norm(off, axis=1), np.linalg.norm(off + moved[:, 5:], axis=1))
        return (point, which, held[:, 4], held[:, 3]), (row, turned, self._turn * far)

    def worst(self, points: np.ndarray, triangles: np.ndarray, shares: np.ndarray) -> np.ndarray:
        """How far off the worst turn leaves each point."""
        out = np.zeros(len(points))
        for part in self._parts(points, triangles) if self._turn else ():
            _held, (row, _turned, far) = self._sums(points[part], triangles[part], shares[part])
            np.maximum.at(out[part], row, far)
        return out

    def told(self, points, triangles, shares, limit, percent: float) -> Tuple[float, List[DeformTurn], np.ndarray]:
        """How far off the worst turn leaves any point; those past *limit* (one a point), by the influence that
        lost the most of each; and which points they are. *percent* is what a distance is multiplied by."""
        worst = self.worst(points, triangles, shares)
        beyond = worst > limit
        most, worst = float(worst.max(initial=0.0)) * percent, worst[beyond] * percent
        points, triangles, shares = points[beyond], triangles[beyond], shares[beyond]
        shown, blamed, took = (np.full(len(points), -1) for _ in range(3))
        held = np.zeros((2, len(points)))
        for part in self._parts(points, triangles):
            (point, which, now, was), (row, turned, far) = self._sums(points[part], triangles[part], shares[part])
            shown[part] = turned[Runs.greatest(row, far)]  # every one has one
            for sides, gain in ((blamed, was - now), (took, now - was)):
                rows = np.flatnonzero(gain > 1e-3)
                rows = rows[Runs.greatest(point[rows], gain[rows])]
                sides[part.start + point[rows]] = which[rows]
            blamed[part] = np.where(blamed[part] >= 0, blamed[part], took[part])
            its = which == blamed[part][point]
            for much, side in zip((was, now), held):
                side[part] = np.bincount(point[its], much[its], part.stop - part.start)
        pivots = np.linalg.norm(np.subtract(*self._pivots_of(points, triangles, shown)), axis=1) * percent
        out = []
        for blame in dict.fromkeys(blamed.tolist()):
            rows = np.flatnonzero(blamed == blame)
            i = rows[worst[rows].argmax()]
            out.append(
                DeformTurn(
                    influence=self._name(blame),
                    turned=self._name(shown[i]),
                    percent=float(worst[i]),
                    vertex=int(points[i]),
                    was=float(held[0, i]),
                    now=float(held[1, i]),
                    gained=self._name(took[i]),
                    pivot=float(pivots[i]),
                    vertices=points[rows].tolist(),
                )
            )
        return most, sorted(out, key=lambda t: -t.percent), beyond

    def _name(self, place: int) -> str:
        return self.names[place] if place >= 0 else ""

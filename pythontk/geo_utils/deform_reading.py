# !/usr/bin/python
# coding=utf-8
"""What an application or a file hands :class:`~pythontk.geo_utils.deform_check.DeformCheck`: a mesh as it
deforms, and what holds it."""

from collections import Counter
from typing import Mapping, NamedTuple, Optional, Sequence, Union

import numpy as np

from pythontk.geo_utils._deform_skins import Runs
from pythontk.geo_utils.surface_pins import SurfacePins


class DeformSkin(NamedTuple):
    """What holds a mesh, as its application or its file has it."""

    #: Their names, or paths, ``|`` between the parts.
    influences: Sequence[str]
    #: One row a weight: the vertex, the influence (its place above), how much.
    vertices: Sequence[int]
    which: Sequence[int]
    weights: Sequence[float]
    #: Where each influence turns, ``(j, 3)``, in the first pose; or ``(m, j, 3)`` for several meshes, to
    #: each of which it may turn elsewhere (:attr:`mesh`).
    pivots: Sequence[Sequence[float]]
    #: The place above of what each influence hangs under; -1 for none.
    parents: Sequence[int]
    #: One row a weight: where its influence alone puts its vertex in the first pose (:meth:`alone_at`).
    #: ``None``: where the vertex stands, which is so at the bind pose; a bind made elsewhere then shows
    #: in the poses only.
    alone: Optional[np.ndarray] = None
    #: How much of each vertex is blended by dual quaternions, one for all or one a vertex: 0 is linear.
    dual: Union[float, Sequence[float]] = 0.0
    #: The mesh each vertex is of, where :attr:`pivots` has a table for each.
    mesh: Optional[Sequence[int]] = None

    @staticmethod
    def alone_at(points, carriers, vertices, which) -> np.ndarray:
        """Where each weight's influence alone puts its vertex: :attr:`alone`.

        Parameters:
            points: The mesh before its skin, ``(n, 3)``.
            carriers: What each influence does to it in the first pose, ``(j, 4, 4)``, for column vectors:
                its matrix, times the inverse of its bind, times where the mesh stood when bound.
            vertices: One a weight.
            which: The influence of each weight.
        """
        carriers, points = np.asarray(carriers, dtype=float)[which], np.asarray(points, dtype=float)[vertices]
        return np.einsum("nij,nj->ni", carriers[:, :3, :3], points) + carriers[:, :3, 3]

    def carried(self, stands, triangles, points, rows) -> "DeformSkin":
        """What holds the vertices an edit made after this skin (a cut, a smoothing): each by the weights of
        its place on the mesh the skin holds.

        Parameters:
            stands: Where the vertices of that mesh are, ``(n, 3)``, in the first pose.
            triangles: Its own, ``(m, 3)``.
            points: Where the vertices the edit left are, ``(k, 3)``.
            rows: Their triangles.
        """
        stands, triangles = np.asarray(stands, dtype=float), np.asarray(triangles)
        pins = SurfacePins(stands[triangles]).pin_mesh(points, rows)
        spot, corner = np.nonzero((pins.shares > 0) & (pins.triangles >= 0)[:, None])
        whose, share = triangles[pins.triangles[spot], corner], pins.shares[spot, corner]
        vertices, count = np.asarray(self.vertices), len(self.influences)
        order = np.argsort(vertices, kind="stable")
        starts = np.searchsorted(vertices[order], np.arange(len(stands) + 1))
        at, of = Runs.spread(starts[whose], starts[whose + 1] - starts[whose])
        entries = order[at]
        much = np.asarray(self.weights, dtype=float)[entries] * share[of]
        alone = stands[vertices] if self.alone is None else np.asarray(self.alone, dtype=float)
        key = spot[of] * count + np.asarray(self.which)[entries]
        key, held = Runs.summed(key, np.c_[alone[entries] * much[:, None], much])
        spot, much = key // count, held[:, 3]
        off = np.asarray(points, dtype=float) - pins.read(stands[triangles])
        corners = triangles[pins.triangles]
        return self._replace(
            vertices=spot,
            which=key % count,
            weights=much,
            alone=held[:, :3] / much[:, None] + off[spot],
            dual=self.dual if np.ndim(self.dual) == 0 else (np.asarray(self.dual)[corners] * pins.shares).sum(axis=1),
            mesh=None if self.mesh is None else np.asarray(self.mesh)[corners[:, 0]],
        )


class DeformReading(NamedTuple):
    """A mesh as it deforms."""

    #: ``(m, 3)``, by vertex.
    triangles: np.ndarray
    #: Where its vertices stand, ``(n, 3)``, by the name of each pose. The two meshes are matched in the
    #: first, so it is one where they lie on each other.
    poses: Mapping[str, np.ndarray]
    skin: Optional[DeformSkin] = None
    #: The face each triangle is of; without it a face cut otherwise is another face.
    of_face: Optional[np.ndarray] = None

    @classmethod
    def joined(cls, readings: Sequence["DeformReading"]) -> "DeformReading":
        """Several meshes read as one, their vertices and faces numbered on from the one before: the parts
        of a character, against the whole. Influences of one name are one, which may turn elsewhere to each
        mesh; of one name in one skin, they are one each."""
        if len(readings) == 1:
            return readings[0]
        labels = list(readings[0].poses)
        if not labels or any(list(r.poses) != labels for r in readings):
            raise ValueError("Meshes read as one are read in the same poses, one at least.")
        counts = [len(r.poses[labels[0]]) for r in readings]
        starts = np.cumsum([0, *counts[:-1]])
        faces, first = [], 0
        for r in readings:
            own = np.arange(len(r.triangles)) if r.of_face is None else np.asarray(r.of_face)
            faces.append(own + first)
            first += int(own.max(initial=-1)) + 1
        return cls(
            np.concatenate([np.asarray(r.triangles).reshape(-1, 3) + start for r, start in zip(readings, starts)]),
            {label: np.concatenate([r.poses[label] for r in readings]) for label in labels},
            cls._one_skin(readings, labels[0], counts, starts),
            np.concatenate(faces),
        )

    @staticmethod
    def _one_skin(readings, first: str, counts, starts) -> Optional[DeformSkin]:
        """What holds the meshes of :meth:`joined`, as many vertices each and from those numbers on."""
        places, above, tables, rows = {}, {}, [], []
        for mesh, r in enumerate(readings):
            own = r.skin
            if own is None:
                continue
            seen, mine = Counter(), []
            for name in own.influences:
                mine.append(places.setdefault((name, seen[name]), len(places)))
                seen[name] += 1
            mine = np.array(mine, dtype=np.int64)
            for place, parent in zip(mine.tolist(), own.parents):
                if parent >= 0:
                    above.setdefault(place, int(mine[parent]))
            tables.append((mesh, mine, np.asarray(own.pivots, dtype=float).reshape(-1, 3)))
            vertices = np.asarray(own.vertices, dtype=np.int64)
            alone = np.asarray(r.poses[first])[vertices] if own.alone is None else np.asarray(own.alone)
            which = mine[np.asarray(own.which, dtype=np.int64)]
            rows.append((vertices + starts[mesh], which, np.asarray(own.weights), alone.reshape(-1, 3)))
        if not tables:
            return None
        pivots = np.zeros((len(readings), len(places), 3))
        for _mesh, mine, where in reversed(tables):  # to a mesh it does not hold it turns as to the first it does
            pivots[:, mine] = where
        for mesh, mine, where in tables:
            pivots[mesh, mine] = where
        vertices, which, weights, alone = (np.concatenate(part) for part in zip(*rows))
        dual = [np.broadcast_to(0.0 if r.skin is None else r.skin.dual, n) for r, n in zip(readings, counts)]
        return DeformSkin(
            [name for name, _again in places],
            vertices,
            which,
            weights,
            pivots,
            [above.get(place, -1) for place in range(len(places))],
            alone,
            np.concatenate(dual),
            np.repeat(np.arange(len(readings)), counts),
        )

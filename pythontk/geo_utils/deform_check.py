# !/usr/bin/python
# coding=utf-8
"""``DeformCheck``: whether a changed mesh still deforms as the one it was made from.

A tool that copies weights, rebinds, reduces, splits, converts or sends a skinned mesh through a file
asks the same question of its result, and this is the one place it is answered. Each vertex is pinned to
its place on the original's surface, by its number where the faces are the same, else by where it stands
(like parts that a join lists in another order have the same faces and each other's numbers, so those are
told by place), and has to go where that place goes. How far a surface lies from another would not show it:
a twist slides a skin along itself. It is read two ways:

- **The weights, without any pose**: how far each vertex would be off with any one influence turned. A few
  frames of a scene bend a few joints a little, and miss a wrong weight on the others.
- **The poses given**: where the vertices are, frame by frame. They show what is no weight: another
  skinning method, a shape or a deformer lost, a bind made elsewhere.

A mesh that went elsewhere as one with its influences, turned, mirrored or in another unit, deforms as it
did, so it is compared as if it had stayed; past the limit ``reach`` it is said to stand aside instead. One
that was turned onto itself while they stayed is held by others at each place, and that is told.

Beside them, each a fault of its own: influences lost or renamed, vertices blended by another method, no skin,
vertices no influence holds, weights that do not add up to 1, more influences than an engine takes. Each
is held to a limit of the caller's (:class:`~pythontk.geo_utils.deform_report.DeformLimits`), and what
passes one is an :class:`~pythontk.core_utils.operation_catalog.outcome.Issue`. Plain values in and out,
from any application or file.

What it does not say: how the mesh goes in a pose nobody gave, for what is no weight (a shape that fires
at a bend, cloth); what hangs under what (a joint taken off its parent holds what it held, and the original's
word is taken for the rest); whether the surface itself is right (``ShapeCheck``); whether the joints move as
they did (``MotionCheck``); whether the original's own skin was good.

Weighed before it was written: ``ShapeCheck`` does not see a surface slide along itself, ``MotionCheck``
compares objects and not vertices, and the mesh comparisons applications have ask for one numbering and know
no skin.
"""

import math
from functools import partial
from typing import Callable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from pythontk.core_utils.cancel_scope import CancelScope
from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.geo_utils._deform_skins import DeformedMesh, SkinPair
from pythontk.geo_utils.deform_reading import DeformReading
from pythontk.geo_utils.deform_report import DeformLimits, DeformReport, DeformStray
from pythontk.geo_utils.pointcloud import PointCloud
from pythontk.math_utils._math_utils import MathUtils


#: As it stands alone; frames; or what poses it, by name (:meth:`DeformCheck.through`).
Poses = Union[None, Sequence[float], Mapping[str, Callable[[], None]]]
#: An application's reader (:meth:`DeformCheck.read_by`).
Reader = Callable[[Sequence, Poses], Sequence[DeformReading]]
#: Takes points elsewhere.
Move = Callable[[np.ndarray], np.ndarray]


class DeformCheck(HelpMixin):
    """A mesh as it deforms, read once, to hold any number of changed ones to (:meth:`compare`).

    Parameters:
        reading: The original.
        asked: The poses it was read in, as :meth:`through` takes them, for :meth:`compare_by`.

    Raises:
        ValueError: It has no pose, or no surface.

    Example:
        >>> points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]])
        >>> held = DeformSkin(["hip", "knee"], [0, 1, 2, 3], [0, 0, 1, 1], [1.0] * 4, [[0, 0, 0], [0, 1, 0]], [-1, 0])
        >>> square = DeformReading([[0, 1, 2], [0, 2, 3]], {"rest": points}, held)
        >>> wrong = square._replace(skin=held._replace(which=[0, 0, 0, 1]))
        >>> DeformCheck(square).compare(wrong).issues[0].location
        'knee'
    """

    #: A place this near a vertex, as a share of the size, may be the one it stands on as well as the
    #: nearest is. At 5e-4 a lip begins to pass for the other.
    BESIDE = 2e-4
    #: A vertex this near another's place, as a share of how far it is from its own, stands there: it may have
    #: traded with it.
    TRADED = 0.05
    #: The vertices measured at a time, and those asked before all of a mesh is.
    _CHUNK, _SAMPLE = 20_000, 1_000

    def __init__(self, reading: DeformReading, asked: Poses = None):
        self._original = DeformedMesh(reading)
        self.asked = asked
        self.poses = self._original.labels
        #: Its box's diagonal, which every percent is of.
        self.size = self._original.pins.size
        #: How many vertices its surface has.
        self.count = len(self._original.used)
        if not self.size:
            raise ValueError("The original has no surface, or none whose places and pivots are numbers.")

    # --- read by an application --------------------------------------------------------------------
    @classmethod
    def read_by(cls, read: Reader, objects, poses: Poses = None) -> "DeformCheck":
        """The check of an application's *objects*.

        Parameters:
            read: Its reader: takes several groups of objects and the poses, and gives the
                ``DeformReading`` of each group, all in one go, so that what poses them is called once.
            objects: The original's, as *read* takes a group.
            poses: As :meth:`through` takes them.
        """
        poses = cls._listed(poses)
        return cls(*read([objects], poses), poses)

    @classmethod
    def compare_by(
        cls, read: Reader, objects, original, limits: Optional[DeformLimits] = None, poses: Poses = None
    ) -> DeformReport:
        """Whether an application's *objects* deform as *original* does, a check of it (:meth:`read_by`) or
        its objects: :meth:`compare`, the changed side read in the original's poses unless others are given.

        Raises:
            ValueError: *original* was read in poses that were called, and none are given: the last of them
                still stands, so how the mesh stands is not what it was.
        """
        if isinstance(original, cls):
            if poses is None and isinstance(original.asked, Mapping) and original.asked:
                raise ValueError("Put the rig back as it stood when the original was read, and give the poses again.")
            (reading,) = read([objects], original.asked if poses is None else cls._listed(poses))
        else:
            before, reading = read([original, objects], cls._listed(poses))
            original = cls(before)
        return original.compare(reading, limits)

    @staticmethod
    def _listed(poses: Poses) -> Poses:
        """*poses* to keep, and to go through again."""
        return poses if poses is None else dict(poses) if isinstance(poses, Mapping) else list(poses)

    @staticmethod
    def through(poses: Poses, go: Callable[[float], None]) -> Iterator[str]:
        """Takes a mesh from pose to pose, for whoever reads one: the name of each, while it stands in it.

        Parameters:
            poses: Frames; or ``{name: what poses it}``, called one after another once it is read as it
                stands; ``None`` for as it stands alone.
            go: Takes the scene to a frame.
        """
        if poses is None or isinstance(poses, Mapping):
            yield "as it stands"
            for name, pose in (poses or {}).items():
                pose()
                yield name
            return
        if not len(poses):
            raise ValueError("No frame to read it at.")
        for frame in poses:
            CancelScope.check()  # Esc on a panel's armed scope
            go(frame)
            yield f"frame {frame:g}"

    def compare(self, reading: DeformReading, limits: Optional[DeformLimits] = None) -> DeformReport:
        """Whether the mesh of *reading* goes where the original does.

        Parameters:
            reading: The changed mesh, in as many poses, compared in order.
            limits: How much of each fault may be; :class:`DeformLimits` by default.

        Raises:
            ValueError: Another number of poses.
        """
        limits, old, new = limits or DeformLimits(), self._original, DeformedMesh(reading)
        if len(new.labels) != len(old.labels):
            raise ValueError(f"It is read in {len(new.labels)} poses, the original in {len(old.labels)}.")
        skins, stood, same = self._skins(new, limits), new, self._same_faces(new)
        back = self._way_back(new, skins, same, limits)
        if not self._stands(new, back, same, limits):
            return self._read(new, None, limits, "", stood, back, *([np.zeros(0, dtype=np.int64)] * 4))
        if back:
            new = DeformedMesh(self._moved(reading, back))
            skins = self._skins(new, limits)
        others = self._renumbered(new) if same else np.ones(new.count, dtype=bool)
        ways = [] if others.all() else [(self._numbered(new, limits), ~others)]
        if others.any() or not ways:
            ways.append((self._placed(new, skins, limits), others))
        rows = [[part[whose[way[0]]] for part in way] for way, whose in ways]
        pinned = [np.concatenate(both) for both in zip(*rows)]
        matched = "" if not len(pinned[0]) else "place" if others.any() else "number"
        return self._read(new, skins if matched else None, limits, matched, stood, back, *pinned)

    def _skins(self, new: DeformedMesh, limits: DeformLimits) -> Optional[SkinPair]:
        old = self._original
        return SkinPair(old, new, 1e-3 * self.size, limits.degrees) if old.skin and new.skin else None

    # --- where it stands ---------------------------------------------------------------------------
    def _same_faces(self, new: DeformedMesh) -> bool:
        return new.count == self._original.count and np.array_equal(new.faces, self._original.faces)

    def _way_back(self, new: DeformedMesh, skins: Optional[SkinPair], same: bool, limits) -> Optional[Move]:
        """What takes *new* back to where the original stands, if it left it with its influences as one: moved,
        turned, mirrored or made larger. ``None`` where it did not. The numbers say it where the faces are the
        *same*; else the influences do, which on one line say only where they were moved to."""
        pins, spots = self._original.pins, new.rest[new.used]
        was, now = skins.turns_at if skins else (np.zeros((0, 3)),) * 2
        if not len(was) or np.linalg.norm(now - was, axis=1).max() <= self._far(limits.stray):
            return None
        here, due = self._numbers_places(new) if same else (now, was)
        nearest, way = 0.5, None  # not half as far off as where it stands now, or it never went
        for mirror in ((1, 1, 1), (-1, 1, 1)):
            fit = MathUtils.fit_similarity(here * mirror, due)
            size, turn, to, _off = fit or (1.0, np.eye(3), (due - here * mirror).mean(axis=0), 0.0)
            back = partial(self._take, by=size * np.asarray(turn) * mirror, to=np.asarray(to))
            if np.linalg.norm(back(now) - was, axis=1).max() > 1e-3 * self.size:
                continue
            if same:
                if np.median(np.linalg.norm(back(here) - due, axis=1)) <= 1e-3 * self.size:
                    return back
                continue
            off, still = (pins.pin(at).away for at in (back(spots), spots))
            on = np.minimum(off, still) <= self._far(limits.reach)  # what stands on the surface at all
            farthest = still[on].max(initial=0.0)
            if farthest and off[on].max() / farthest < nearest:  # three influences fit a mirror and a turn
                nearest, way = off[on].max() / farthest, back
        return way

    def _numbers_places(self, new: DeformedMesh) -> Tuple[np.ndarray, np.ndarray]:
        """Where each vertex of the surface stands, and where the original's of its number does."""
        both = np.intersect1d(new.used, self._original.used)
        return new.rest[both], self._original.rest[both]

    @staticmethod
    def _take(points: np.ndarray, by: np.ndarray, to: np.ndarray) -> np.ndarray:
        return np.asarray(points, dtype=float) @ by.T + to

    @staticmethod
    def _moved(reading: DeformReading, back: Move) -> DeformReading:
        skin = reading.skin
        alone = None if skin.alone is None else back(np.reshape(skin.alone, (-1, 3)))
        poses = {name: back(np.reshape(points, (-1, 3))) for name, points in reading.poses.items()}
        return reading._replace(poses=poses, skin=skin._replace(pivots=back(skin.pivots), alone=alone))

    def _stands(self, new: DeformedMesh, back: Optional[Move], same: bool, limits: DeformLimits) -> bool:
        """Whether *new* stands where the original does: all of it that would if it went *back*, where it left
        with its influences; any of it, where the mesh alone did; and one with other faces is asked place by place."""
        reach = self._far(limits.reach)
        if reach == math.inf or not (back or same):
            return True
        if not back and (np.linalg.norm(np.subtract(*self._numbers_places(new)), axis=1) <= reach).any():
            return True

        def there(points: np.ndarray) -> np.ndarray:
            return self._original.pins.pin(points, within=reach).triangles >= 0

        spots = new.rest[new.used]
        return bool((there(spots) | ~there(back(spots))).all() if back else there(spots).any())

    # --- which place is whose ----------------------------------------------------------------------
    def _far(self, percent: Optional[float]) -> float:
        """A limit as a distance; what single precision cannot tell apart is never past it."""
        return math.inf if percent is None else percent / 100 * self.size + self._original.near

    def _renumbered(self, new: DeformedMesh) -> np.ndarray:
        """The vertices whose number is another's in the original, the faces being the same, as booleans: those
        of like parts that a join lists in another order, and of one that lies on its own places anew. Its
        influences did not go with it, so what holds each place is what counts."""
        old = self._original
        # What else changed with it, as rounded weights in a bent pose, may leave them a little off their places.
        off = self.TRADED * np.linalg.norm(new.rest - old.rest, axis=1)
        return PointCloud.traded(old.rest, new.rest, new.rows, np.maximum(off, 8 * max(old.near, new.near)), own=True)

    def _numbered(self, new: DeformedMesh, limits: DeformLimits) -> Tuple[np.ndarray, ...]:
        """Each vertex at the original's of its number: ``(vertices, triangles, shares, limit of each)``."""
        rows = self._original.rows
        triangle = np.full(new.count, -1, dtype=np.int64)
        triangle[rows.reshape(-1)[::-1]] = np.repeat(np.arange(len(rows)), 3)[::-1]
        points = new.used[triangle[new.used] >= 0]
        shares = (rows[triangle[points]] == points[:, None]).astype(float)
        shares /= shares.sum(axis=1, keepdims=True)
        return points, triangle[points], shares, np.full(len(points), self._far(limits.stray))

    def _placed(self, new: DeformedMesh, skins: Optional[SkinPair], limits: DeformLimits) -> Tuple[np.ndarray, ...]:
        """The same by place: of the places a vertex could be at, one that goes where it goes."""
        pins, points = self._original.pins, new.used
        found = pins.pin_mesh(new.rest, new.rows)
        points = points[(found.triangles[points] >= 0) & (found.away[points] <= self._far(limits.reach))]
        triangles, shares, away = (part[points] for part in found)
        spots = new.rest[points]
        corner = np.linalg.norm(pins.corners[triangles] - spots[:, None], axis=2).min(axis=1, initial=np.inf)
        limit = np.where(corner <= 8 * pins.near, self._far(limits.stray), self._far(limits.between))
        off = self._off(new, skins, points, triangles, shares)
        looks = new.looks()[points]
        looks *= np.where(np.einsum("ij,ij->i", looks, pins.ways[triangles]) < 0, -1, 1)[:, None]  # wound otherwise
        # Where shells touch, or a layer lies on another, the nearest may be the other's: one there that goes where
        # the vertex goes is its own. At the very spot any counts, whichever way it looks: a border looks nowhere.
        for look, near in (
            (looks, np.maximum(2 * away, self.BESIDE * self.size)),
            (None, np.full(len(points), 4 * pins.near)),
        ):
            doubted = np.flatnonzero(off > limit)
            if not len(doubted):
                break

            def follows(asked: np.ndarray, others: np.ndarray) -> np.ndarray:
                rows = doubted[asked]
                there = pins.shares(spots[rows], others)
                return self._off(new, skins, points[rows], others, there) <= limit[rows]

            def better() -> int:
                """Takes such a place for each of *doubted* that has one, and says how many do."""
                ways = None if look is None else look[doubted]
                again = pins.pin(spots[doubted], ways, within=near[doubted], keep=follows)
                has = again.triangles >= 0
                rows = doubted[has]
                triangles[rows], shares[rows], off[rows] = again.triangles[has], again.shares[has], 0
                return len(rows)

            if len(doubted) > 4 * self._SAMPLE:  # wrong all over: none of a sample has one, so none is looked for
                every, doubted = doubted, doubted[:: len(doubted) // self._SAMPLE]
                if not better():
                    continue
                doubted = every[off[every] > limit[every]]
            better()
        return points, triangles, shares, limit

    # --- how far off -------------------------------------------------------------------------------
    def _drift(self, new: DeformedMesh, points, triangles, shares) -> np.ndarray:
        """How far each vertex is, in each pose, from where its place on the original went, what it stands
        off by in the first taken along by the surface there: ``(poses, points)``."""
        old = self._original
        rows, out = old.rows[triangles], np.zeros((len(old.poses), len(points)))
        for first in range(0, len(points), self._CHUNK):
            part = slice(first, first + self._CHUNK)
            went = np.einsum("ni,pnik->pnk", shares[part], old.poses[:, rows[part]])
            off = new.rest[points[part]] - went[0]
            carried = np.broadcast_to(off, went.shape).copy()
            apart = np.flatnonzero(np.linalg.norm(off, axis=1) > old.pins.near)
            if len(apart):
                frames = old.frames(triangles[part][apart])
                carried[:, apart] = np.einsum("pnij,ni->pnj", frames, np.einsum("nij,nj->ni", frames[0], off[apart]))
            out[:, part] = np.linalg.norm(new.poses[:, points[part]] - went - carried, axis=2)
        return out

    def _off(self, new: DeformedMesh, skins: Optional[SkinPair], points, triangles, shares) -> np.ndarray:
        """The farthest each vertex is off, in a pose or with an influence turned."""
        posed = self._drift(new, points, triangles, shares).max(axis=0, initial=0.0)
        return np.maximum(posed, skins.worst(points, triangles, shares)) if skins else posed

    # --- all of it ---------------------------------------------------------------------------------
    def _apart(self, stood: DeformedMesh, back: Optional[Move], points, places) -> Tuple[float, int]:
        """How far the farthest is from where it is due, in percent of the size, and which it is: *points* from
        *places*, or where none is matched, all of it from where it goes *back* to, or from its numbers' places."""
        if not len(points) and (back or self._same_faces(stood)):
            points = stood.used
            places = back(stood.rest[points]) if back else self._original.rest[points]
        if not len(points):
            return 0.0, -1
        gaps = np.linalg.norm(stood.rest[points] - places, axis=1)
        return float(gaps.max()) * 100 / self.size, int(points[gaps.argmax()])

    def _blended(self, new: DeformedMesh, points, triangles, shares) -> Tuple[List[int], Tuple[int, float, float]]:
        """The vertices not blended as their places are: ``(vertices, (the worst, how much it was, and is))``."""
        old = self._original
        if not (old.skin and new.skin and len(points)):
            return [], (-1, 0.0, 0.0)
        now, was = new.dual[points], np.where(shares <= 1e-3, np.nan, old.dual[old.rows[triangles]])
        due = np.clip(now, np.nanmin(was, axis=1), np.nanmax(was, axis=1))
        off = np.where(new.shared[points], np.abs(now - due), 0.0)
        worst = off.argmax()
        return points[off > 0.01].tolist(), (int(points[worst]), float(due[worst]), float(now[worst]))

    def _read(self, new, skins, limits, matched: str, stood, back, points, triangles, shares, limit) -> DeformReport:
        old, percent = self._original, 100 / self.size
        stray, turned, turns, past = None, None, [], np.zeros(len(points), dtype=bool)
        shares = shares.reshape(-1, 3)
        if len(points):
            drift = self._drift(new, points, triangles, shares)
            over = np.nan_to_num(drift, nan=0.0) > limit
            pose, worst = np.unravel_index(int(np.nan_to_num(drift).argmax()), drift.shape)
            past = over.any(axis=0)
            stray = DeformStray(
                float(drift[pose, worst]) * percent,
                new.labels[pose],
                int(points[worst]),
                points[past].tolist(),
                [new.labels[i] for i in np.flatnonzero(over.any(axis=1))],
            )
        if skins and limits.degrees is not None:
            turned, turns, beyond = skins.told(points, triangles, shares, limit, percent)
            past = past | beyond
        (none, uneven), (none_before, uneven_before) = new.unheld(limits.sums), old.unheld(limits.sums)
        corners, there = old.rows[triangles], shares > 1e-6
        none = none[points] & ~(none_before[corners] | ~there).all(axis=1)
        uneven = uneven[points] & ~(uneven_before[corners] & there).any(axis=1)
        crowded, cut = new.crowded(limits.influences)
        blended, blends = self._blended(new, points, triangles, shares)
        return DeformReport(
            limits=limits,
            size=self.size,
            matched=matched,
            judged=len(points),
            new=np.setdiff1d(new.used, points).tolist(),
            apart=self._apart(stood, back, points, np.einsum("ni,nik->nk", shares, old.rest[corners])),
            aside=back is not None,
            stray=stray,
            turns=turns,
            turned=turned,
            past=points[past].tolist(),
            unweighted=points[none].tolist(),
            uneven=points[uneven].tolist(),
            crowded=crowded,
            cut=cut,
            lost=old.held_by(triangles, shares, skins.missing if skins else None) if old.skin else {},
            renamed=skins.renamed if skins else {},
            blended=blended,
            blends=blends,
            bound=new.skin is not None,
            moves=old.moves or new.moves,
            broken=new.broken,
        )

# !/usr/bin/python
# coding=utf-8
"""``PartReduction``: a combined mesh made lighter part by part, each held to its own form.

A reducer handed a whole mesh spends its triangles where its own measure of error is largest, and that
is no measure of what is seen: on a ceiling's 610 pipes, sleeves and hangers cut to a quarter, some pipes
kept 165 triangles of 432 while the hangers beside them were drawn to lines. Here each part (a shell of
its own) is made lighter alone, to the lightest form that is still that part, and what the level has
left over goes, one step at a time, to wherever it brings back most of the picture for the triangles
it takes (:meth:`PartReduction.level`): to a duct's sides long before a nut's.

- A part made of tubes loses whole loops and whole sides (``QuadThin``): the host dissolves the edges
  named, and nothing that stays moves. One parted along its hard edges or its UV seams, as an import
  brings it, is one part, and its wall and its caps lose the same sides.
- Any other is reduced by the host, in each of the ways it has (:class:`PartReduction`'s *trial*), and
  the one that holds the part best is kept: its shape, its silhouette, and the pictures on it, which may
  slip no further than the shape may stray (``UvSlip``). Of one application's two reducers, the first left a
  flat mat's picture 5 percent of its size off at half the triangles, the second none of it at a quarter.
- One that stands on another is asked too whether it still shows there, on that one as the level has
  it: a sleeve of five sides sinks into a pipe of twelve, and not into one of five. The rounder of the two
  that takes fewer triangles is made so.

What a part may lose is ``MeshReduction``'s to state (:meth:`MeshReduction.part_limits`), and a chain
of such levels is ``LodChain``'s. Plain arrays in and out; nothing here touches a scene.
"""

import heapq
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.file_utils.mesh_reduction import MeshReduction
from pythontk.geo_utils.quad_flow.thin import QuadThin
from pythontk.geo_utils.surface_parts import SurfaceParts
from pythontk.geo_utils.uv.slip import UvSlip
from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.triangle_tree import TriangleTree

#: A reduced part: its points, its triangles, and the pictures on it where the host tells them.
Geometry = Tuple[Any, ...]


class _Step(NamedTuple):
    """One lighter form of a part, and what it lost."""

    triangles: int
    #: How far it strays, or a picture on it slips, in percent of the part's size.
    strays: float
    #: How much of its silhouette is gone, in percent of it.
    thinned: float
    #: Its triangles, by its *points*; a tube's by the part's own vertices, with none of its own.
    rows: np.ndarray
    points: Optional[np.ndarray] = None
    #: How to make it: the edges to dissolve and the vertices that go with them, or the host's way and the
    #: count to ask of it.
    edges: Optional[np.ndarray] = None
    goes: Optional[np.ndarray] = None
    way: Optional[str] = None
    ask: int = 0


class _Copy(NamedTuple):
    """One part, of a form that others may have too."""

    #: Its number among the mesh's parts, its triangles, and its vertices, in order.
    part: int
    triangles: np.ndarray
    vertices: np.ndarray
    #: What lays the form's first part on it, as ``(rotation, translation)``.
    move: Tuple[np.ndarray, np.ndarray] = (np.eye(3), np.zeros(3))


class _Form:
    """The parts of one form, whose lighter forms are found once."""

    def __init__(self, copy: _Copy, points: np.ndarray, own: np.ndarray, joint: np.ndarray, whole: float):
        self.copies = [copy]
        self.whole, self.size = len(copy.triangles), float(np.linalg.norm(np.ptp(points, axis=0)))
        #: Its size, in percent of the mesh's.
        self.share = 100.0 * self.size / whole if whole > 0 else 0.0
        #: The first part's own vertices, its triangles by them, and the place each stands at: one for all
        #: that stand together along a split.
        self.points, self.own, self.joint = points, own, joint
        #: What is drawn on it, by corner (:meth:`PartReduction._look`).
        self.look: Optional[np.ndarray] = None
        #: The tube's own forms, and under them, or alone, the counts to ask of a host: the lightest first.
        self.ladder: List[Any] = []
        self.steps: Dict[int, Optional[_Step]] = {}
        #: What a trial is read against, made at the first: its surface, points on it, its silhouette, and the
        #: pictures on it.
        self.surface: Optional[TriangleTree] = None
        self.pictures: Optional[UvSlip] = None
        self.spots: Optional[np.ndarray] = None
        self.seen = 0.0

    @property
    def tube(self) -> bool:
        return bool(self.ladder) and not isinstance(self.ladder[-1], int)


class PartReduction(HelpMixin):
    """A combined mesh, and its lighter forms.

    Parameters:
        points: The mesh's vertices, ``(n, 3)``.
        triangles: Its triangles, by vertex.
        trial: ``trial(triangles, way, ask)``: the host's reduction of one part alone, the source's
            triangles named, to about *ask* triangles, as ``(points, triangles)`` in the same space, or
            ``(points, triangles, uvs)`` with the pictures it wears, as *uvs* and in their order: one
            that slips then counts as one that strays. The same each time it is asked the same; ``None``
            where that way cannot be taken.
        ways: The host's reducers, by the names *trial* takes.
        held: Edges no tube may lose, each as its two vertices: a UV seam, a border between materials.
        uvs: What pictures lie on the mesh, each as the ``(u, v)`` of every corner of every triangle,
            ``(m, 3, 2)``: a tube keeps the loops and sides without which one would slip, and any other
            part the triangles.
        colors: What it is painted with, the same way: a row of channels, 0 to 1, for every corner.

    Example:
        >>> level = PartReduction(points, triangles, trial, ("collapse",)).level(5000, thinning=25)
        >>> level.triangles, level.share
    """

    #: From one count asked of a host to the next, lighter by.
    STEP = 1.35
    #: The fewest triangles a closed part is reduced to by a host: a box's. With fewer it is a wedge, wide
    #: one way at one end and the other way at the other.
    BOX = 12
    #: Two parts whose vertices lie this near each other, once one is laid on the other, in
    #: shares of their size, are copies.
    PLAY = 1e-3
    #: And two pictures or colors that differ by no more than this, of their own extent, are the same.
    SAME = 0.01
    #: Two vertices this near each other stand together, in shares of the farthest one's distance from
    #: the origin: rounding, in single precision.
    TOGETHER = 1e-6
    #: How many heavier forms of a part are weighed at a time.
    AHEAD = 3

    class Level(NamedTuple):
        """A lighter form of the whole mesh (:meth:`PartReduction.level`)."""

        #: What it comes to.
        triangles: int
        #: The most of its limits any part takes up: 1 at them.
        share: float
        #: The source's edges to dissolve, each as its two vertices. A quad's cut is among them, whether or not
        #: the host has it.
        edges: List[Tuple[int, int]]
        #: The source's vertices that go once they are, each left between two edges.
        vertices: List[int]
        #: The parts for the host to reduce alone: ``(the source's triangles, the way, the count to ask)``.
        lone: List[Tuple[List[int], str, int]]

    def __init__(
        self,
        points: Any,
        triangles: Any,
        trial: Callable[[np.ndarray, str, int], Optional[Geometry]],
        ways: Sequence[str],
        held: Iterable[Sequence[int]] = (),
        uvs: Sequence[Any] = (),
        colors: Sequence[Any] = (),
    ):
        self.points = np.asarray(points, dtype=float).reshape(-1, 3)
        self.rows = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        self._trial, self._ways = trial, tuple(ways)
        self._uvs, self._colors = ([np.asarray(each, dtype=float) for each in drawn] for drawn in (uvs, colors))
        #: The part each triangle is of.
        self._of = np.zeros(len(self.rows), dtype=np.int64)
        self._forms: List[_Form] = []
        self._count = 0
        self._read(np.array([sorted(map(int, e)) for e in held], dtype=np.int64).reshape(-1, 2))
        #: The form each part has, and which of its copies it is.
        self._at = {copy.part: (k, i) for k, form in enumerate(self._forms) for i, copy in enumerate(form.copies)}
        self._places: Optional[List[Optional[SurfaceParts.Place]]] = None
        self._shown: Dict[Tuple, bool] = {}
        #: The parts left sunk at this level's limits, each with the form it and what it stands on had.
        self._sunk: Set[Tuple] = set()

    @property
    def parts(self) -> int:
        """How many parts the mesh has; 0 for one cut into loose faces, which has none to judge."""
        return len(self._at)

    @property
    def alone(self) -> List[np.ndarray]:
        """The parts the host is asked of (*trial*), each by its triangles: the first of every form that is not
        all tube."""
        return [form.copies[0].triangles for form in self._forms if form.ladder and isinstance(form.ladder[0], int)]

    # -------------------------------------------------------------- reading
    def _read(self, held: np.ndarray) -> None:
        """The mesh's parts, by form."""
        if not len(self.rows):
            return
        count = len(self.points)
        shell = np.asarray(MathUtils.connected_components(count, self.rows))
        if len(np.unique(shell[self.rows[:, 0]])) * 4 > len(self.rows):
            return
        whole = float(np.linalg.norm(np.ptp(self.points[np.unique(self.rows)], axis=0)))
        #: The place of each vertex, one for all that stand together along a split, and how many do.
        self._joint, split = self._joined()
        self._stand = np.bincount(self._joint, minlength=count)
        held = np.concatenate([held, split])  # an edge that is two borders is none to dissolve
        body = np.asarray(MathUtils.connected_components(count, self._joint[self.rows]))[self._joint]
        lines = body[held[:, 0]]
        order = np.argsort(lines, kind="stable")
        held, lines = held[order], lines[order]
        alike: Dict[Any, List[_Form]] = {}
        for rows in self._groups(body[self.rows[:, 0]]):
            ends = np.searchsorted(lines, body[self.rows[rows[0], 0]] + np.arange(2))
            own = held[ends[0] : ends[1]]
            shells = [rows[each] for each in self._groups(shell[self.rows[rows, 0]])]
            if len(shells) > 1 and not self._add(rows, own, whole, alike, tube=True):
                for each in shells:
                    self._add(each, own, whole, alike)
            elif len(shells) == 1:
                self._add(rows, own, whole, alike)

    @staticmethod
    def _groups(of: np.ndarray) -> List[np.ndarray]:
        """The rows of each value in *of*, in order."""
        order = np.argsort(of, kind="stable")
        return np.split(order, np.flatnonzero(np.diff(of[order])) + 1)

    def _joined(self) -> Tuple[np.ndarray, np.ndarray]:
        """The place of each vertex, by the first that stands there, and the edges that run along another: a mesh
        split along its hard edges or its UV seams is whole there. Two parts that only touch are not joined."""
        ends = np.sort(self.rows[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        ends, uses = np.unique(ends, axis=0, return_counts=True)
        ends = ends[uses == 1]
        within = self.TOGETHER * float(np.abs(self.points).max(initial=0.0)) or 1.0
        at = SurfaceParts.welded(self.points, np.unique(ends), within)
        ends = ends[at[ends[:, 0]] != at[ends[:, 1]]]
        _run, which, uses = np.unique(np.sort(at[ends], axis=1), axis=0, return_inverse=True, return_counts=True)
        split = ends[uses[which.reshape(-1)] > 1]
        joint, along = np.arange(len(self.points), dtype=np.int64), np.unique(split)
        if len(along):
            _place, first, which = np.unique(at[along], return_index=True, return_inverse=True)
            joint[along] = along[first][which.reshape(-1)]
        return joint, split

    def _add(self, triangles: np.ndarray, held: np.ndarray, whole: float, alike: Dict, tube: bool = False) -> bool:
        """Take *triangles* for a part of the mesh; not where only a *tube* would do, and they are none."""
        vertices, own = np.unique(self.rows[triangles], return_inverse=True)
        own, points = own.reshape(-1, 3), self.points[vertices]
        places, first, joint = np.unique(self._joint[vertices], return_index=True, return_inverse=True)
        joint = joint.reshape(-1)
        held = held[np.isin(held, vertices).all(axis=1)]
        held = np.unique(np.sort(joint[np.searchsorted(vertices, held)], axis=1), axis=0)
        # Where something that is no part of it stands too, it stays.
        fixed = np.flatnonzero(self._stand[places] > np.bincount(joint))
        copy = _Copy(self._count, triangles, vertices)
        form = _Form(copy, points, own, joint, whole)
        form.look = self._look(triangles)
        wide = float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))
        bucket = int(np.floor(np.log(max(wide, 1e-300)) / (4 * self.PLAY)))
        key = own.tobytes(), joint.tobytes(), held.tobytes(), fixed.tobytes()
        for near in (bucket, bucket - 1, bucket + 1):
            if any(self._is_copy(each, form, copy) for each in alike.get((key, near), ())):
                break
        else:
            if not self._add_form(form, copy, joint[own], first, held, fixed, tube):
                return False
            alike.setdefault((key, bucket), []).append(form)
        self._of[triangles] = copy.part
        self._count += 1
        return True

    def _add_form(self, form, copy, faces, first, held, fixed, tube) -> bool:
        """Take *form* for a new one, its lighter forms with it: as its *faces*, by place, and the vertex *first* at
        each say, where they are tubes; else the counts to ask the host for. Not where only a *tube* would do.

        A part that is tubes and more (a dial and its body) goes on to the host from the lightest its tubes make
        it, but where it meets another at a split."""
        triangles, count = copy.triangles, float(len(copy.triangles))
        drawn = ([each[triangles] for each in values] for values in (self._uvs, self._colors))
        split = self._split(form)
        lighter = QuadThin(form.points[first], faces.tolist(), held.tolist(), fixed.tolist(), *drawn, split).forms()
        if lighter and len(lighter[-1].triangles) * 2 <= len(triangles):
            form.ladder = lighter[::-1]
            count = float(len(lighter[-1].triangles)) if lighter[-1].rest and not (tube or split or len(fixed)) else 0.0
        elif tube:
            return False
        ends = np.sort(form.own[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        closed = (np.unique(ends, axis=0, return_counts=True)[1] == 2).all()
        least = self.BOX if closed else MeshReduction.MIN_TARGET
        lowest = count
        while count / self.STEP > least:
            lowest = count = count / self.STEP
            form.ladder.insert(0, int(count))
        if int(lowest) > least:
            form.ladder.insert(0, least)
        self._forms.append(form)
        return True

    @staticmethod
    def _split(form: _Form) -> List[List[int]]:
        """The edges two borders of *form* meet along, by place."""
        ends, uses = np.unique(np.sort(form.own[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0, return_counts=True)
        borders = np.sort(form.joint[ends[uses == 1]], axis=1)
        ends, uses = np.unique(borders, axis=0, return_counts=True)
        return ends[uses > 1].tolist()

    def _look(self, triangles: np.ndarray) -> np.ndarray:
        """What is drawn on *triangles*, by corner: how long each side is on a picture, wherever its islands lie on
        the sheet, turned any way and however large, and a color as it is."""
        found = [np.zeros((len(triangles), 3, 0))]
        for values in self._uvs:
            sides = np.linalg.norm(values[triangles] - np.roll(values[triangles], 1, axis=1), axis=2, keepdims=True)
            found.append(sides / (np.nan_to_num(sides).max(initial=0.0) or 1.0))
        found += [values[triangles] for values in self._colors]
        return np.nan_to_num(np.concatenate(found, axis=2), nan=-1.0)

    def _is_copy(self, form: _Form, other: _Form, copy: _Copy) -> bool:
        """Whether *copy*, read as the form *other*, has *form*: it is one of its copies then, drawn on alike. A
        tube's stand as it does, turned no way (its sides are chosen by the way they face)."""
        play, points = self.PLAY * form.size, other.points
        shift = points.mean(axis=0) - form.points.mean(axis=0)
        move = np.eye(3), shift
        if np.abs(form.look - other.look).max(initial=0.0) > self.SAME:
            return False
        if np.abs(form.points + shift - points).max() > play:
            fit = None if form.tube else MathUtils.fit_similarity(form.points, points)
            if fit is None or abs(fit[0] - 1.0) > self.PLAY:
                return False
            move = np.array(fit[1]), np.array(fit[2])
            if np.abs(form.points @ move[0].T + move[1] - points).max() > play:
                return False
        form.copies.append(copy._replace(move=move))
        return True

    def _step(self, form: _Form, number: int) -> Optional[_Step]:
        """The lighter form *number* of a part, the lightest first, measured; ``None`` for one there is not."""
        if number in form.steps:
            return form.steps[number]
        first = form.copies[0]
        if form.surface is None:
            form.surface = TriangleTree(self.points, self.rows[first.triangles])
            form.spots = self._spots(self.points, self.rows[first.triangles])
            form.seen = float(SurfaceParts.silhouettes(self.points[self.rows[first.triangles]])[0])
        rung, found = form.ladder[number], []
        if isinstance(rung, int):
            for way in self._ways:
                made = self._trial(first.triangles, way, rung)
                if made is not None and 0 < len(made[1]) < form.whole:
                    found.append(self._measured(form, *made)._replace(way=way, ask=rung))
        else:
            # Nothing of a tube moves: the furthest of what goes is how far it strays. Its forms are told by
            # place, and a place may be several vertices, an edge two borders of what was split there.
            first = np.unique(form.joint, return_index=True)[1]
            step = self._measured(form, form.points, first[rung.triangles], strays=100.0 * rung.strays / form.size)
            ends = np.unique(np.sort(form.own[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
            code = [len(first), 1]
            gone = np.array(rung.edges, dtype=np.int64).reshape(-1, 2) @ code
            edges = ends[np.isin(np.sort(form.joint[ends], axis=1) @ code, gone)]
            goes = np.flatnonzero(~np.isin(form.joint, rung.triangles))
            found.append(step._replace(points=None, edges=edges, goes=goes))
        by_default = MeshReduction.PART_LIMIT, MeshReduction.PART_THINNING
        form.steps[number] = min(found, key=lambda step: self._strain(step, *by_default), default=None)
        return form.steps[number]

    @staticmethod
    def _spots(points: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """The points a surface is read at: its corners, and the middles of its sides and faces."""
        corners = points[rows]
        middles = (corners + np.roll(corners, 1, axis=1)) / 2
        return np.concatenate([points[np.unique(rows)], middles.reshape(-1, 3), corners.mean(axis=1)])

    def _measured(
        self, form: _Form, points: Any, triangles: Any, uvs: Sequence[Any] = (), strays: Optional[float] = None
    ) -> _Step:
        """What a lighter form of a part lost. How far it strays, where that is not told, is read each way at
        :meth:`_spots`: near enough to weigh one part against another, at a fiftieth of the time that the true
        furthest takes (``ShapeCheck.stray``), which is the finished level's to answer. A picture that slips
        further, where the form is told to wear any (*uvs*), is what counts: the dearer reading of the two for
        a part of few triangles."""
        points, rows = np.asarray(points, dtype=float), np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        left = float(SurfaceParts.silhouettes(points[rows])[0]) / form.seen if form.seen > 0 else 1.0
        if strays is None:
            out = form.surface.nearest(self._spots(points, rows)).distances.max()
            back = TriangleTree(points, rows).nearest(form.spots).distances.max()
            slips = 0.0
            if len(uvs):
                if form.pictures is None:
                    own = form.copies[0].triangles
                    form.pictures = UvSlip(form.surface.corners, [each[own] for each in self._uvs])
                slips = form.pictures.of(points, rows, uvs)
            strays = 100.0 * max(out, back, slips) / form.size if form.size > 0 else 0.0
        return _Step(len(rows), float(strays), 100.0 * (1.0 - left), rows, points)

    @staticmethod
    def _strain(step: Optional[_Step], strays: Optional[float], thinned: Optional[float]) -> float:
        """How much of its limits *step* takes up, 1 at them; a part left whole (``None``) none."""
        if step is None:
            return 0.0
        return max(0.0, step.strays / strays if strays else 0.0, step.thinned / thinned if thinned else 0.0)

    # -------------------------------------------------------------- a level
    def level(
        self,
        count: Optional[int],
        *,
        deviation: Optional[float] = None,
        part_deviation: Optional[float] = None,
        thinning: Optional[float] = None,
    ) -> "PartReduction.Level":
        """The mesh at about *count* triangles, none of its parts past its limits.

        Each part begins at the lightest form that holds them; what *count* leaves over then goes, a
        step at a time, to the part where it brings back most of what is seen of the mesh
        (:meth:`_loss`) for the triangles it takes. Where the limits alone take more than *count*, the level
        is as heavy as they take, and up to ``MeshReduction.TARGET_TOLERANCE`` more where it shows: what makes
        a long duct round again is a few dozen triangles of thousands. None is left out.

        Weighed by the picture, not by each part's share of its limits: measured at the size a level is
        shown, that share gave a ceiling's nuts what its ducts needed, and left the outline of a cart's third
        level off by 5.7 percent where this leaves 1.6, at as many triangles.

        Parameters:
            count: The triangles asked; ``None`` for the lightest within the limits.
            deviation: The level's max deviation, in percent of the mesh's size: no part strays further, and a
                large one is held to it in percent of its own size.
            part_deviation: How far a small part may stray, in percent of its own size.
            thinning: How much of its silhouette any part may lose, in percent of it. Where it is stated, a
                part that stands on another also shows there still, to ``MeshReduction.PART_SUNK``.

        Returns:
            The :class:`PartReduction.Level`.
        """
        limits = [MeshReduction.part_limits(form.share, deviation, part_deviation, thinning) for form in self._forms]
        self._sunk.clear()
        least = [self._lightest(form, limit) for form, limit in zip(self._forms, limits)]
        settled = (lambda at: self._showing(at, limits)) if thinning is not None else (lambda at: at)
        at = settled(least)
        floor = self._total(at) * (1.0 + MeshReduction.TARGET_TOLERANCE)
        at = self._spent(at, limits, int(floor if count is None else max(count, floor)), settled)
        steps = [self._chosen(k, number) for k, number in enumerate(at)]
        edges: List[Tuple[int, int]] = []
        vertices: List[int] = []
        lone: List[Tuple[List[int], str, int]] = []
        for form, step in zip(self._forms, steps):
            if step is None:
                continue
            for copy in form.copies:
                if step.edges is not None:
                    edges += map(tuple, copy.vertices[step.edges].tolist())
                    vertices += copy.vertices[step.goes].tolist()
                else:
                    lone.append((copy.triangles.tolist(), step.way, step.ask))
        share = max((self._strain(step, *limit) for step, limit in zip(steps, limits)), default=0.0)
        return self.Level(self._total(at), share, edges, vertices, lone)

    def _chosen(self, k: int, number: int) -> Optional[_Step]:
        """The lighter form *number* of the form *k*; ``None``, the part whole, past the last."""
        form = self._forms[k]
        return self._step(form, number) if number < len(form.ladder) else None

    def _weight(self, k: int, number: int) -> int:
        form, step = self._forms[k], self._chosen(k, number)
        return len(form.copies) * (form.whole if step is None else step.triangles)

    def _next(self, k: int, number: int, limit: Tuple) -> int:
        """The next heavier form within its limits."""
        form = self._forms[k]
        while number + 1 < len(form.ladder):
            number += 1
            step = self._step(form, number)
            if step is not None and self._strain(step, *limit) <= 1.0:
                return number
        return len(form.ladder)

    def _loss(self, k: int, number: int) -> float:
        """How much of the picture one part of the form *k* takes with it: the area it covers, times the shares
        of its outline that are gone and of its size that it strays."""
        step = self._chosen(k, number)
        return 0.0 if step is None else self._forms[k].seen * (abs(step.thinned) + step.strays) / 100.0

    def _better(self, k: int, number: int, limit: Tuple) -> Tuple[float, int]:
        """``(what it brings back for each triangle it takes, the form)``: the best of the next heavier ones."""
        loss, weight, found = self._loss(k, number), self._weight(k, number), (0.0, number)
        for _ in range(self.AHEAD):
            if number >= len(self._forms[k].ladder):
                break
            number = self._next(k, number, limit)
            more = self._weight(k, number) - weight
            if more > 0:
                gain = (loss - self._loss(k, number)) * len(self._forms[k].copies) / more
                found = max(found, (gain, number), key=lambda each: each[0])
        return found

    def _lightest(self, form: _Form, limit: Tuple) -> int:
        """The lightest of a part's forms within its limits. One lighter than one that fails is taken to
        fail, as a chain of whole levels takes it."""
        low, high = 0, len(form.ladder)
        while low < high:
            middle = (low + high) // 2
            step = self._step(form, middle)
            if step is not None and self._strain(step, *limit) <= 1.0:
                high = middle
            else:
                low = middle + 1
        return low

    def _total(self, at: List[int]) -> int:
        return sum(self._weight(k, number) for k, number in enumerate(at))

    def _spent(
        self, at: List[int], limits: List[Tuple], count: int, settled: Callable[[List[int]], List[int]]
    ) -> List[int]:
        """The forms *at*, and what *count* leaves over them given to wherever it shows most. A step may
        ask more of the parts that stand on the one it is for (*settled*): they are paid for with it."""
        total = self._total(at)
        due: List[Tuple] = []

        def ask(k):
            gain, better = self._better(k, at[k], limits[k])
            if gain > 0:
                heapq.heappush(due, (-gain, k, at[k], better, False))

        for k in range(len(at)):
            ask(k)
        while due:
            gain, k, was, better, paid = heapq.heappop(due)
            if at[k] != was:  # made heavier meanwhile, for what it stands on
                ask(k)
                continue
            more = self._weight(k, better) - self._weight(k, was)
            if total + more > count:
                continue  # no room for this one: the rest may still do with less
            made = settled(at[:k] + [better] + at[k + 1 :])
            whole = self._total(made)
            if whole > count:
                continue
            if not paid and whole - total > more:
                heapq.heappush(due, (gain * more / (whole - total), k, was, better, True))
                continue
            at, total = made, whole
            ask(k)
        return at

    # ------------------------------------------------- one part on another
    def _corners(self, k: int, copy: _Copy, number: int) -> np.ndarray:
        """The corners of one part's triangles where it stands, in its form *number*."""
        step = self._chosen(k, number)
        if step is None:
            return self.points[self.rows[copy.triangles]]
        if step.points is None:
            return self.points[copy.vertices[step.rows]]
        turn, shift = copy.move
        return (step.points @ turn.T + shift)[step.rows]

    def _showing(self, at: List[int], limits: List[Tuple]) -> List[int]:
        """The forms *at*, made heavier until each part shows on what it stands on (:meth:`_raised`). The
        larger parts, which others stand on, are settled first."""
        if self._places is None:
            corners = self.points[self.rows]
            self._places = SurfaceParts.places(corners, self._of, range(self.parts))
            sides = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            areas = np.bincount(self._of, np.linalg.norm(sides, axis=1))
            self._order = np.argsort([-areas[form.copies[0].part] for form in self._forms], kind="stable").tolist()
            seen = [areas[[copy.part for copy in form.copies]].sum() for form in self._forms]
            self._due = (np.array(seen) * len(self.rows) / max(areas.sum(), 1e-12)).tolist()
        again = True
        while again:  # what something stands on was made heavier, after others on it were settled
            again = False
            for k in self._order:
                while not self._shows(k, at):
                    made = self._raised(k, at, limits)
                    if made is None:
                        break
                    again = again or any(a != b for j, (a, b) in enumerate(zip(at, made)) if j != k)
                    at = made
        return at

    def _raised(self, k: int, at: List[int], limits: List[Tuple]) -> Optional[List[int]]:
        """The forms *at* with the parts of the form *k*, which do not show, made to by the fewest triangles:
        those parts heavier, or what they stand on (no sleeve shows on a pipe gone square, however round it is).
        ``None`` where that takes more than those parts are worth: they stay sunk. They are worth what they have, or
        what a surface as large has here (a plain sheet over a tray's floor has few, and is all that is seen of the
        tray). Measured: a stamp of 33 triangles, a five-thousandth as tall as its casting, asked 887 of it."""
        form = self._forms[k]
        places = [self._places[copy.part] for copy in form.copies]
        under = sorted({self._at[part][0] for place in places if place is not None for part in place.beside} - {k})
        asked = (k, at[k], *((j, at[j]) for j in under))
        if asked in self._sunk:
            return None
        most = self._total(at) + max(form.whole * len(form.copies), self._due[k])
        found = []
        for ground in ((), *((j,) for j in under), *([tuple(under)] if len(under) > 1 else [])):
            now = at
            while self._total(now) <= most:
                own = now
                while own[k] < len(form.ladder) and not self._shows(k, own):
                    own = self._heavier(own, (k,), limits)
                if self._shows(k, own):
                    found.append(own)
                finer = self._heavier(now, ground, limits)
                if finer == now:
                    break
                now = finer
        best = min(found, key=self._total, default=None)
        if best is not None and self._total(best) <= most:
            return best
        self._sunk.add(asked)
        return None

    def _heavier(self, at: List[int], which: Sequence[int], limits: List[Tuple]) -> List[int]:
        """The forms *at*, each of *which* a step heavier where it is not whole."""
        at = list(at)
        for k in which:
            if at[k] < len(self._forms[k].ladder):
                at[k] = self._next(k, at[k], limits[k])
        return at

    def _shows(self, k: int, at: List[int]) -> bool:
        """Whether every part of the form *k* still shows on what it stands on, both as *at* has them."""
        for copy in self._forms[k].copies:
            place = self._places[copy.part]
            if place is None:
                continue
            under = [self._at[part] for part in place.beside]
            asked = copy.part, at[k], tuple(at[j] for j, _i in under)
            if asked not in self._shown:
                ground = np.concatenate([self._corners(j, self._forms[j].copies[i], at[j]) for j, i in under])
                self._shown[asked] = place.lost(self._corners(k, copy, at[k]), ground) <= MeshReduction.PART_SUNK
            if not self._shown[asked]:
                return False
        return True


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

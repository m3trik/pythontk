# !/usr/bin/python
# coding=utf-8
"""Pure polyline / curve geometry — generate, measure, sample, reshape.

A *polyline* is just an ordered sequence of world-space points (open or closed).
Everything here is a stateless ``staticmethod`` / ``classmethod`` returning plain
values (lists of points, floats, frames), so it composes freely and is
unit-testable without any DCC. It is the reusable primitive under anything that
follows a line — a curtain rail, a sweep/loft profile path, a tube centerline, a
rope, a ribbon, a fence — so resolving a polyline from a DCC *selection* (edges,
NURBS CVs, locators) stays in the DCC adapter, which then feeds the points back
here.

Scalar/vector primitives (``lerp``, ``cross_product``, ``distance_between_points``,
``remap``, ``point_segment_distance``, …) live in :class:`pythontk.MathUtils`;
this class composes them into operations on point *sequences*.
"""

from __future__ import annotations

import bisect
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from pythontk.geo_utils.polyline_fit import PolylineFit
from pythontk.math_utils._math_utils import MathUtils

Vec = Tuple[float, float, float]


class Polyline:
    """Stateless polyline/curve geometry (the line other tools follow).

    Methods take plain points and return plain values, so this composes with any
    consumer and is testable without building anything. Resolving a polyline from
    a DCC *selection* is the adapter's job (e.g. ``mayatk``'s ``Rail``).
    """

    # ----------------------------------------------------------- generators

    @staticmethod
    def make(
        width: float = 6.0,
        curvature: float = 0.0,
        segments: int = 24,
        closed: bool = False,
        center: Vec = (0.0, 0.0, 0.0),
    ) -> Tuple[List[Vec], bool]:
        """Build a default polyline: a straight line of ``width`` (``curvature == 0``).

        ``curvature`` (-1..1) bows the line by a parabola — positive forward in
        +Z, negative back in -Z — so the default is flat and bowing is opt-in.
        ``closed`` makes a ring instead. ``center`` (x, y, z) is where the line
        is centered — the straight line's midpoint / the ring's center (default
        origin). Returns ``(points, closed)``.
        """
        segments = max(2, int(segments))
        cx, cy, cz = (float(c) for c in center)
        pts: List[Vec] = []
        if closed:
            r = width / 2.0
            for i in range(segments):
                a = (i / segments) * 2.0 * math.pi
                pts.append((cx + r * math.sin(a), cy, cz + r * math.cos(a)))
        else:
            bow = curvature * width * 0.5
            for i in range(segments + 1):
                f = i / segments
                pts.append(
                    (
                        cx + (f - 0.5) * width,
                        cy,
                        cz + bow * (1.0 - (2.0 * f - 1.0) ** 2),
                    )
                )
        return pts, closed

    @classmethod
    def from_point_cloud(
        cls,
        points: Sequence,
        count: int,
        axis: Optional[int] = None,
        precision: Optional[int] = None,
    ) -> List[List[float]]:
        """Extract an ordered centerline polyline from a tube-shaped **point cloud**.

        Slices the cloud along its dominant axis into slabs and averages each (the
        ring-centers approach) — DCC-neutral geometry (pure Python); the adapters
        supply world-space vertices and build from the result. Axis-aligned
        slicing approximates a mildly-curved tube but degrades on one that doubles
        back along its own dominant axis (use an explicit edge selection there).
        Each slab center is already the mean of its ring's vertices (smooth by
        construction), so no extra smoothing pass is applied; raise *precision* to
        better resolve a curve.

        Parameters:
            points: Iterable of 3D points (``[x, y, z]`` sequences or ``.x/.y/.z``
                objects).
            count: Number of evenly-spaced centerline points to return (``>= 2``).
            axis: Force the slice axis (0/1/2); ``None`` auto-picks the longest
                bounding-box extent.
            precision: Number of sampling slabs (a higher value better captures a
                curve); ``None`` = ``max(count, 12)``. The slab centers are
                resampled to exactly *count* points.

        Returns:
            ``count`` ordered ``[x, y, z]`` points start->end, or ``[]`` if the
            cloud is degenerate (fewer than two non-empty slabs / zero extent
            along the axis).
        """

        def _xyz(p):
            return (
                (p.x, p.y, p.z)
                if hasattr(p, "x")
                else (float(p[0]), float(p[1]), float(p[2]))
            )

        pts = [_xyz(p) for p in points]
        if len(pts) < 2 or count < 2:
            return []

        mins = [min(p[i] for p in pts) for i in range(3)]
        maxs = [max(p[i] for p in pts) for i in range(3)]
        if axis is None:
            extents = [maxs[i] - mins[i] for i in range(3)]
            axis = extents.index(max(extents))
        lo, span = mins[axis], (maxs[axis] - mins[axis])
        if span <= 1e-9:
            return []

        slabs = max(count, 12) if precision is None else max(2, int(precision))
        bins: List[List[tuple]] = [[] for _ in range(slabs)]
        for p in pts:
            idx = min(slabs - 1, int((p[axis] - lo) / span * slabs))
            bins[idx].append(p)
        centers = [[sum(p[i] for p in b) / len(b) for i in range(3)] for b in bins if b]
        if len(centers) < 2:
            return []
        return cls.resample(centers, count)

    @staticmethod
    def order_points(
        points: List[List[float]],
        closed_path: bool = False,
        distance_metric: Optional[Callable[[List[float], List[float]], float]] = None,
        from_end: bool = False,
    ) -> List[List[float]]:
        """Order scattered points into a continuous path (greedy nearest-neighbor).

        Starts at the first point and repeatedly appends the nearest remaining
        one — turning an unordered set into a polyline. Resolving a DCC selection
        into points hands the cloud here to sequence it.

        A walk begun mid-path runs to one end, then jumps back and folds over
        itself. With *from_end* the path is walked twice: once to find its far
        end, then from that end, the end nearer the first point leading -- a
        selection begun mid-tube still comes back in order.

        Parameters:
            points (List): The points to order. Each entry may be a plain
                ``[x, y, z]`` sequence or an object exposing ``.x``, ``.y`` and
                ``.z`` (e.g. ``om.MPoint``, ``om.MVector``).
            closed_path (bool): Append the start point at the end (closed loop).
            distance_metric: Optional callable ``(p1, p2) -> float``. Defaults to
                Euclidean distance that handles both forms above.
            from_end (bool): Start at an end of the path rather than at the
                first point (above); the order of an open path.

        Returns:
            List: Ordered points (same element type as the input) forming a
            continuous path. The input sequence is not modified.
        """
        if not points:
            return []
        points = list(points)  # work on a copy; also accepts tuples

        if distance_metric is None:

            def distance_metric(p1, p2):
                # Branchless dispatch: prefer .x/.y/.z (MPoint/MVector/dt.Point),
                # fall back to subscripting (lists, tuples, numpy arrays).
                if hasattr(p1, "x"):
                    dx, dy, dz = p1.x - p2.x, p1.y - p2.y, p1.z - p2.z
                else:
                    dx, dy, dz = p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]
                return (dx * dx + dy * dy + dz * dz) ** 0.5

        def walk(path: list, rest: list) -> list:
            while rest:
                last_point = path[-1]
                next_point = min(rest, key=lambda p: distance_metric(p, last_point))
                path.append(next_point)
                rest.remove(next_point)
            return path

        first = points.pop(0)
        sorted_points = walk([first], points)
        if from_end and len(sorted_points) > 2:
            sorted_points = walk([sorted_points[-1]], sorted_points[:-1])
            if distance_metric(sorted_points[-1], first) < distance_metric(
                sorted_points[0], first
            ):
                sorted_points.reverse()

        if closed_path:
            sorted_points.append(sorted_points[0])

        return sorted_points

    @staticmethod
    def dedupe_consecutive(points: Sequence, min_dist: float = 0.001) -> list:
        """*points* without each one closer than *min_dist* to the one kept
        before it -- a ring's edges, refined onto its center
        (:meth:`center_in_tube`), collapse to one point. Points keep their own
        type; each is read by index."""
        result = []
        for p in points or ():
            if not result or Polyline._segment_length(result[-1], p) > min_dist:
                result.append(p)
        return result

    @staticmethod
    def center_in_tube(
        seeds: Sequence[Sequence[float]],
        closest: Callable[
            [Vec], Optional[Tuple[Sequence[float], Sequence[float]]]
        ],
        probe: float,
        iterations: int = 3,
    ) -> List[List[float]]:
        """*seeds* moved onto the axis of the tube *closest* describes: each
        pass averages the nearest wall and the wall across from it.

        A seed on the wall itself (an edge's midpoint), whose nearest wall is
        itself, first steps inward along the wall's normal by half *probe*.
        The algorithm is host-free; each host supplies the query.

        Parameters:
            seeds: Points inside the tube or on its wall, world space; read by
                index, so a DCC point type passes.
            closest: ``point -> (wall point, outward wall normal)`` for the
                nearest point of the tube's surface, or ``None`` for no answer
                (a host's closest-point-on-mesh query).
            probe: An upper bound on the tube's radius -- half the smallest
                dimension of its bounding box.
            iterations: Refinement passes; 2-3 converge.

        Returns:
            One ``[x, y, z]`` per seed, in their order.
        """
        centers = [[float(p[0]), float(p[1]), float(p[2])] for p in seeds]
        for _ in range(iterations):
            refined = []
            for center in centers:
                near = closest(tuple(center))
                if near is None:
                    refined.append(center)
                    continue
                wall, normal = near
                to_wall = [float(wall[i]) - center[i] for i in range(3)]
                gap = math.sqrt(sum(v * v for v in to_wall))
                if gap < 1e-6:
                    length = math.sqrt(sum(float(v) ** 2 for v in normal))
                    if length < 1e-6:
                        refined.append(center)
                        continue
                    step = probe * 0.5 / length
                    refined.append(
                        [center[i] - float(normal[i]) * step for i in range(3)]
                    )
                    continue
                # Past the far wall, so its nearest wall is that one.
                across = closest(tuple(center[i] - to_wall[i] * 3 for i in range(3)))
                if across is None:
                    refined.append(center)
                    continue
                refined.append(
                    [(float(wall[i]) + float(across[0][i])) / 2 for i in range(3)]
                )
            centers = refined
        return centers

    @classmethod
    def tube_radius(
        cls,
        centerline: Sequence[Sequence[float]],
        closest: Callable[
            [Vec], Optional[Tuple[Sequence[float], Sequence[float]]]
        ],
        probe: float,
    ) -> Optional[float]:
        """The radius of the tube *centerline* runs through: the median
        distance from its points to the wall *closest* finds
        (:meth:`center_in_tube`'s query).

        Points within *probe* of either end are left out: their nearest wall
        is the end cap, which reads near zero. A tube too short for interior
        points is read at its arc midpoint; at most about 15 points are read.

        Returns:
            The radius, or ``None`` when no point reached a wall.
        """
        pts = [[float(p[0]), float(p[1]), float(p[2])] for p in centerline or ()]
        if len(pts) < 2:
            return None
        arc = cls.cumulative_lengths(pts)
        total = arc[-1]
        if total < 1e-6:
            return None
        interior = [p for p, d in zip(pts, arc) if d >= probe and total - d >= probe]
        if not interior:  # shorter than ~2 radii: the arc midpoint
            interior = [cls._point_at_cum(pts, arc, total / 2.0)]
        dists = []
        for p in interior[:: max(1, len(interior) // 15)]:
            near = closest(tuple(p))
            if near is None:
                continue
            gap = cls._segment_length(near[0], p)
            if gap > 1e-6:
                dists.append(gap)
        if not dists:
            return None
        dists.sort()
        return dists[len(dists) // 2]

    # ------------------------------------------------------------- measure

    @classmethod
    def length(cls, points: Sequence[Vec], closed: bool = False) -> float:
        """Total arc length of the polyline (wrapping last->first if closed)."""
        if not points:
            return 0.0
        total = cls.cumulative_lengths(points)[-1]
        if closed:
            total += cls._segment_length(points[-1], points[0])
        return total

    @staticmethod
    def point_at(points: Sequence[Sequence[float]], t: float) -> List[float]:
        """Interpolated point at parameter ``t`` (0..1) along the polyline.

        ``t`` is in *index* space (uniform per segment, not arc-length), clamped
        to ``[0, 1]``; ``0`` is the first point, ``1`` the last.
        """
        total_length = len(points) - 1  # number of segments
        t = max(0, min(t, 1))
        index = int(t * total_length)

        if index == total_length:
            return list(points[-1])

        p1 = points[index]
        p2 = points[index + 1]
        frac = t * total_length - index
        return [p1[i] + (p2[i] - p1[i]) * frac for i in range(3)]

    @staticmethod
    def _segment_length(a: Sequence[float], b: Sequence[float]) -> float:
        """Distance between two points, read by INDEX.

        Indexing rather than zipping is what lets DCC point types through:
        ``om.MPoint`` carries a fourth ``w`` component that a zip would fold
        into the distance. Every measurement in this class goes through here
        so the whole surface accepts the same inputs.
        """
        return MathUtils.distance_between_points((a[0], a[1], a[2]), (b[0], b[1], b[2]))

    @classmethod
    def cumulative_lengths(cls, points: Sequence[Vec]) -> List[float]:
        """Arc length from the first point to each point, in input order.

        ``[0.0, ...]`` with one entry per input point; the last entry equals
        the open-polyline :meth:`length`.
        """
        cum = [0.0]
        for i in range(1, len(points)):
            cum.append(cum[-1] + cls._segment_length(points[i - 1], points[i]))
        return cum

    @classmethod
    def point_at_arc(cls, points: Sequence[Sequence[float]], t: float) -> List[float]:
        """Interpolated point at ``t`` (0..1) in ARC-LENGTH space, clamped.

        The arc-length twin of :meth:`point_at`: ``t = 0.2`` is the point one
        fifth of the polyline's *length* along it, where :meth:`point_at`
        gives the point one fifth of the way through its *indices*. The two
        agree only when every segment is the same length — on an unevenly
        spaced polyline (an extracted centerline, a simplified path) they
        diverge, and only this one means "20% along the line".

        Pass it to :meth:`resample` as ``interpolation`` for an arc-uniform
        distribution.
        """
        pts = list(points)
        if not pts:
            return []
        if len(pts) == 1:
            return list(pts[0])
        cum = cls.cumulative_lengths(pts)
        return cls._point_at_cum(pts, cum, max(0.0, min(1.0, t)) * cum[-1])

    @staticmethod
    def _point_at_cum(
        pts: Sequence[Sequence[float]], cum: Sequence[float], s: float
    ) -> List[float]:
        """Position at ABSOLUTE arc length *s*, given precomputed *cum*.

        Split out so a caller sampling the same polyline repeatedly
        (:meth:`frames`) builds the cumulative table once instead of per
        sample — measured 127ms -> 2.5ms for a 200-point rail at 200
        segments, which takes 3 samples per frame, each of which would
        otherwise rebuild the table.
        :meth:`point_at_arc` is the one-shot entry point over the same math.

        *s* is clamped to the polyline; ``cum`` must come from
        :meth:`cumulative_lengths` on the same points.
        """
        total = cum[-1]
        if total <= 1e-12:  # all points coincident — no arc to walk
            return list(pts[0])
        s = max(0.0, min(total, s))
        i = max(1, min(bisect.bisect_left(cum, s), len(cum) - 1))
        span = cum[i] - cum[i - 1]
        frac = (s - cum[i - 1]) / span if span > 1e-9 else 0.0
        p1, p2 = pts[i - 1], pts[i]
        return [p1[k] + (p2[k] - p1[k]) * frac for k in range(3)]

    # -------------------------------------------------------------- resample

    @classmethod
    def resample(
        cls,
        points: Sequence[Sequence[float]],
        count: int,
        reverse: bool = False,
        interpolation: Callable[[Sequence[Sequence[float]], float], List[float]] = None,
        start_offset: float = 0.0,
        end_offset: float = 0.0,
    ) -> List[List[float]]:
        """Distribute ``count`` evenly-spaced points along the polyline.

        Parameters:
            points: The polyline vertices.
            count: Number of points to distribute (``>= 2``).
            reverse: Reverse the order of the returned points.
            interpolation: Sampler ``(points, t) -> point``; defaults to
                :meth:`point_at`.
            start_offset: Skip this fraction (0..1) in from the start.
            end_offset: Skip this fraction (0..1) in from the end.

        Returns:
            The evenly-distributed ``[x, y, z]`` points.
        """
        if start_offset < 0 or end_offset < 0 or start_offset + end_offset >= 1:
            raise ValueError("Invalid start or end offset values.")

        if interpolation is None:
            interpolation = cls.point_at

        count = max(2, int(count))
        positions = [
            interpolation(
                points,
                MathUtils.remap(i, (0, count - 1), (start_offset, 1 - end_offset)),
            )
            for i in range(count)
        ]
        return positions[::-1] if reverse else positions

    # --------------------------------------------------------------- reshape

    @staticmethod
    def smooth(points: Sequence[Union[tuple, object]], window_size: int = 1) -> list:
        """Moving-average smooth of a point sequence.

        Parameters:
            points: A sequence of (x, y, z) tuples or dt.Point objects.
            window_size: Number of points in each averaging window.

        Returns:
            A list of smoothed points in the same format as the input.
        """
        if not points or window_size <= 1:
            return list(points)

        n = len(points)
        window_size = min(window_size, n)
        smoothed_points = []

        is_dt_point = hasattr(points[0], "__add__") and hasattr(
            points[0], "__truediv__"
        )

        # Initialize running sum
        running_sum = points[0] * 0 if is_dt_point else (0.0, 0.0, 0.0)
        count = 0

        for i in range(n):
            # Add new point to the running sum
            new_point = points[i]
            running_sum = (
                running_sum + new_point
                if is_dt_point
                else tuple(running_sum[j] + new_point[j] for j in range(3))
            )
            count += 1

            # Remove the old point when the window slides forward
            if i >= window_size:
                old_point = points[i - window_size]
                running_sum = (
                    running_sum - old_point
                    if is_dt_point
                    else tuple(running_sum[j] - old_point[j] for j in range(3))
                )
                count -= 1

            # Compute and store the smoothed point
            avg_point = (
                running_sum / count
                if is_dt_point
                else tuple(v / count for v in running_sum)
            )
            smoothed_points.append(avg_point)

        return smoothed_points

    @staticmethod
    def fit(points: Sequence[Sequence[float]], smooth: float = 1.5, closed: bool = False) -> PolylineFit:
        """The clean line a drawn, traced or sampled one was meant to be, in the plane.

        Unlike :meth:`smooth`, which treats the whole line alike and rounds its corners off, it tells the
        kinds of stretch apart: straight sides come out straight, slow curves and round corners smooth
        without losing their radius, sharp corners sharp.

        Parameters:
            points: The line's places in order, (x, y) each. A closed line's first is not repeated.
            smooth: How much is smoothed, in the points' own unit: about the width of the wobble to remove.
            closed: Whether its end runs on into its start.

        Returns:
            (PolylineFit) ``places`` is the clean line, ``corners()`` the few corners and radii it is told by,
            ``spans`` its straight sides and curves. Needs scipy.

        Example:
            ptk.Polyline.fit(contour, smooth=2, closed=True).places
        """
        return PolylineFit(points, smooth, closed)

    @staticmethod
    def simplify(points: Sequence[Sequence[float]], tolerance: float) -> List[int]:
        """Ramer-Douglas-Peucker indices: which points to keep to stay within
        ``tolerance`` of the original polyline.

        The classic curve-simplification / flattening algorithm. It keeps the
        endpoints, then recursively keeps the point of greatest deviation from
        the current chord while that deviation exceeds ``tolerance`` — so the
        retained points **concentrate where the polyline bends** (corners, tight
        arcs) and near-collinear runs collapse to their endpoints. Ideal for
        deciding *where to spend* samples/divisions along a curve.

        Iterative (explicit stack) so it is safe on very dense polylines. Points
        may be any fixed dimension (2D, 3D, …).

        Parameters:
            points (Sequence[Sequence[float]]): The ordered polyline vertices.
            tolerance (float): Max allowed deviation (same units as ``points``).
                Smaller keeps more points; ``<= 0`` keeps every point.

        Returns:
            (list) Sorted indices into ``points`` to keep (always includes the
            first and last). For ``< 3`` points, all indices are returned.
        """
        n = len(points)
        if n < 3:
            return list(range(n))
        if tolerance <= 0:
            return list(range(n))

        seg_dist = MathUtils.point_segment_distance
        keep = [False] * n
        keep[0] = keep[n - 1] = True
        stack = [(0, n - 1)]
        while stack:
            i, j = stack.pop()
            if j <= i + 1:
                continue
            a, b = points[i], points[j]
            d_max, idx = -1.0, -1
            for k in range(i + 1, j):
                d = seg_dist(points[k], a, b)
                if d > d_max:
                    d_max, idx = d, k
            if d_max > tolerance:
                keep[idx] = True
                stack.append((i, idx))
                stack.append((idx, j))
        return [i for i in range(n) if keep[i]]

    # ------------------------------------------------------------- filling

    @staticmethod
    def triangulate(points: Sequence[Vec]) -> List[Tuple[int, int, int]]:
        """The triangles that cover the closed outline *points* and nothing else,
        wound as it is: its fan from the first point where that covers it (a
        convex outline), else its ears cut off one by one.

        The outline is read in the plane it lies in (Newell's normal), so a
        warped one is filled as it looks from there. A hole is an outline of its
        own, joined to the outer one by a cut there and back.

        Prior art: an application's own triangulation, which needs its scene, and
        ``mapbox-earcut``, a compiled dependency for the few small outlines this
        is asked for.

        Parameters:
            points (Sequence[Vec]): The outline's 3D points in order, the last
                joined to the first.

        Returns:
            (list) ``len(points) - 2`` triangles of indices into *points*; an
            outline that crosses itself or has no area still gives as many.
        """
        count = len(points)
        if count < 4:
            return [(0, 1, 2)] if count == 3 else []
        # Newell's normal, from the first point: far from the origin the products lose the outline's own size.
        origin = points[0]
        local = [[p[axis] - origin[axis] for axis in range(3)] for p in points]
        normal = [0.0, 0.0, 0.0]
        for p, q in zip(local, local[1:] + local[:1]):
            for axis in range(3):
                i, j = (axis + 1) % 3, (axis + 2) % 3
                normal[axis] += p[i] * q[j] - p[j] * q[i]
        # Flattened along the normal's longest axis, the winding kept.
        axis = max(range(3), key=lambda a: abs(normal[a]))
        i, j = (axis + 1) % 3, (axis + 2) % 3
        if normal[axis] < 0:
            i, j = j, i
        flat = [(p[i], p[j]) for p in local]

        def turn(a: int, b: int, c: int) -> float:
            (ax, ay), (bx, by), (cx, cy) = flat[a], flat[b], flat[c]
            return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

        fan = [(0, k, k + 1) for k in range(1, count - 1)]
        if all(turn(*triangle) >= 0 for triangle in fan):
            return fan

        left = list(range(count))
        triangles: List[Tuple[int, int, int]] = []
        while len(left) > 3:
            ring = len(left)
            corners = [(left[at - 1], left[at], left[(at + 1) % ring]) for at in range(ring)]
            turns = [turn(*corner) for corner in corners]
            inward = [corner[1] for corner, turned in zip(corners, turns) if turned <= 0]

            def is_ear(at: int) -> bool:
                a, b, c = corners[at]
                held = (flat[a], flat[b], flat[c])  # a cut's point lies on both its sides
                return turns[at] > 0 and not any(
                    flat[p] not in held and turn(a, b, p) >= 0 and turn(b, c, p) >= 0 and turn(c, a, p) >= 0 for p in inward
                )

            # None: it crosses itself or lies in a line; the corner that turns the most still ends it.
            at = next((at for at in range(ring) if is_ear(at)), None)
            if at is None:
                at = max(range(ring), key=turns.__getitem__)
            triangles.append(corners[at])
            del left[at]
        triangles.append(tuple(left))
        return triangles

    @classmethod
    def concave_faces(cls, points: Any, counts: Any, indices: Any) -> Dict[int, List[Tuple[int, int, int]]]:
        """The faces of a mesh that turn inward at a corner, each with the
        triangles it is (:meth:`triangulate`). A reader that draws a face as the
        fan from its first corner covers more than such a face does. Needs NumPy.

        Parameters:
            points: The mesh's points, ``(P, 3)``.
            counts: How many corners each face has.
            indices: The point of each corner, face by face.

        Returns:
            ``{face: [(corner, corner, corner)]}``, each corner counted from its face's first.
        """
        import numpy as np

        counts = np.asarray(counts, np.int64)
        starts = np.cumsum(counts) - counts
        many = np.flatnonzero(counts > 3)
        if not len(many):
            return {}
        held = np.asarray(points, float).reshape(-1, 3)[np.asarray(indices, np.int64)]
        face = np.repeat(np.arange(len(many)), counts[many])
        first = np.cumsum(counts[many]) - counts[many]
        place = np.arange(len(face)) - first[face]
        size = counts[many][face]
        corner = starts[many][face]
        here = held[corner + place] - held[corner]
        after = held[corner + (place + 1) % size] - held[corner]
        before = held[corner + (place - 1) % size] - held[corner]
        normal = np.add.reduceat(np.cross(here, after), first)[face]
        inward = np.einsum("ij,ij->i", np.cross(here - before, after - here), normal)
        reach = np.linalg.norm(here - before, axis=1) * np.linalg.norm(after - here, axis=1) * np.linalg.norm(normal, axis=1)
        # A ten-thousandth of a radian: less is a straight edge's rounding.
        turned = many[np.unique(face[inward < -1e-4 * reach])]
        return {int(at): cls.triangulate(held[starts[at] : starts[at] + counts[at]].tolist()) for at in turned}

    # ------------------------------------------------------------- framing

    @classmethod
    def transport_frames(
        cls,
        points: Sequence[Vec],
        up: Optional[Vec] = None,
    ) -> List[Tuple[Vec, Vec, Vec]]:
        """Minimal-rotation (parallel transport) frames, one per INPUT point.

        The sibling of :meth:`frames`, and the one to use when the frame must
        stay coherent along the WHOLE path rather than agree with a fixed
        reference direction. :meth:`frames` builds its normal as
        ``cross(up, tangent)`` against a constant ``up``, which is exact for a
        path that never runs along that axis and DEGENERATE the moment it does:
        the cross product collapses, and the fallback direction it substitutes
        is unrelated to the neighboring frames, so the frame snaps.

        Parallel transport has no reference direction to lose. The first frame's
        normal is seeded once, then each subsequent normal is the previous one
        carried through the minimal rotation between consecutive tangents, so
        consecutive frames differ by the least possible twist and a vertical run
        is no more special than any other. The cost is that the frame is
        path-dependent (holonomy): transporting around a closed loop generally
        does NOT return the starting normal, so a closed path needs its residual
        distributed by the caller rather than assumed away.

        Parameters:
            points: Ordered path points. Consecutive duplicates are ignored for
                tangent purposes at ANY position, head included; fewer than two
                distinct points yields an arbitrary but valid orthonormal frame.
            up: Optional hint for the FIRST frame only. Its component
                perpendicular to the opening tangent is used when that is
                well-conditioned; otherwise the seed falls back to the world
                axis least aligned with the tangent. Later frames ignore it
                entirely -- that is the whole point.

        Returns:
            ``[(position, tangent, normal), ...]``, one per input point. Each
            triple is orthonormal to float precision; ``cross(tangent, normal)``
            completes the basis.
        """
        pts = [tuple(float(c) for c in p[:3]) for p in points]
        if not pts:
            return []
        if len(pts) == 1:
            return [(pts[0], (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))]

        # Each tangent points at the next DISTINCT sample, so a duplicated point
        # -- routine in a resampled centerline -- neither collapses the tangent
        # nor substitutes an arbitrary one. Looking forward rather than
        # differencing neighbors is what makes that true at the HEAD too,
        # where there is no previous tangent to fall back on: differencing gave
        # frame 0 of `[A, A, B, C]` a fallback direction unrelated to the path.
        count = len(pts)
        found: List[Optional[Vec]] = [None] * count
        for i in range(count):
            for m in range(i + 1, count):
                step = MathUtils.get_vector_from_two_points(pts[i], pts[m])
                if MathUtils.get_magnitude(step) > 1e-9:
                    found[i] = MathUtils.normalize(step)
                    break
        # Trailing duplicates have no next distinct point; they hold the last
        # real direction, which is the one they are sitting on.
        carried: Optional[Vec] = None
        for i in range(count):
            if found[i] is None:
                found[i] = carried
            else:
                carried = found[i]
        # Every point coincident: no direction exists, so any unit vector is as
        # good as another and the frame stays well-formed.
        tangents: List[Vec] = [t or (1.0, 0.0, 0.0) for t in found]

        # Seed the first normal: the caller's hint when it survives projection
        # against the tangent, else the world axis least aligned with it. The
        # hint is a preference, never a requirement -- a caller that passes +Y
        # on a vertical run still gets a usable frame instead of a collapse.
        t0 = tangents[0]
        seed: Optional[Vec] = None
        if up is not None:
            hint = tuple(float(c) for c in up[:3])
            d = MathUtils.dot_product(hint, t0)
            projected = tuple(hint[i] - d * t0[i] for i in range(3))
            if MathUtils.get_magnitude(projected) > 1e-6:
                seed = MathUtils.normalize(projected)
        if seed is None:
            axis = min(range(3), key=lambda i: abs(t0[i]))
            basis = [0.0, 0.0, 0.0]
            basis[axis] = 1.0
            d = MathUtils.dot_product(tuple(basis), t0)
            projected = tuple(basis[i] - d * t0[i] for i in range(3))
            seed = MathUtils.safe_normalize(projected, (0.0, 1.0, 0.0))

        out: List[Tuple[Vec, Vec, Vec]] = [(pts[0], t0, seed)]
        normal = seed
        for i in range(1, len(pts)):
            a, b = tangents[i - 1], tangents[i]
            normal = cls._rotate_between(normal, a, b)
            # Re-orthogonalise every step: the incremental rotations otherwise
            # accumulate float drift into a frame that is no longer a basis.
            d = MathUtils.dot_product(normal, b)
            normal = MathUtils.safe_normalize(
                tuple(normal[k] - d * b[k] for k in range(3)), normal
            )
            out.append((pts[i], b, normal))
        return out

    @staticmethod
    def _rotate_between(vec: Vec, a: Vec, b: Vec) -> Vec:
        """*vec* carried through the minimal rotation taking *a* onto *b*.

        Rodrigues about ``a x b``. Both degenerate cases are real on a
        centerline: parallel tangents (a straight run) rotate by nothing, and
        ANTI-parallel tangents (a 180 degree switchback) have no unique axis --
        the minimal rotation is genuinely ambiguous there, so the vector is
        returned unchanged rather than flipped by an arbitrary choice.
        """
        axis = MathUtils.cross_product(a, b)
        sin_t = MathUtils.get_magnitude(axis)
        if sin_t < 1e-9:
            return vec
        # *a* and *b* arrive normalized, so |a x b| IS sin(theta) and a.b IS
        # cos(theta) -- recovering the angle with atan2 only to feed it back
        # through cos/sin would cost three transcendentals and lose precision
        # to no purpose.
        cos_t = max(-1.0, min(1.0, MathUtils.dot_product(a, b)))
        axis = MathUtils.normalize(axis)
        cross = MathUtils.cross_product(axis, vec)
        dot = MathUtils.dot_product(axis, vec)
        return tuple(
            vec[i] * cos_t + cross[i] * sin_t + axis[i] * dot * (1.0 - cos_t)
            for i in range(3)
        )

    @classmethod
    def frames(
        cls,
        points: Sequence[Vec],
        segments: int,
        closed: bool,
        up: Vec = (0.0, 1.0, 0.0),
    ) -> List[Tuple[Vec, Vec, Vec]]:
        """Resample to ``segments + 1`` even points with a local frame at each.

        Each frame is ``(position, tangent, normal)``; the ``normal`` is the
        in-plane perpendicular ``cross(up, tangent)`` — the direction a sweep
        bows/offsets along. ``up`` is the reference up-vector (default world +Y);
        the ``safe_normalize`` fallback handles the degenerate case where the tangent is
        parallel to ``up`` (a vertical run / coincident points).
        """
        pts = list(points)
        if closed and cls._segment_length(pts[-1], pts[0]) > 1e-6:
            pts = pts + [pts[0]]

        # Built ONCE and shared by every sample below: each frame takes three
        # samples (position + two tangent probes), so rebuilding the table per
        # sample would cost O(segments * len(points)) distance ops.
        cum = cls.cumulative_lengths(pts)
        total = cum[-1]

        def sample(s: float) -> Vec:
            """Position at absolute arc length *s* (clamped to the polyline)."""
            return cls._point_at_cum(pts, cum, s)

        frames: List[Tuple[Vec, Vec, Vec]] = []
        eps = max(total * 1e-3, 1e-5)
        for c in range(segments + 1):
            s = (c / segments) * total if total > 0 else 0.0
            pos = sample(s)
            # get_vector_from_two_points(a, b) -> b - a, so this is the forward
            # tangent; safe_normalize guards the degenerate (vertical / coincident) case.
            tan = MathUtils.safe_normalize(
                MathUtils.get_vector_from_two_points(sample(s - eps), sample(s + eps)),
                (0.0, 0.0, 1.0),
            )
            normal = MathUtils.safe_normalize(
                MathUtils.cross_product(up, tan), (1.0, 0.0, 0.0)
            )
            frames.append((pos, tan, normal))
        return frames

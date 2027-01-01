# !/usr/bin/python
# coding=utf-8
"""Point-cloud geometry — analyze and group unordered sets of points.

Operations on a *cloud* (an unordered set of points) rather than an ordered
polyline: shape alignment by principal axes, proximity clustering, positional
hashing. DCC-neutral pure Python (the alignment takes numpy; scipy, where there is
one, is quicker and answers the same); the adapters supply world-space points. For ordered
point sequences see :class:`pythontk.geo_utils.polyline.Polyline`; for the scalar
primitives these compose, :class:`pythontk.MathUtils`.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Tuple, TYPE_CHECKING

from pythontk.core_utils._core_utils import CoreUtils
from pythontk.iter_utils._iter_utils import IterUtils
from pythontk.str_utils._str_utils import StrUtils

if TYPE_CHECKING:
    import numpy as np


class _Nearest:
    """``scipy.spatial.KDTree``'s ``query`` by numpy alone, for a host that ships no
    scipy: the same distances, each point measured to all of *points*.

    Parameters:
        points: ``(n, d)``, what is searched.
    """

    #: The distances held at a time: what a processor's cache holds is searched soonest
    #: (60,000 to 120,000 measured best).
    _PAIRS = 100_000

    def __init__(self, points: "np.ndarray"):
        self._points = points
        self._center = points.mean(axis=0) if len(points) else 0.0
        centered = points - self._center
        self._squares = (centered**2).sum(axis=1)
        self._across = -2.0 * centered.T

    def query(
        self, points: "np.ndarray", k: int = 1
    ) -> Tuple["np.ndarray", "np.ndarray"]:
        """The *k* nearest each of *points*, nearest first: their distances and rows, a
        column each (none for a *k* of 1)."""
        import numpy as np

        away = np.empty((len(points), k))
        rows = np.empty((len(points), k), dtype=int)
        step = max(1, self._PAIRS // max(len(self._points), 1))
        for start in range(0, len(points), step):
            asked = points[start : start + step]
            squares = (asked - self._center) @ self._across
            squares += self._squares  # less the asked point's own, the same for all
            if k == 1:
                near = squares.argmin(axis=1)[:, None]
            else:
                near = np.argpartition(squares, k - 1, axis=1)[:, :k]
            # That sum cancels, erring by about eps * |point|^2: those it picked are
            # measured again directly.
            found = np.linalg.norm(asked[:, None, :] - self._points[near], axis=2)
            order = np.argsort(found, axis=1)
            away[start : start + step] = np.take_along_axis(found, order, axis=1)
            rows[start : start + step] = np.take_along_axis(near, order, axis=1)
        return (away[:, 0], rows[:, 0]) if k == 1 else (away, rows)


class PointCloud:
    """Stateless point-cloud geometry (alignment / clustering / hashing)."""

    #: The most points :meth:`match_one_to_one` hands the least-total-distance
    #: solve with no scipy: its pure-Python Hungarian grows with the cube of the
    #: points (0.39 s at 400, about 20 s at 1,600, measured).
    EXACT_LIMIT = 500

    #: How many of its coarse turns :meth:`pca_transform` refines.
    _REFINED = 8

    @staticmethod
    def _tree(points: "np.ndarray") -> Any:
        """What answers ``query(points, k)`` with the nearest of *points*: scipy's tree or,
        with no scipy, :class:`_Nearest`."""
        try:
            from scipy.spatial import KDTree
        except ImportError:
            return _Nearest(points)
        return KDTree(points)

    @staticmethod
    def _spread(count: int) -> "np.ndarray":
        """The rows of *count* points in an order that is spread over the cloud from its
        first few on: neighbors in a mesh's own order say the same thing twice."""
        import numpy as np

        return np.argsort(np.arange(count) * 0.6180339887498949 % 1.0)

    @staticmethod
    def _turns_within(
        tree: Any, turns: "np.ndarray", points: "np.ndarray", limit: float
    ) -> Tuple["np.ndarray", "np.ndarray"]:
        """Which of *turns* lay each of *points* within *limit* of one of *tree*'s: their
        rows, and how far the points lie on average. A turn is measured only until one
        point is past it, which takes most a few."""
        import numpy as np

        order, left, total = PointCloud._spread(len(points)), np.arange(len(turns)), 0.0
        seen, step = 0, 16
        while left.size and seen < len(points):
            part = points[order[seen : seen + step]]
            turned = np.einsum("kij,nj->kni", turns[left], part)
            away = tree.query(turned.reshape(-1, 3))[0].reshape(len(left), len(part))
            within = away.max(axis=1) <= limit
            left, total = left[within], (total + away.sum(axis=1))[within]
            seen += len(part)
            step = seen
        return left, total / max(len(points), 1) * np.ones(len(left))

    @staticmethod
    def _nearest_turns(
        tree: Any, turns: "np.ndarray", points: "np.ndarray", keep: int
    ) -> "np.ndarray":
        """The rows of the *keep* of *turns* that lay *points* nearest *tree*'s on
        average, nearest first.

        What a turn's first points sum to is a floor under the whole, so each is measured
        only until it is sure to be past those, which takes most turns a few points.
        """
        import numpy as np

        count = len(points)
        away, order = np.empty((len(turns), count)), PointCloud._spread(count)

        def measure(rows: "np.ndarray", part: "np.ndarray") -> None:
            turned = np.einsum("kij,nj->kni", turns[rows], points[part])
            found, _ = tree.query(turned.reshape(-1, 3))
            away[rows[:, None], part] = found.reshape(len(rows), len(part))

        def so_far(rows: "np.ndarray", seen: int) -> "np.ndarray":
            return away[rows[:, None], order[:seen]].sum(axis=1)

        seen, left = min(16, count), np.arange(len(turns))
        measure(left, order[:seen])
        whole = np.argsort(so_far(left, seen))[:keep]
        measure(whole, order[seen:])
        bar = float(so_far(whole, count).max())
        left = np.delete(left, whole)
        while True:
            left = left[so_far(left, seen) <= bar * (1 + 1e-9)]
            if seen >= count or not left.size:
                break
            measure(left, order[seen : 2 * seen])
            seen = min(2 * seen, count)

        measured = np.r_[whole, left]
        return measured[np.argsort(away[measured].mean(axis=1))][:keep]

    @staticmethod
    def _turn_onto(points: "np.ndarray", twins: "np.ndarray") -> "np.ndarray":
        """The proper rotation that lays centered *points* nearest their *twins*, row for
        row (Kabsch): ``points @ R.T``. Never a reflection."""
        import numpy as np

        U, _, Vt = np.linalg.svd(points.T @ twins)
        side = np.sign(np.linalg.det(Vt.T @ U.T))
        return Vt.T @ np.diag([1.0, 1.0, side]) @ U.T

    @staticmethod
    def _lies_on(
        points: "np.ndarray", others: "np.ndarray", tolerance: float, tree: Any = None
    ) -> bool:
        """Whether each of *points* is within *tolerance* of one of *others*, and each of
        those of one of *points*. A few say no for most.

        Parameters:
            tree: *others*' own, where there is one (:meth:`_tree`).
        """
        tree = tree or PointCloud._tree(others)
        few = points[:: len(points) // 64 + 1]
        return (
            float(tree.query(few)[0].max()) <= tolerance
            and float(tree.query(points)[0].max()) <= tolerance
            and float(PointCloud._tree(points).query(others)[0].max()) <= tolerance
        )

    @staticmethod
    def _twin_dots(
        tree: Any,
        points: "np.ndarray",
        normals: "np.ndarray",
        tree_normals: "np.ndarray",
        tolerance: float,
    ) -> "np.ndarray":
        """How alike each of *points* and its twin in *tree* look: the dot product of
        their normals.

        Hard edges duplicate a position with different normals, and the wrong one of two
        coincident twins would veto a true rigid copy. So a point's twin is the
        best-agreeing of the four nearest that sit within *tolerance* (the nearest always
        counts).
        """
        import numpy as np

        dists, nn = tree.query(points, k=min(4, len(tree_normals)))
        eligible = dists <= tolerance
        eligible[:, 0] = True
        dots = np.einsum("pki,pi->pk", tree_normals[nn], normals)
        return np.where(eligible, dots, -np.inf).max(axis=1)

    @staticmethod
    def _refine_rotation(
        starts: "np.ndarray",
        p_a: "np.ndarray",
        p_b: "np.ndarray",
        n_a: Optional["np.ndarray"],
        n_b: Optional["np.ndarray"],
        tolerance: float,
        normal_threshold: float,
        tree: Any,
        iterations: int = 4,
    ) -> List["np.ndarray"]:
        """The coarse turns *starts* (*p_b* onto *p_a*) settled on the exact ones near
        them, best first: those that lay every point within *tolerance* and, where there
        are normals, agree as :meth:`pca_transform` asks.

        Pairs the nearest and solves for the turn that lays each on its twin
        (:meth:`_turn_onto`), a few times over: from the step of the search nearest a true
        copy's turn, that comes to rest on it.
        """
        found = []
        for R in starts:
            for _ in range(iterations):
                R = PointCloud._turn_onto(p_b, p_a[tree.query(p_b @ R.T)[1]])
            laid = p_b @ R.T
            away = tree.query(laid)[0]
            if float(away.max()) > tolerance:
                continue
            score = -float(away.mean())
            if n_a is not None and n_b is not None:
                dots = PointCloud._twin_dots(tree, laid, n_b @ R.T, n_a, tolerance)
                if float(dots.mean()) < normal_threshold or bool((dots < 0.0).any()):
                    continue
                score = float(dots.mean())
            found.append((score, R))
        return [R for _, R in sorted(found, key=lambda one: -one[0])]

    @staticmethod
    def pca_transform(
        points_a: "np.ndarray",
        points_b: "np.ndarray",
        tolerance: float = 0.001,
        robust: bool = False,
        sample_size: int = 500,
        symmetry_threshold: float = 0.1,
        normals_a: Optional["np.ndarray"] = None,
        normals_b: Optional["np.ndarray"] = None,
        normal_threshold: float = 0.8,
    ) -> Optional[List[float]]:
        """Transform that aligns ``points_b`` onto ``points_a`` via PCA axis alignment.

        Robust against vertex reordering — it aligns the principal axes of the two
        shapes, testing all 24 orthogonal alignments of the principal axes for the
        best fit.

        Parameters:
            points_a: (N, 3) array of points for the target shape.
            points_b: (N, 3) array of points for the source shape (to transform).
            tolerance: The farthest a point of either shape may lie from the other's
                nearest, once aligned.
            robust: If True, enables enhanced handling for:
                - Cylindrical symmetry (eigenvalue degeneracy)
                - Large point clouds (via sampling)
                - Arbitrary rotations (tests spin around symmetric axis)
            sample_size: Max points to use for KDTree queries when robust=True.
            symmetry_threshold: Relative eigenvalue difference to detect cylindrical
                symmetry. If two eigenvalues are within this ratio of each other,
                treat as symmetric.
            normals_a: Optional (N, 3) unit normals paired with ``points_a``.
            normals_b: Optional (N, 3) unit normals paired with ``points_b``.
                When both normal arrays are given, candidate rotations must also
                align the normals: among rotations whose point fit is within
                ``tolerance``, the one with the best normal agreement wins, and
                a winner whose mean normal dot falls below ``normal_threshold``
                is rejected. Point positions alone cannot distinguish a
                symmetric shape from its flipped twin (a flat plate maps onto
                itself under a 180° flip while its normals invert).
            normal_threshold: Minimum mean dot product for a normal-verified
                match (only used when normals are provided).

        Returns:
            A 16-element list representing the 4x4 transformation matrix
            (row-major). Returns None if no alignment is found within tolerance or
            if dependencies are unavailable.

        Note:
            Requires numpy. With no scipy the answer is the same and takes a few
            times longer (:class:`_Nearest`).
        """
        try:
            import numpy as np
            import itertools
        except ImportError:
            return None

        pts_a = np.array(points_a)
        pts_b = np.array(points_b)

        if len(pts_a) < 3 or len(pts_b) < 3:
            return None
        if not robust and len(pts_a) != len(pts_b):
            return None

        use_normals = normals_a is not None and normals_b is not None
        if use_normals:
            n_a = np.array(normals_a)
            n_b = np.array(normals_b)
            if len(n_a) != len(pts_a) or len(n_b) != len(pts_b):
                use_normals = False

        # 1. Centroids
        c_a = np.mean(pts_a, axis=0)
        c_b = np.mean(pts_b, axis=0)

        # 2. Center points
        p_a = pts_a - c_a
        p_b = pts_b - c_b

        # 3. PCA (Eigenvectors)
        cov_a = np.cov(p_a, rowvar=False)
        cov_b = np.cov(p_b, rowvar=False)

        val_a, vec_a = np.linalg.eigh(cov_a)
        val_b, vec_b = np.linalg.eigh(cov_b)

        # Sort by eigenvalue (descending)
        idx_a = np.argsort(val_a)[::-1]
        idx_b = np.argsort(val_b)[::-1]

        val_a = val_a[idx_a]
        val_b = val_b[idx_b]
        vec_a = vec_a[:, idx_a]
        vec_b = vec_b[:, idx_b]

        # Ensure right-handed coordinate systems
        if np.linalg.det(vec_a) < 0:
            vec_a[:, 2] *= -1
        if np.linalg.det(vec_b) < 0:
            vec_b[:, 2] *= -1

        # 4. Generate all 24 base rotations (cached for performance)
        if not hasattr(PointCloud, "_pca_base_rotations"):
            axes = [np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])]
            rotations = []
            for p in itertools.permutations([0, 1, 2]):
                for sx in [-1, 1]:
                    for sy in [-1, 1]:
                        col0 = axes[p[0]] * sx
                        col1 = axes[p[1]] * sy
                        col2 = np.cross(col0, col1)
                        P = np.column_stack((col0, col1, col2))
                        rotations.append(P)
            PointCloud._pca_base_rotations = rotations
        base_rotations = PointCloud._pca_base_rotations

        # 5. Symmetry detection and spin angles (robust mode only)
        sym_axis_b = None

        if robust:
            # Detect cylindrical symmetry
            def detect_symmetry(eigenvalues):
                e = eigenvalues
                max_e = max(abs(e[0]), abs(e[-1]))
                if max_e < 1e-9:
                    return None
                if abs(e[1] - e[2]) < symmetry_threshold * max_e:
                    return 0  # Symmetry around axis 0
                if abs(e[0] - e[1]) < symmetry_threshold * max_e:
                    return 2  # Symmetry around axis 2
                return None

            sym_axis_b = detect_symmetry(val_b)
            if sym_axis_b is not None:
                spin_angles = [
                    i * np.pi / 12 for i in range(24)
                ]  # 15-degree increments

            # Subsample ONLY the query side for performance (deterministic
            # stride — a random choice made matching nondeterministic).
            # The KDTree target side must stay dense: subsampling BOTH sides
            # removes a query point's true twin from the target set, so even
            # an exact copy at the exact rotation scores a nearest-neighbor
            # floor around the inter-vertex spacing and no candidate can
            # ever pass a tight tolerance (broke every >sample_size match).
            def subsample_idx(n):
                if n <= sample_size:
                    return np.arange(n)
                return np.linspace(0, n - 1, sample_size).astype(int)

            idx_b = subsample_idx(len(p_b))
            p_a_work = p_a
            p_b_work = p_b[idx_b]
            if use_normals:
                n_a_work = n_a
                n_b_work = n_b[idx_b]
        else:
            p_a_work = p_a
            p_b_work = p_b
            if use_normals:
                n_a_work = n_a
                n_b_work = n_b

        def axis_angle_matrix(axis, angle):
            c = np.cos(angle)
            s = np.sin(angle)
            t = 1 - c
            x, y, z = axis / np.linalg.norm(axis)
            return np.array(
                [
                    [t * x * x + c, t * x * y - z * s, t * x * z + y * s],
                    [t * x * y + z * s, t * y * y + c, t * y * z - x * s],
                    [t * x * z - y * s, t * y * z + x * s, t * z * z + c],
                ]
            )

        # 6. Assemble every candidate rotation (base orientations × spins).
        # The identity is always included explicitly: for DEGENERATE shapes
        # (near-equal eigenvalues — a cube, a sphere) eigh returns an
        # arbitrary basis per cloud, so no eigenvector-derived candidate is
        # guaranteed to align two already-aligned clouds.
        candidate_rotations = [np.eye(3)]
        for P in base_rotations:
            R_base = vec_a @ P @ vec_b.T
            if sym_axis_b is not None:
                spin_axis = vec_b[:, sym_axis_b]
                candidate_rotations.extend(
                    R_base @ axis_angle_matrix(spin_axis, angle)
                    for angle in spin_angles
                )
            else:
                candidate_rotations.append(R_base)

        # Each turn once: a quarter turn of the axes about a symmetric axis is six of its spins
        # too, so the 576 are 144, four times each.
        turns = np.array(candidate_rotations)  # (K, 3, 3)
        _, first = np.unique(turns.round(9) + 0.0, axis=0, return_index=True)
        turns = turns[np.sort(first)]

        # 7. Those that lay the points within tolerance, best first.
        tree = PointCloud._tree(p_a_work)
        within, avg_dists = PointCloud._turns_within(tree, turns, p_b_work, tolerance)
        fits = turns[within]
        if within.size and use_normals:
            # Among geometric fits, the rotation must also align shading. Point positions
            # alone cannot tell a symmetric shape from its flipped twin: the flip matches
            # every vertex while inverting every normal. A true rigid copy aligns EVERY
            # normal (float noise cannot drive a ~1 dot below zero), so a single flipped
            # normal (e.g. a small asymmetric feature on an otherwise symmetric part)
            # rejects the candidate outright.
            dots = PointCloud._twin_dots(
                tree,
                np.einsum("kij,nj->kni", fits, p_b_work).reshape(-1, 3),
                np.einsum("kij,nj->kni", fits, n_b_work).reshape(-1, 3),
                n_a_work,
                tolerance,
            ).reshape(len(fits), -1)
            agreements = dots.mean(axis=1)
            valid = (agreements >= normal_threshold) & ~(dots < 0.0).any(axis=1)
            fits = fits[valid][np.argsort(-agreements[valid], kind="stable")]
        else:
            fits = fits[np.argsort(avg_dists, kind="stable")]

        def holds(turn: "np.ndarray") -> bool:
            """Every point of both, not only those that were asked."""
            return PointCloud._lies_on(p_b @ turn.T, p_a, tolerance, tree)

        R = next(filter(holds, fits), None)
        if R is None and robust:
            # The discrete search quantizes spin around a symmetric axis to
            # 15° — a copy rotated by an arbitrary angle lands NEAR a
            # candidate but outside a tight tolerance.
            near = PointCloud._nearest_turns(tree, turns, p_b_work, PointCloud._REFINED)
            settled = PointCloud._refine_rotation(
                turns[near],
                p_a_work,
                p_b_work,
                n_a_work if use_normals else None,
                n_b_work if use_normals else None,
                tolerance,
                normal_threshold,
                tree,
            )
            R = next(filter(holds, settled), None)
        if R is None:
            return None

        # Construct 4x4 Matrix (Row-Major)
        T = c_a - R @ c_b

        M = np.eye(4)
        M[:3, :3] = R.T
        M[3, :3] = T

        return M.flatten().tolist()

    @staticmethod
    def nn_query(target: "np.ndarray", query: "np.ndarray", k: int = 1):
        """Nearest-neighbor distances/indices of *query* points against *target*.

        Always returns ``(dists, idx)`` shaped ``(len(query), k)``, with scipy or
        without. Caller clamps ``k <= len(target)``.
        """
        dists, idx = PointCloud._tree(target).query(query, k=k)
        return dists.reshape(-1, k), idx.reshape(-1, k)

    @staticmethod
    def traded(before: Any, after: Any, groups: Any, within: Any, own: bool = False) -> "np.ndarray":
        """Which points have the number of another part's point now: as booleans.

        Like parts joined in another order leave a mesh whose faces read the same by number, and whose
        numbers name other vertices. A part's did where each of its points stands where one did, and each
        place it left is taken, by the points of such parts. The rest keep their numbers: a part that an
        edit moved leaves a place empty, or stands where nothing did; one turned onto itself stands on
        its own places; and where the mesh moved as one, turned or mirrored, so did every number.

        Parameters:
            before: ``(n, 3)``.
            after: The same number of points, as they stand now.
            groups: Rows of points that belong together, ``(m, k)``: a mesh's faces. A part is what
                they join; a point in none is not asked.
            within: How near a place counts as being there, one distance or one a point.
            own: Name those two as well: a part on its own places, and a mesh moved as one. One dealt new
                numbers there stands just so, and only what its points carry can tell the two apart.

        Example:
            >>> before = [[0, 0, 0], [1, 0, 0], [5, 0, 0], [6, 0, 0]]
            >>> bool(PointCloud.traded(before, before[2:] + before[:2], [[0, 1], [2, 3]], 1e-6).all())
            True
        """
        import numpy as np
        from pythontk.math_utils._math_utils import MathUtils

        before, after = (np.asarray(p, dtype=float).reshape(-1, 3) for p in (before, after))
        count, groups = len(before), np.asarray(groups, dtype=np.int64)
        within = np.broadcast_to(np.asarray(within, dtype=float), count)
        part = np.asarray(MathUtils.connected_components(count, groups), dtype=np.int64)
        used = np.unique(groups)
        traded = PointCloud._took_places(before, after, part, used, within)
        if own or not traded.any():
            return traded
        if PointCloud._moved_as_one(*(rows[used] for rows in (before, after, part, within))):
            return np.zeros(count, dtype=bool)
        used = used[traded[used]]  # each part in a room of its own: what still takes places there takes its own
        room = part[:, None] * [4 * (np.ptp(before[used], axis=0).max() + within[used].max()), 0, 0]
        return traded & ~PointCloud._took_places(before + room, after + room, part, used, within)

    @staticmethod
    def _took_places(before, after, part, used, within) -> "np.ndarray":
        """The points, of those *used*, of each *part* that moved, whose points all stand where points of
        such parts did, and whose places are all taken by them: as booleans."""
        import numpy as np
        from pythontk.math_utils._math_utils import MathUtils
        from pythontk.math_utils.triangle_tree import TriangleTree

        may = np.zeros(int(part.max(initial=-1)) + 1, dtype=bool)
        may[part[used[np.linalg.norm(after - before, axis=1)[used] > within[used]]]] = True  # the parts that moved
        links = []
        # Does each stand where one of them did? One point of each first: most that moved did not trade. And
        # is each place taken by one of them?
        for places, points, first in ((before, after, True), (before, after, False), (after, before, False)):
            rows = used[may[part[used]]]
            places = TriangleTree(places[rows], np.repeat(np.arange(len(rows)), 3))
            asked = rows[np.unique(part[rows], return_index=True)[1]] if first else rows
            found = places.nearest(points[asked], within=within[asked]).triangles
            may[part[asked[found < 0]]] = False
            links.append(np.stack([part[asked], part[rows[found]]], axis=1)[found >= 0])
        # Those that take each other's places trade them together, or not at all.
        links = np.concatenate(links)
        joined = np.asarray(MathUtils.connected_components(len(may), links[may[links[:, 0]]]), dtype=np.int64)
        broken = np.zeros(len(may), dtype=bool)
        broken[joined[~may]] = True
        return (may & ~broken[joined])[part]

    @staticmethod
    def _moved_as_one(before, after, part, within) -> bool:
        """Whether one motion, turned or mirrored, took every point where it stands. Not where each part
        only slid, the way copies stand: two panes that traded places are each other's mirror image."""
        import numpy as np

        if not np.isfinite(after).all():
            return False
        moved, (_, first, of) = after - before, np.unique(part, return_index=True, return_inverse=True)
        if (np.linalg.norm(moved - moved[first][of], axis=1) <= within).all():
            return False
        flat = np.c_[before - before.mean(axis=0), np.ones(len(before))]
        due = flat @ np.linalg.lstsq(flat, after, rcond=None)[0]
        return bool((np.linalg.norm(due - after, axis=1) <= within).all())

    @staticmethod
    def match_one_to_one(sources, targets, tolerance: float = 1e-6) -> List[int]:
        """Pair each of *sources* with a distinct one of *targets* (as many):
        a source whose nearest target lies within *tolerance* and is no other
        source's nearest takes it outright, and the rest take the assignment
        with the least total squared distance among themselves
        (:meth:`MathUtils.linear_sum_assignment`). With no scipy, a rest past
        :attr:`EXACT_LIMIT` pairs nearest first instead (:meth:`_nearest_first`):
        the pure-Python solve would take minutes.

        So a set matched against its own mirror image -- each point's partner
        in it -- costs one :meth:`nn_query`, not an n x n cost matrix and its
        solve, which grow at least with the square of the points.

        Parameters:
            sources, targets: ``(n, d)`` points.
            tolerance: How near a source's nearest target must lie to be taken
                outright.

        Returns:
            For each source, the index of its target; each index once.

        Raises:
            ValueError: The counts differ.
        """
        import numpy as np

        from pythontk.math_utils._math_utils import MathUtils

        src = np.asarray(sources, dtype=float)
        dst = np.asarray(targets, dtype=float)
        if len(src) != len(dst):
            raise ValueError(
                f"match_one_to_one: {len(src)} sources for {len(dst)} targets."
            )
        n = len(src)
        if not n:
            return []
        src, dst = src.reshape(n, -1), dst.reshape(n, -1)
        dist, nearest = PointCloud.nn_query(dst, src)
        dist, nearest = dist[:, 0], nearest[:, 0]
        close = dist <= tolerance
        claims = np.bincount(nearest[close], minlength=n)
        sure = close & (claims[nearest] == 1)
        out = np.full(n, -1, dtype=int)
        out[sure] = nearest[sure]
        rest = np.flatnonzero(~sure)
        if rest.size:
            free = np.ones(n, dtype=bool)
            free[out[sure]] = False
            slots = np.flatnonzero(free)
            a, b = src[rest], dst[slots]
            try:
                from scipy.optimize import linear_sum_assignment  # noqa: F401

                exact = True
            except ImportError:
                exact = rest.size <= PointCloud.EXACT_LIMIT
            if not exact:
                out[rest] = slots[PointCloud._nearest_first(a, b)]
                return out.tolist()
            cost = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
            rows, cols = MathUtils.linear_sum_assignment(cost)
            out[rest[rows]] = slots[cols]
        return out.tolist()

    @staticmethod
    def _nearest_first(sources: "np.ndarray", targets: "np.ndarray") -> "np.ndarray":
        """A distinct index into *targets* (as many) for each of *sources*.

        In rounds: each still-unpaired source, nearest first, takes the first
        still-free of its eight nearest targets, and the rest ask again. Near
        :meth:`match_one_to_one`'s least total distance at one nearest-neighbor
        query a round, where the pure-Python solve grows with the cube.
        """
        import numpy as np

        out = np.full(len(sources), -1, dtype=int)
        unpaired = np.arange(len(sources))
        free = np.arange(len(targets))
        while unpaired.size:
            dist, nearest = PointCloud.nn_query(
                targets[free], sources[unpaired], k=min(8, free.size)
            )
            taken = np.zeros(free.size, dtype=bool)
            won = np.full(unpaired.size, -1)
            for i in np.argsort(dist[:, 0], kind="stable"):
                for j in nearest[i]:
                    if not taken[j]:
                        taken[j] = True
                        won[i] = j
                        break
            paired = won >= 0
            out[unpaired[paired]] = free[won[paired]]
            unpaired, free = unpaired[~paired], free[~taken]
        return out

    @staticmethod
    def match_clouds(
        points_a: "np.ndarray",
        points_b: "np.ndarray",
        tolerance: float = 0.001,
        scale_tolerance: float = 0.0,
        normals_a: Optional["np.ndarray"] = None,
        normals_b: Optional["np.ndarray"] = None,
        normal_threshold: float = 0.8,
        uvs_identical: Optional[Callable[[], bool]] = None,
        sample_size: int = 500,
        symmetry_threshold: float = 0.1,
    ) -> Tuple[bool, Optional[List[float]]]:
        """Whether two clouds of as many points are one, and the transform that lays the
        first on the second.

        Every point must lie within *tolerance* of its twin, and every point of both must
        be one: one vertex moved further makes another shape. The first of these that
        does it is taken:

        1. **As they lie, by number**.
        2. **Turned, by number**: a copy whose transform was baked into its points keeps
           their order, and the turn is solved outright. Before the places are asked: a
           symmetric body lies on itself in many ways, and one alone puts each point on
           its own twin, and with it what the point carries (a label's UV).
        3. **As they lie, by place** (CAD hard edges give a position several points, so a
           point's twin is the best shaded of the nearest).
        4. **Turned, by place**: :meth:`pca_transform`'s search.

        For the turns, both are centered and, where ``scale_tolerance > 0``, the second is
        brought to the first's RMS radius: UNIFORM size only, since a scale an axis would
        erase the proportions. *tolerance* is then at the first's size.

        The normals must agree too: a mean dot ``>= normal_threshold`` and none flipped.
        Positions alone cannot tell a symmetric shape from its flipped twin. Skipped where
        either array is missing or has another count.

        Parameters:
            uvs_identical: Asked where the points agree by number, or as they lie; the
                pair is refused where it returns False. Not asked of a turn found by
                place: UVs are compared by number, which means nothing there.

        Returns:
            ``(matched, matrix)`` — matrix is ``None`` where the two lie on each other
            already, or a flat 16-element ROW-MAJOR 4x4 (row-vector convention,
            translation in row 3) mapping cloud-a geometry onto cloud-b:
            ``p @ M = R·s·(p - c_a) + c_b``, the size in its linear block.
        """
        import numpy as np

        pts_a = np.asarray(points_a, dtype=float)
        pts_b = np.asarray(points_b, dtype=float)
        if len(pts_a) != len(pts_b):
            return False, None

        n_a = n_b = None
        if normals_a is not None and normals_b is not None:
            n_a = np.asarray(normals_a, dtype=float)
            n_b = np.asarray(normals_b, dtype=float)
            if len(n_a) != len(pts_a) or len(n_b) != len(pts_b):
                n_a = n_b = None

        def normals_agree(idx=None, idx_valid=None, turn=None) -> bool:
            # A true copy aligns EVERY normal (float noise cannot drive a ~1
            # dot below zero) — a single flipped normal rejects the match.
            if n_a is None:
                return True
            if idx is None:
                dots = np.sum(n_a * (n_b if turn is None else n_b @ turn.T), axis=1)
            else:
                cand = np.einsum("pki,pi->pk", n_b[idx], n_a)
                if idx_valid is not None:
                    cand = np.where(idx_valid, cand, -np.inf)
                dots = cand.max(axis=1)
            return float(dots.mean()) >= normal_threshold and not bool(
                (dots < 0.0).any()
            )

        # As they lie, by number. A failed normal check falls through rather than
        # rejecting: a turn may still align both points AND normals (a flipped-authored
        # plate matches under a real 180° rotation).
        if (
            len(pts_a) == 0
            or float(np.max(np.linalg.norm(pts_a - pts_b, axis=1))) <= tolerance
        ):
            if uvs_identical is not None and not uvs_identical():
                return False, None
            if len(pts_a) == 0 or normals_agree():
                return True, None

        # Turned: both centered.
        c_a = pts_a.mean(axis=0)
        c_b = pts_b.mean(axis=0)
        p_a = pts_a - c_a
        p_b = pts_b - c_b

        scale = 1.0
        if scale_tolerance > 0:
            # UNIFORM-scale matching: normalize the candidate's RMS radius
            # onto the target's, then run the SAME rigid verification.
            r_a = float(np.sqrt((p_a**2).sum(axis=1).mean()))
            r_b = float(np.sqrt((p_b**2).sum(axis=1).mean()))
            if r_a < 1e-12 or r_b < 1e-12:
                return False, None
            scale = r_a / r_b
            if abs(scale - 1.0) > 1e-9:
                p_b = p_b * scale

        # The turn of b onto a; as p @ R, a's onto b.
        turn = PointCloud._turn_onto(p_b, p_a)
        laid = np.linalg.norm(p_b @ turn.T - p_a, axis=1).max() <= tolerance
        if laid and normals_agree(turn=turn):
            if uvs_identical is not None and not uvs_identical():
                return False, None
        else:
            # As they lie, by place (the same points in another order).
            if PointCloud._lies_on(pts_a, pts_b, tolerance):
                if uvs_identical is not None and not uvs_identical():
                    return False, None
                dists, nn_idx = PointCloud.nn_query(pts_b, pts_a, k=min(4, len(pts_b)))
                idx_valid = dists <= tolerance
                idx_valid[:, 0] = True  # the nearest is always a candidate
                if normals_agree(idx=nn_idx, idx_valid=idx_valid):
                    return True, None
            matrix_list = PointCloud.pca_transform(
                p_a,
                p_b,
                tolerance=tolerance,
                robust=True,
                sample_size=sample_size,
                symmetry_threshold=symmetry_threshold,
                normals_a=n_a,
                normals_b=n_b,
                normal_threshold=normal_threshold,
            )
            if not matrix_list:
                return False, None
            turn = np.array(matrix_list, dtype=float).reshape(4, 4)[:3, :3].T

        # The second was solved for at the first's size: back to its own.
        m = np.eye(4)
        m[:3, :3] = turn / scale
        # Translation: T = c_b - (c_a @ M), row-vector convention, so that
        # p @ M = (1/s)·R.T·(p - c_a) + c_b.
        v_ca = np.array([c_a[0], c_a[1], c_a[2], 1.0])
        transformed = v_ca @ m
        m[3, 0] = c_b[0] - transformed[0]
        m[3, 1] = c_b[1] - transformed[1]
        m[3, 2] = c_b[2] - transformed[2]
        return True, m.flatten().tolist()

    @staticmethod
    def _stabilize_axes(
        axes: List["np.ndarray"], evals: "np.ndarray", centered: "np.ndarray"
    ) -> List["np.ndarray"]:
        """Make a PCA frame deterministic for identical geometry.

        ``eigh`` returns sign-arbitrary eigenvectors, and inside a degenerate
        (rotationally symmetric) eigen-subspace ANY orthogonal basis is
        valid — float noise then spins each copy's frame differently, so
        identical parts canonicalize to different local geometry and every
        comparison falls into the expensive robust path (and can outright
        fail at tight tolerance: a 15°-grid spin search cannot exactly align
        an 18°-per-segment cylinder).

        Anchors, all derived from the geometry itself (consistent across
        copies that share vertex order): the third moment along each axis
        fixes signs; the vertex farthest from the symmetry axis orients
        degenerate subspaces (immune to where vertex 0 happens to sit —
        first-vertex anchoring breaks on cones and lathed shapes whose
        leading vertex lies ON the axis).
        """
        import numpy as np

        ref = centered[0]
        span = max(abs(float(evals[0])), 1e-12)

        def anchored(vec: "np.ndarray") -> "np.ndarray":
            skew = float(np.sum(np.dot(centered, vec) ** 3))
            anchor = skew if abs(skew) > 1e-9 * span else float(np.dot(ref, vec))
            return -vec if anchor < 0 else vec

        def plane_anchor(axis: "np.ndarray") -> Optional["np.ndarray"]:
            """Unit direction ⊥ *axis* toward the vertex farthest from it."""
            offsets = centered - np.outer(np.dot(centered, axis), axis)
            radii = np.linalg.norm(offsets, axis=1)
            best = int(np.argmax(radii))
            if radii[best] <= 1e-9:
                return None  # all vertices on the axis
            return offsets[best] / radii[best]

        def eigh_fallback() -> List["np.ndarray"]:
            return [anchored(a) for a in axes]

        degenerate = [
            abs(float(evals[i]) - float(evals[i + 1])) < 0.05 * span for i in range(2)
        ]

        if all(degenerate):
            # Fully symmetric (sphere-like): anchor to the farthest vertex,
            # then the farthest off-that-axis vertex.
            norms = np.linalg.norm(centered, axis=1)
            best = int(np.argmax(norms))
            if norms[best] > 1e-9:
                a = centered[best] / norms[best]
                b = plane_anchor(a)
                if b is not None:
                    return [a, b, np.cross(a, b)]
            return eigh_fallback()  # point-like geometry — nothing to anchor

        for i in range(2):
            if degenerate[i]:
                # Re-anchor the degenerate pair (i, i+1) within its plane.
                other_idx = 2 - 2 * i  # the non-degenerate axis
                other = anchored(axes[other_idx])
                a = plane_anchor(other)
                if a is None:
                    break  # degenerate geometry — fall through
                axes_out: List["np.ndarray"] = [None, None, None]  # type: ignore[list-item]
                axes_out[other_idx] = other
                axes_out[i] = a
                axes_out[i + 1] = np.cross(other, a)
                return axes_out

        return eigh_fallback()

    @staticmethod
    def pca_basis(points: "np.ndarray") -> Optional[List[float]]:
        """Stabilized PCA rotation frame for a point cloud.

        Rows 0-2 of the returned matrix are the x/y/z basis vectors
        (descending eigenvalue order, right-handed: z = x×y), stabilized so
        identical geometry always yields the same frame (see
        :meth:`_stabilize_axes`) — the foundation of transform
        canonicalization, where copies must canonicalize to identical local
        point sets to match cheaply.

        Returns:
            Flat 16-element row-major 4x4 (rotation only, no translation),
            or ``None`` for fewer than 3 points.
        """
        import numpy as np

        pts = np.asarray(points, dtype=float)
        if len(pts) < 3:
            return None
        centroid = pts.mean(axis=0)
        centered = pts - centroid
        cov = np.cov(centered, rowvar=False)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]  # descending: axes[0] = largest
        axes = [evecs[:, i] for i in order]
        axes = PointCloud._stabilize_axes(axes, evals[order], centered)
        x_axis, y_axis = axes[0], axes[1]
        z_axis = np.cross(x_axis, y_axis)  # right-handed
        mat = np.eye(4)
        mat[0, :3] = x_axis
        mat[1, :3] = y_axis
        mat[2, :3] = z_axis
        return mat.flatten().tolist()

    @staticmethod
    def pca_eigenvalue_signature(points: "np.ndarray", precision: int = 3) -> Tuple:
        """Scale-invariant shape descriptor for signature bucketing.

        Sorted covariance eigenvalues, normalized by the largest (uniform-
        scale invariance) and quantized to *precision* decimals to ignore
        float noise. Empty tuple for 3 or fewer points (covariance of a
        near-degenerate cloud is meaningless for bucketing).
        """
        import numpy as np

        pts = np.asarray(points, dtype=float)
        if len(pts) <= 3:
            return ()
        centered = pts - pts.mean(axis=0)
        cov = np.cov(centered, rowvar=False)
        evals, _ = np.linalg.eigh(cov)
        max_eval = float(np.max(evals))
        if max_eval > 1e-6:
            evals = evals / max_eval
        return tuple(
            sorted(0.0 if e == 0.0 else round(float(e), precision) for e in evals)
        )

    @staticmethod
    def cluster_by_distance(
        points: Sequence[Sequence[float]], threshold: float
    ) -> List[List[int]]:
        """Group points into clusters linked by proximity (threshold flood-fill).

        Two points join the same cluster when they are within ``threshold`` of each
        other (Euclidean); clusters grow transitively (single-link), so a chain of
        near-neighbors forms one cluster even when its ends are far apart. A spatial
        hash grid sized to ``threshold`` keeps this ~O(N) — each point only compares
        against the 3**d surrounding cells — while giving the same result as the
        naive O(N^2) pairwise scan.

        Parameters:
            points: Sequence of equal-length coordinate tuples (any dimensionality).
            threshold: Maximum gap between two points for them to link.

        Returns:
            List of clusters, each a list of indices into ``points`` (clusters in
            first-seen order). An empty input yields ``[]``.

        Example:
            cluster_by_distance([(0, 0, 0), (1, 0, 0), (50, 0, 0)], threshold=5)
            # [[0, 1], [2]]
        """
        pts = [tuple(p) for p in points]
        n = len(pts)
        if n == 0:
            return []
        if n == 1:
            return [[0]]

        dims = len(pts[0])
        threshold_sq = threshold * threshold
        # Cell size == threshold guarantees any two points within threshold land in
        # the same or an adjacent cell, so the 3**d neighborhood is exact.
        cell = threshold if threshold > 0 else 1.0

        def cell_of(p):
            return tuple(int(c // cell) for c in p)

        grid = {}
        for i, p in enumerate(pts):
            grid.setdefault(cell_of(p), []).append(i)

        # Offsets for the 3**d cells surrounding (and including) a point's own cell.
        offsets = [()]
        for _ in range(dims):
            offsets = [o + (d,) for o in offsets for d in (-1, 0, 1)]

        clusters = []
        processed = set()
        for i in range(n):
            if i in processed:
                continue
            cluster = [i]
            processed.add(i)
            queue = [i]
            while queue:
                cur = queue.pop()
                p1 = pts[cur]
                base = cell_of(p1)
                for off in offsets:
                    key = tuple(base[d] + off[d] for d in range(dims))
                    for cand in grid.get(key, ()):
                        if cand in processed:
                            continue
                        p2 = pts[cand]
                        dist_sq = sum((p1[d] - p2[d]) ** 2 for d in range(dims))
                        if dist_sq <= threshold_sq:
                            processed.add(cand)
                            cluster.append(cand)
                            queue.append(cand)
            clusters.append(cluster)
        return clusters

    #: What :meth:`order_points` orders by: ``auto`` (the axis the points are
    #: most spread along), a world axis (signed position along it), or
    #: ``distance`` (unsigned, from a reference point).
    ORDERS = ("auto", "x", "y", "z", "distance")

    @staticmethod
    def _quantize(value: float, tolerance: float):
        """*value* on a grid *tolerance* fine (exact when *tolerance* <= 0)."""
        return round(value / tolerance) if tolerance > 0 else value

    @classmethod
    def spread_axis(
        cls, points: Sequence[Sequence[float]], tolerance: float = 1e-3
    ) -> str:
        """The world axis the points are most spread along: ``"x"``, ``"y"`` or ``"z"``.

        The axis with the longest extent (max minus min), measured on the same
        *tolerance* grid as :meth:`order_points`, so float noise cannot pick it;
        a tie goes to ``x``, then ``y``. An axis, never a diagonal: what it
        answers is which world axis a row of things is numbered along.

        Example:
            spread_axis([(0, 9, 0), (0.1, -9, 0)])  # 'y'
        """
        pts = [tuple(p) for p in points]
        if not pts:
            return "x"
        extents = []
        for axis in range(3):
            values = [cls._quantize(p[axis], tolerance) for p in pts]
            extents.append(max(values) - min(values))
        return "xyz"[max(range(3), key=lambda a: (extents[a], -a))]

    @classmethod
    def order_points(
        cls,
        points: Sequence[Tuple[object, Sequence[float]]],
        order_by: str = "auto",
        reference: Sequence[float] = (0.0, 0.0, 0.0),
        tolerance: float = 1e-3,
        reverse: bool = False,
    ) -> List[object]:
        """Order keyed points by position, deterministically -- a row numbered along the row.

        The model behind a "number these by location" tool, host-free: each
        host reads its objects' positions and hands them over, so every host
        numbers the same layout the same way.

        - An axis (``"x"`` / ``"y"`` / ``"z"``) orders by SIGNED position along
          it, so the two sides of the origin never tie. Ties go to the other two
          axes in x, y, z order.
        - ``"auto"`` is the axis :meth:`spread_axis` picks: the one the points
          are most spread along.
        - ``"distance"`` orders by unsigned distance from *reference*; ties go
          to the x, then y, then z position.

        Positions and distances are compared on a *tolerance* grid, so float
        noise (a rotated copy measuring 3.975473492743022 against
        3.9754734927430215) cannot decide a tie; a remaining tie goes to the
        key, in natural order (``post2`` before ``post10``) -- never to the
        order the points arrived in.

        Parameters:
            points: ``[(key, (x, y, z)), ...]``. A key is anything; its ``str``
                is the last tiebreak, so it should be stable (a name or a path,
                not an object's ``repr``).
            order_by: One of :attr:`ORDERS`.
            reference: The point ``"distance"`` measures from.
            tolerance: The comparison grid, in the points' units; ``0`` compares
                exactly.
            reverse: Reverse the whole order (the far end first).

        Returns:
            The keys, ordered.

        Raises:
            ValueError: *order_by* is not one of :attr:`ORDERS`.

        Example:
            order_points([("e", (3, 0, 0)), ("w", (-3, 0, 0))], "x")  # ['w', 'e']
        """
        mode = (order_by or "auto").lower()
        if mode not in cls.ORDERS:
            raise ValueError(f"order_by {order_by!r} is not one of {list(cls.ORDERS)}")
        entries = [(key, tuple(float(c) for c in pos)) for key, pos in points]
        if mode == "auto":
            mode = cls.spread_axis([pos for _key, pos in entries], tolerance)

        def q(value):
            return cls._quantize(value, tolerance)

        if mode == "distance":
            ref = tuple(float(c) for c in reference)

            def primary(pos):
                gap = sum((pos[i] - ref[i]) ** 2 for i in range(3)) ** 0.5
                return (q(gap),) + tuple(q(c) for c in pos)

        else:
            first = "xyz".index(mode)
            axes = [first] + [a for a in range(3) if a != first]

            def primary(pos):
                return tuple(q(pos[a]) for a in axes)

        ordered = sorted(
            entries,
            key=lambda e: (primary(e[1]), StrUtils.natural_sort_key(str(e[0]))),
        )
        keys = [key for key, _pos in ordered]
        return keys[::-1] if reverse else keys

    @staticmethod
    def hash_points(points, precision=4):
        """Hash the given list of point values (fixed-point, position-stable).

        Parameters:
            points (list): A list of point values as tuples.
            precision (int): Number of decimal places retained in the fixed-point
                representation (e.g. 4 retains 4 decimals).

        Returns:
            (list) list(s) of hashed tuples.

        Example:
            hash_points([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)])  # [hash values]
            hash_points([[(1.0, 2.0, 3.0)], [(4.0, 5.0, 6.0)]])  # [[..], [..]]
        """
        nested = IterUtils.nested_depth(points) > 1
        sets = points if nested else [points]

        def clamp(p):
            return int(p * 10**precision)

        result = []
        for pset in sets:
            result.append([hash(tuple(map(clamp, i))) for i in pset])
        return CoreUtils.format_return(result, nested)

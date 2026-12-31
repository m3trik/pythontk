# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.geo_utils.pointcloud (PointCloud) — unordered point-set
geometry: PCA alignment, proximity clustering, positional hashing. Relocated
from test_math.py when the geometry cluster moved out of MathUtils.
"""

import contextlib
import sys
import unittest
from unittest import mock

import numpy as np

from pythontk.geo_utils.pointcloud import PointCloud


class TestPcaTransform(unittest.TestCase):
    def test_pca_transform_identity(self):
        """Identical points -> a valid 4x4 (16-element) matrix."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not available")

        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        try:
            result = PointCloud.pca_transform(pts, pts, tolerance=0.001)
        except (ImportError, ValueError) as e:
            if "binary incompatibility" in str(e) or "numpy" in str(e).lower():
                self.skipTest(f"scipy/numpy incompatibility: {e}")
            raise
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 16)  # 4x4 matrix

    def test_pca_transform_translated(self):
        """Finds a translation."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not available")

        pts_a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        pts_b = pts_a + np.array([10, 20, 30])  # Translated copy
        try:
            result = PointCloud.pca_transform(pts_a, pts_b, tolerance=0.1)
        except (ImportError, ValueError) as e:
            if "binary incompatibility" in str(e) or "numpy" in str(e).lower():
                self.skipTest(f"scipy/numpy incompatibility: {e}")
            raise
        self.assertIsNotNone(result)

    def test_pca_transform_rotated(self):
        """Finds a rotation alignment."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not available")

        # Create a shape
        pts_a = np.array(
            [[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0], [1, 0.5, 0.5]], dtype=float
        )

        # Rotate 90 degrees around Z axis
        theta = np.pi / 2
        R = np.array(
            [
                [np.cos(theta), -np.sin(theta), 0],
                [np.sin(theta), np.cos(theta), 0],
                [0, 0, 1],
            ]
        )
        pts_b = pts_a @ R.T

        try:
            result = PointCloud.pca_transform(pts_a, pts_b, tolerance=0.1)
        except (ImportError, ValueError) as e:
            if "binary incompatibility" in str(e) or "numpy" in str(e).lower():
                self.skipTest(f"scipy/numpy incompatibility: {e}")
            raise
        self.assertIsNotNone(result)

    def test_pca_transform_insufficient_points(self):
        """Too few points -> None."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not available")

        pts = np.array([[0, 0, 0], [1, 1, 1]], dtype=float)
        try:
            result = PointCloud.pca_transform(pts, pts, tolerance=0.1)
        except (ImportError, ValueError) as e:
            if "binary incompatibility" in str(e) or "numpy" in str(e).lower():
                self.skipTest(f"scipy/numpy incompatibility: {e}")
            raise
        self.assertIsNone(result)

    def test_pca_transform_no_match(self):
        """None when shapes don't match."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not available")

        pts_a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        pts_b = np.array(
            [[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], dtype=float
        )  # Different scale
        try:
            result = PointCloud.pca_transform(pts_a, pts_b, tolerance=0.001)
        except (ImportError, ValueError) as e:
            if "binary incompatibility" in str(e) or "numpy" in str(e).lower():
                self.skipTest(f"scipy/numpy incompatibility: {e}")
            raise
        self.assertIsNone(result)

    def test_pca_transform_robust_mode(self):
        """Robust mode handles different point counts."""
        try:
            import numpy as np
            from scipy.spatial import KDTree  # noqa: F401
        except (ImportError, ValueError) as e:
            self.skipTest(f"numpy or scipy not available: {e}")

        np.random.seed(42)
        pts_a = np.random.rand(100, 3)
        pts_b = np.random.rand(80, 3)  # Different count

        try:
            # Robust mode should handle different point counts
            result = PointCloud.pca_transform(pts_a, pts_b, tolerance=10.0, robust=True)
        except (ImportError, ValueError) as e:
            if "binary incompatibility" in str(e) or "numpy" in str(e).lower():
                self.skipTest(f"scipy/numpy incompatibility: {e}")
            raise
        # May or may not find a match depending on data, but shouldn't crash
        self.assertTrue(result is None or len(result) == 16)

    def test_pca_transform_caching(self):
        """Caches base rotations on the class."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not available")

        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)

        try:
            # First call creates cache
            PointCloud.pca_transform(pts, pts, tolerance=0.1)
        except (ImportError, ValueError) as e:
            if "binary incompatibility" in str(e) or "numpy" in str(e).lower():
                self.skipTest(f"scipy/numpy incompatibility: {e}")
            raise

        # Verify cache exists
        self.assertTrue(hasattr(PointCloud, "_pca_base_rotations"))
        self.assertEqual(len(PointCloud._pca_base_rotations), 24)


class TestClusterByDistance(unittest.TestCase):
    @staticmethod
    def _normalize_clusters(clusters):
        """Order-independent comparison form: a set of frozensets of indices."""
        return {frozenset(c) for c in clusters}

    def test_cluster_by_distance_two_groups(self):
        """Two tight groups separated by a large gap -> two clusters."""
        points = [(0, 0, 0), (1, 0, 0), (50, 0, 0), (51, 0, 0)]
        clusters = PointCloud.cluster_by_distance(points, threshold=5)
        self.assertEqual(
            self._normalize_clusters(clusters),
            {frozenset({0, 1}), frozenset({2, 3})},
        )

    def test_cluster_by_distance_transitive_chain(self):
        """Single-link: a chain of near-neighbors forms ONE cluster even though its ends
        are farther apart than the threshold."""
        points = [(0, 0, 0), (4, 0, 0), (8, 0, 0), (12, 0, 0)]
        clusters = PointCloud.cluster_by_distance(points, threshold=5)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(set(clusters[0]), {0, 1, 2, 3})

    def test_cluster_by_distance_threshold_is_inclusive(self):
        """Points exactly ``threshold`` apart link (<= comparison)."""
        points = [(0, 0, 0), (10, 0, 0)]
        self.assertEqual(len(PointCloud.cluster_by_distance(points, threshold=10)), 1)
        self.assertEqual(len(PointCloud.cluster_by_distance(points, threshold=9.9)), 2)

    def test_cluster_by_distance_matches_naive(self):
        """The spatial-hash result equals the naive O(N^2) single-link grouping on a
        scattered set (the grid is an optimization, not a behavior change)."""
        import random

        rng = random.Random(7)
        points = [
            (rng.uniform(0, 100), rng.uniform(0, 100), rng.uniform(0, 100))
            for _ in range(60)
        ]
        threshold = 12.0

        # Naive union-find single-link reference.
        parent = list(range(len(points)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        t_sq = threshold * threshold
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                d = sum((points[i][k] - points[j][k]) ** 2 for k in range(3))
                if d <= t_sq:
                    parent[find(i)] = find(j)
        naive = {}
        for i in range(len(points)):
            naive.setdefault(find(i), []).append(i)

        self.assertEqual(
            self._normalize_clusters(PointCloud.cluster_by_distance(points, threshold)),
            self._normalize_clusters(naive.values()),
        )

    def test_cluster_by_distance_edge_cases(self):
        """Empty -> []; single point -> one singleton cluster; 2D points supported."""
        self.assertEqual(PointCloud.cluster_by_distance([], threshold=5), [])
        self.assertEqual(
            PointCloud.cluster_by_distance([(1, 2, 3)], threshold=5), [[0]]
        )
        clusters = PointCloud.cluster_by_distance(
            [(0, 0), (1, 0), (40, 40)], threshold=5
        )
        self.assertEqual(
            self._normalize_clusters(clusters), {frozenset({0, 1}), frozenset({2})}
        )


class TestHashPoints(unittest.TestCase):
    def test_flat_list_hashes_per_point(self):
        h = PointCloud.hash_points([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)])
        self.assertEqual(len(h), 2)
        self.assertNotEqual(h[0], h[1])

    def test_position_stable_within_precision(self):
        # Two points equal to the retained precision hash identically.
        a = PointCloud.hash_points([(1.00001, 2.0, 3.0)], precision=4)
        b = PointCloud.hash_points([(1.00002, 2.0, 3.0)], precision=4)
        self.assertEqual(a, b)

    def test_nested_lists_preserve_structure(self):
        h = PointCloud.hash_points([[(1.0, 2.0, 3.0)], [(4.0, 5.0, 6.0)]])
        self.assertEqual(len(h), 2)
        self.assertEqual(len(h[0]), 1)


def _np():
    try:
        import numpy as np

        return np
    except ImportError:
        return None


def _asym_cloud(np, n=60, seed=7):
    """Deterministic asymmetric jittered cloud (no rotational symmetry)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1.0, 1.0, size=(n, 3))
    pts[:, 0] *= 3.0  # stretch: distinct eigenvalues
    pts[:, 1] *= 1.7
    return pts


def _rot(np, axis, theta):
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    c, s, t = np.cos(theta), np.sin(theta), 1 - np.cos(theta)
    return np.array(
        [
            [t * x * x + c, t * x * y - z * s, t * x * z + y * s],
            [t * x * y + z * s, t * y * y + c, t * y * z - x * s],
            [t * x * z - y * s, t * y * z + x * s, t * z * z + c],
        ]
    )


def _apply_row_matrix(np, pts, flat16):
    """Row-vector convention: p_h @ M."""
    m = np.array(flat16, dtype=float).reshape(4, 4)
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    return (pts_h @ m)[:, :3]


class TestMatchClouds(unittest.TestCase):
    """The shared auto-instancer verification pipeline."""

    def setUp(self):
        self.np = _np()
        if self.np is None:
            self.skipTest("numpy not available")

    def test_identical_ordered(self):
        np = self.np
        pts = _asym_cloud(np)
        ok, m = PointCloud.match_clouds(pts, pts.copy())
        self.assertTrue(ok)
        self.assertIsNone(m)  # identity match carries no matrix

    def test_reordered_identity(self):
        np = self.np
        pts = _asym_cloud(np)
        rng = np.random.default_rng(1)
        perm = rng.permutation(len(pts))
        ok, m = PointCloud.match_clouds(pts, pts[perm])
        self.assertTrue(ok)
        self.assertIsNone(m)

    def test_count_mismatch_rejects(self):
        np = self.np
        pts = _asym_cloud(np)
        ok, m = PointCloud.match_clouds(pts, pts[:-1])
        self.assertFalse(ok)
        self.assertIsNone(m)

    def test_empty_clouds_are_identical(self):
        """Two zero-point clouds match as identity (stage-1 short-circuit)."""
        np = self.np
        empty = np.empty((0, 3))
        ok, m = PointCloud.match_clouds(empty, empty)
        self.assertTrue(ok)
        self.assertIsNone(m)

    def test_rotated_copy_matches_with_matrix(self):
        np = self.np
        pts_a = _asym_cloud(np)
        R = _rot(np, (0.3, 1.0, 0.2), 0.9)
        offset = np.array([5.0, -2.0, 3.0])
        pts_b = pts_a @ R.T + offset
        ok, m = PointCloud.match_clouds(pts_a, pts_b, tolerance=0.001)
        self.assertTrue(ok)
        self.assertIsNotNone(m)
        # The matrix maps cloud-a geometry onto cloud-b.
        mapped = _apply_row_matrix(np, pts_a, m)
        dists, _ = PointCloud.nn_query(pts_b, mapped, k=1)
        self.assertLess(float(dists.max()), 0.01)

    def test_uniform_scaled_copy(self):
        np = self.np
        pts_a = _asym_cloud(np)
        R = _rot(np, (0, 0, 1), 0.5)
        pts_b = (pts_a @ R.T) * 0.6 + np.array([10.0, 0.0, 0.0])
        # Strict mode rejects a scaled copy...
        ok_strict, _ = PointCloud.match_clouds(pts_a, pts_b, tolerance=0.001)
        self.assertFalse(ok_strict)
        # ...scale mode matches and the matrix carries the true size.
        ok, m = PointCloud.match_clouds(
            pts_a, pts_b, tolerance=0.001, scale_tolerance=1.0
        )
        self.assertTrue(ok)
        mapped = _apply_row_matrix(np, pts_a, m)
        dists, _ = PointCloud.nn_query(pts_b, mapped, k=1)
        self.assertLess(float(dists.max()), 0.01)

    def test_uvs_identical_callback_rejects(self):
        np = self.np
        pts = _asym_cloud(np)
        ok, m = PointCloud.match_clouds(pts, pts.copy(), uvs_identical=lambda: False)
        self.assertFalse(ok)

    def test_half_flipped_normals_reject(self):
        np = self.np
        pts = _asym_cloud(np)
        normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(pts), 1))
        flipped = normals.copy()
        flipped[: len(pts) // 2] *= -1.0  # no rigid rotation aligns these
        ok, _ = PointCloud.match_clouds(
            pts, pts.copy(), normals_a=normals, normals_b=flipped
        )
        self.assertFalse(ok)

    def test_matching_normals_pass(self):
        np = self.np
        pts = _asym_cloud(np)
        normals = np.tile(np.array([0.0, 0.0, 1.0]), (len(pts), 1))
        ok, _ = PointCloud.match_clouds(
            pts, pts.copy(), normals_a=normals, normals_b=normals.copy()
        )
        self.assertTrue(ok)

    def test_rotated_copy_matches_without_scipy(self):
        """The brute-force fallback must still solve a rotated copy."""
        np = self.np
        pts_a = _asym_cloud(np)
        R = _rot(np, (0, 0, 1), np.pi / 2)
        pts_b = pts_a @ R.T
        with mock.patch.dict(sys.modules, {"scipy": None, "scipy.spatial": None}):
            ok, m = PointCloud.match_clouds(pts_a, pts_b, tolerance=0.001)
        self.assertTrue(ok)
        self.assertIsNotNone(m)
        mapped = _apply_row_matrix(np, pts_a, m)
        dists, _ = PointCloud.nn_query(pts_b, mapped, k=1)
        self.assertLess(float(dists.max()), 0.01)


class TestMatchCloudsHoldsEveryPoint(unittest.TestCase):
    """One vertex an edit moved makes another shape, however many there are.

    A turned copy was accepted on the average distance of at most 500 of its points, asked
    one way: the auto-instancer replaced an edited copy by the unedited one. Fixed:
    2026-12-24
    """

    def setUp(self):
        self.np = _np()
        if self.np is None:
            self.skipTest("numpy not available")
        self.cloud = _asym_cloud(self.np, 3000)
        self.turn = _rot(self.np, (0.3, 1.0, 0.2), 0.9)

    def _match(self, a, b, scipy=True, **options):
        without = {"scipy": None, "scipy.spatial": None}
        with contextlib.nullcontext() if scipy else mock.patch.dict(sys.modules, without):
            return PointCloud.match_clouds(a, b, tolerance=0.001, **options)

    def test_an_edited_copy_is_another_shape(self):
        np, a = self.np, self.cloud
        shuffled = np.random.default_rng(3).permutation(len(a))
        for name, b in {
            "as it lies": a,
            "turned": a @ self.turn.T + (5, -2, 3),
            "turned, half the size": a @ self.turn.T * 0.5,
        }.items():
            edited = b.copy()
            edited[1234] += (0.0, 0.05, 0.0)
            options = {"scale_tolerance": 1.0} if "size" in name else {}
            for order in (slice(None), shuffled):
                for scipy in (True, False):
                    with self.subTest(name, shuffled=order is shuffled, scipy=scipy):
                        self.assertTrue(self._match(a, b[order], scipy, **options)[0])
                        self.assertFalse(
                            self._match(a, edited[order], scipy, **options)[0]
                        )

    def test_a_point_only_one_of_them_has_is_looked_for_both_ways(self):
        """Two points on one place in one cloud, one of them elsewhere in the other: each
        of the first's lies on the second."""
        a = self.cloud[:80].copy()
        b = a.copy()
        a[7] = a[8]
        for name, b in {"as it lies": b[::-1], "turned": b[::-1] @ self.turn.T}.items():
            with self.subTest(name):
                self.assertFalse(self._match(a, b)[0])
                self.assertFalse(self._match(b, a)[0])

    def test_a_copy_that_kept_its_numbers_is_solved_outright(self):
        """Its turn is one equation: no turn is tried."""
        np, a = self.np, self.cloud
        with mock.patch.object(PointCloud, "pca_transform", side_effect=AssertionError):
            matched, m = self._match(a, a @ self.turn.T + (5, -2, 3))
        self.assertTrue(matched)
        laid = _apply_row_matrix(np, a, m) - (a @ self.turn.T + (5, -2, 3))
        self.assertLess(float(np.abs(laid).max()), 1e-9)

    def test_a_symmetric_body_is_turned_by_its_numbers(self):
        """A barrel turned by one of its sides in its points lies on the first as it is, on
        another side: its label stood there too. Fixed: 2026-12-25"""
        np = self.np
        around = np.arange(12) * np.pi / 6
        ring = np.c_[np.cos(around), np.sin(around), 0 * around]
        barrel = np.r_[ring, ring + (0, 0, 3)]
        turn = _rot(np, (0, 0, 1), np.pi / 3)
        for b in (barrel @ turn.T, barrel @ turn.T + (5, 0, 0)):
            matched, m = self._match(barrel, b)
            self.assertTrue(matched)
            self.assertIsNotNone(m)
            np.testing.assert_allclose(_apply_row_matrix(np, barrel, m), b, atol=1e-9)

    def test_a_mirrored_copy_is_another_shape(self):
        self.assertFalse(self._match(self.cloud, self.cloud * (-1, 1, 1))[0])


class TestMatchCloudsWithoutScipy(unittest.TestCase):
    """The numpy path: the same answers, in a time a dense mesh can wait for.

    A shape as wide one way as the other is tried in 577 turns. For each, every point was
    measured to every other and the lot sorted: 7 s of processor time for one pair of 642
    points, 18 s for one of 2,562. And none was refined, so a copy spun
    between two steps of the search was no copy. Fixed: 2026-12-24
    """

    NO_SCIPY = {"scipy": None, "scipy.spatial": None, "scipy.optimize": None}

    def setUp(self):
        self.np = _np()
        if self.np is None:
            self.skipTest("numpy not available")

    def _knob(self, rings=6, around=24):
        """A knob of three lobes, narrower at the top, and which way each point looks. Its
        principal axes say nothing of how it is spun, and it lies on itself in three spins."""
        np = self.np
        angle, height = np.meshgrid(
            np.arange(around) * 2 * np.pi / around, np.linspace(0.0, 4.0, rings)
        )
        ways = np.stack([np.cos(angle), np.sin(angle), 0 * angle], axis=-1).reshape(-1, 3)
        wide = (1 + 0.1 * np.cos(3 * angle)) * (1.5 - 0.1 * height)
        return ways * wide.reshape(-1, 1) + (0, 0, 1) * height.reshape(-1, 1), ways

    def _lumpy(self, count):
        """Points spread over an uneven closed surface, and which way each looks."""
        np = self.np
        i = np.arange(count) + 0.5
        polar, around = np.arccos(1 - 2 * i / count), np.pi * (1 + 5**0.5) * i
        ways = np.stack(
            [np.cos(around) * np.sin(polar), np.sin(around) * np.sin(polar), np.cos(polar)],
            axis=1,
        )
        lumps = 1 + 0.15 * np.sin(5 * ways[:, :1]) + 0.1 * np.cos(3 * ways[:, 1:2])
        return ways * lumps * (3.0, 1.9, 1.2), ways

    def _match(self, a, b, scipy, **options):
        # Not patched at all with scipy: a module first imported inside is dropped after.
        without = mock.patch.dict(sys.modules, self.NO_SCIPY)
        with contextlib.nullcontext() if scipy else without:
            return PointCloud.match_clouds(
                a[0], b[0], normals_a=a[1], normals_b=b[1], **options
            )

    def _turned(self, cloud, axis, angle, offset=(0.0, 0.0, 0.0), size=1.0):
        turn = _rot(self.np, axis, angle)
        return cloud[0] @ turn.T * size + offset, cloud[1] @ turn.T

    def test_a_copy_spun_between_two_steps_of_the_search_is_found(self):
        np = self.np
        a = self._knob()
        b = self._turned(a, (0, 0, 1), np.radians(7.0), (5.0, 1.0, 0.0))
        matched, matrix = self._match(a, b, scipy=False)
        self.assertTrue(matched)
        dists, _ = PointCloud.nn_query(b[0], _apply_row_matrix(np, a[0], matrix))
        self.assertLess(float(dists.max()), 1e-6)

    def test_the_answers_are_scipys(self):
        try:
            import scipy.spatial  # noqa: F401
        except ImportError:
            self.skipTest("scipy not available")
        np = self.np
        knob, lumpy = self._knob(), self._lumpy(300)
        moved = lumpy[0].copy()
        moved[:20] *= 1.2
        plate = np.array([(x, y, 0.0) for x in range(5) for y in range(3)])
        up = np.tile((0.0, 0.0, 1.0), (len(plate), 1))
        cases = {
            "turned": (lumpy, self._turned(lumpy, (1, 2, 3), 1.1, (9, 0, 4)), {}),
            "a quarter turn": (lumpy, self._turned(lumpy, (0, 0, 1), np.pi / 2), {}),
            "spun": (knob, self._turned(knob, (0, 0, 1), 0.4), {}),
            "spun and tipped": (knob, self._turned(knob, (1, 1, 0), 0.4), {}),
            "of another size": (
                lumpy,
                self._turned(lumpy, (3, 1, 0), 0.8, size=0.5),
                {"scale_tolerance": 1.0},
            ),
            "size held": (lumpy, self._turned(lumpy, (3, 1, 0), 0.8, size=0.5), {}),
            "another shape": (lumpy, self._turned((moved, lumpy[1]), (0, 1, 0), 0.5), {}),
            "a plate, flipped": ((plate, up), (plate + (9, 0, 0), -up), {}),
            "a plate, one normal off": (
                (plate, up),
                (plate + (9, 0, 0), np.vstack([-up[:1], up[1:]])),
                {},
            ),
        }
        found = {}
        for name, (a, b, options) in cases.items():
            with self.subTest(name):
                (one, with_it), (other, without) = (
                    self._match(a, b, scipy, **options) for scipy in (True, False)
                )
                found[name] = other
                self.assertEqual(other, one)
                self.assertEqual(without is None, with_it is None)
                for matrix in (with_it, without):
                    if matrix is not None:  # which of a shape's equal turns is not said
                        laid = _apply_row_matrix(np, a[0], matrix)
                        dists, _ = PointCloud.nn_query(b[0], laid)
                        self.assertLess(float(dists.max()), 1e-6)
        self.assertEqual(
            [name for name, same in found.items() if not same],
            ["size held", "another shape", "a plate, one normal off"],
        )

    def test_a_turned_copy_sorts_few_distances(self):
        """Counted, not timed: 187 million were for this pair."""
        np = self.np
        sort, sorted_ = np.argpartition, []

        def counted(distances, *args, **options):
            sorted_.append(distances.size)
            return sort(distances, *args, **options)

        a = self._knob(rings=27)
        with mock.patch.object(np, "argpartition", counted):
            matched, _ = self._match(a, self._turned(a, (0, 0, 1), 0.4), scipy=False)
        self.assertTrue(matched)
        self.assertLess(sum(sorted_), 5_000_000)

    def test_a_turn_is_measured_no_further_than_it_takes(self):
        """How many points are looked up, of the 500 each of 577 turns has: the turns that
        are the same turn count once, and one that is sure to be too far is left."""
        lumpy, knob = self._lumpy(642), self._knob(rings=27)
        moved = knob[0].copy()
        moved[::3] *= (1.0, 1.0, 1.1)
        cases = {
            "a turned copy": (lumpy, self._turned(lumpy, (1, 2, 3), 1.1), True, 5_000),
            "spun": (knob, self._turned(knob, (0, 0, 1), 0.4), True, 90_000),
            "no copy": (knob, self._turned((moved, knob[1]), (0, 0, 1), 0.4), False, 90_000),
        }
        plant = PointCloud._tree
        for name, (a, b, same, most) in cases.items():
            asked = []

            def counting(points):
                tree = plant(points)
                look = tree.query
                stand_in = mock.Mock()
                stand_in.query = lambda q, k=1: asked.append(len(q)) or look(q, k=k)
                return stand_in

            with self.subTest(name), mock.patch.object(
                PointCloud, "_tree", staticmethod(counting)
            ):
                self.assertEqual(self._match(a, b, scipy=False)[0], same)
                self.assertLess(sum(asked), most, asked)


class TestMatchOneToOne(unittest.TestCase):
    """``PointCloud.match_one_to_one``: exact partners outright, the rest by
    the least total distance. Added: 2026-12-03"""

    def setUp(self):
        self.np = _np()
        if self.np is None:
            self.skipTest("numpy not available")

    def test_a_set_matched_to_its_mirror_never_reaches_the_solver(self):
        """Every point of a grid has its mirror image in the grid, so each
        pairs outright: one nearest-neighbor query, where the full assignment
        built an n x n cost matrix (10,201 points here)."""
        from pythontk.math_utils._math_utils import MathUtils

        np = self.np
        u, v = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
        points = np.column_stack([u.ravel(), v.ravel()])
        mirrored = points * (-1.0, 1.0) + (1.0, 0.0)
        refused = AssertionError("the solver was handed the matrix")
        with mock.patch.object(
            MathUtils, "linear_sum_assignment", side_effect=refused
        ):
            slots = PointCloud.match_one_to_one(mirrored, points, tolerance=1e-9)
        self.assertEqual(sorted(slots), list(range(len(points))))
        np.testing.assert_allclose(points[slots], mirrored, atol=1e-12)

    def test_the_rest_take_the_least_total_distance_among_themselves(self):
        import itertools

        np = self.np
        rng = np.random.default_rng(7)
        targets = rng.uniform(0, 1, (7, 2))
        sources = np.vstack([targets[:3], rng.uniform(0, 1, (4, 2))])
        slots = PointCloud.match_one_to_one(sources, targets)
        self.assertEqual(slots[:3], [0, 1, 2], "exact partners, outright")

        def cost(rest):
            return sum(
                float(((sources[3 + i] - targets[j]) ** 2).sum())
                for i, j in enumerate(rest)
            )

        best = min(itertools.permutations(range(3, 7)), key=cost)
        self.assertAlmostEqual(cost(slots[3:]), cost(best), places=12)

    def test_coincident_points_each_take_their_own_target(self):
        np = self.np
        points = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        slots = PointCloud.match_one_to_one(points, points)
        self.assertEqual(sorted(slots), [0, 1, 2])
        self.assertEqual(slots[2], 2)

    def test_without_scipy_the_answer_is_the_same(self):
        np = self.np
        rng = np.random.default_rng(3)
        targets = rng.uniform(0, 1, (40, 2))
        sources = np.vstack([targets[:30], rng.uniform(0, 1, (10, 2))])
        with_scipy = PointCloud.match_one_to_one(sources, targets)
        blocked = {"scipy": None, "scipy.spatial": None, "scipy.optimize": None}
        with mock.patch.dict(sys.modules, blocked):
            without = PointCloud.match_one_to_one(sources, targets)
        self.assertEqual(without, with_scipy)

    def test_the_counts_must_match(self):
        with self.assertRaises(ValueError):
            PointCloud.match_one_to_one([[0.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]])
        self.assertEqual(PointCloud.match_one_to_one([], []), [])

    def test_without_scipy_exact_partners_pair_outright_at_any_scale(self):
        """The brute-force scan's distances lost precision to cancellation
        (``|q|^2+|t|^2-2q.t``): exact partners came out up to 1.5e-8 apart on
        a unit grid and past the default 1e-6 near 100 units, so a symmetric
        set took the n x n solve. Fixed: 2026-12-03"""
        from pythontk.math_utils._math_utils import MathUtils

        np = self.np
        u, v = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 41))
        grid = np.column_stack([u.ravel(), v.ravel()])
        blocked = {"scipy": None, "scipy.spatial": None, "scipy.optimize": None}
        refused = AssertionError("the solver was handed the matrix")
        for scale, tolerance in ((1.0, 1e-9), (250.0, 1e-6)):
            with self.subTest(scale=scale):
                points = grid * scale
                mirrored = points * (-1.0, 1.0) + (scale, 0.0)
                with mock.patch.dict(sys.modules, blocked), mock.patch.object(
                    MathUtils, "linear_sum_assignment", side_effect=refused
                ):
                    slots = PointCloud.match_one_to_one(mirrored, points, tolerance)
                np.testing.assert_allclose(points[slots], mirrored, atol=1e-9 * scale)

    def test_without_scipy_a_large_rest_pairs_nearest_first(self):
        """With no scipy the least-total-distance solve is pure Python, which
        grows with the cube of the points (0.39 s at 400, minutes
        past 2,000): a rest past ``EXACT_LIMIT`` pairs each with its nearest free
        target instead, nearest pairs first. A mirror whose points all moved a
        little still finds its partners. Fixed: 2026-12-03"""
        from pythontk.math_utils._math_utils import MathUtils

        np = self.np
        rng = np.random.default_rng(11)
        n = PointCloud.EXACT_LIMIT * 2
        targets = rng.uniform(0, 1, (n, 2))
        sources = targets + rng.normal(0, 2e-4, (n, 2))  # none within tolerance
        blocked = {"scipy": None, "scipy.spatial": None, "scipy.optimize": None}
        refused = AssertionError("the pure-Python solve was handed the matrix")
        with mock.patch.dict(sys.modules, blocked), mock.patch.object(
            MathUtils, "linear_sum_assignment", side_effect=refused
        ):
            slots = PointCloud.match_one_to_one(sources, targets, 1e-9)
        self.assertEqual(sorted(slots), list(range(n)))
        found = sum(1 for i, slot in enumerate(slots) if slot == i)
        self.assertGreater(found / n, 0.99)


class TestNnQuery(unittest.TestCase):
    def setUp(self):
        self.np = _np()
        if self.np is None:
            self.skipTest("numpy not available")

    def test_fallback_matches_scipy(self):
        np = self.np
        target = _asym_cloud(np, n=40, seed=3)
        query = _asym_cloud(np, n=25, seed=4)
        d_scipy, i_scipy = PointCloud.nn_query(target, query, k=3)
        with mock.patch.dict(sys.modules, {"scipy": None, "scipy.spatial": None}):
            d_brute, i_brute = PointCloud.nn_query(target, query, k=3)
        self.assertTrue(np.allclose(d_scipy, d_brute, atol=1e-9))
        self.assertTrue((i_scipy == i_brute).all())

    def test_k1_shape(self):
        np = self.np
        target = _asym_cloud(np, n=10)
        d, i = PointCloud.nn_query(target, target, k=1)
        self.assertEqual(d.shape, (10, 1))
        self.assertEqual(i.shape, (10, 1))
        self.assertLess(float(d.max()), 1e-12)


class TestTraded(unittest.TestCase):
    """Which points of a mesh stand where others of it did."""

    #: Three squares apart from each other, and a triangle that none is like.
    SQUARE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    PLACES = [(0, 0, 0), (5, 0, 0), (5, 5, 0)]
    FACES = [[4 * i, 4 * i + a, 4 * i + a + 1] for i in range(3) for a in (1, 2)] + [[12, 13, 14]]

    def mesh(self, places, own=(9, 9, 9)):
        parts = [self.SQUARE + at for at in places]
        return np.concatenate([*parts, self.SQUARE[:3] + own])

    def traded(self, after, within=1e-6, own=False):
        got = PointCloud.traded(self.mesh(self.PLACES), after, self.FACES, within, own)
        self.assertEqual((got.dtype, got.shape), (bool, (15,)))
        parts = np.split(got, [4, 8, 12])
        for part in parts:
            self.assertEqual(len(set(part.tolist())), 1)  # a part trades whole
        return [bool(part[0]) for part in parts]

    def test_parts_in_another_order(self):
        a, b, c = self.PLACES
        for places, traded in (
            ((a, b, c), [False] * 4),
            ((b, a, c), [True, True, False, False]),
            ((b, c, a), [True, True, True, False]),
        ):
            with self.subTest(places):
                self.assertEqual(self.traded(self.mesh(places)), traded)

    def test_a_part_that_an_edit_moved_keeps_its_numbers(self):
        a, b, c = self.PLACES
        for label, places in (
            ("off by itself", (a, (5, 1, 0), c)),
            ("on the place of one that is still there", (b, b, c)),
            ("on the place of one that made way", (b, (20, 0, 0), c)),
            ("a row of them, each to the next one's place", ((5, 0, 0), (5, 5, 0), (5, 10, 0))),
        ):
            with self.subTest(label):
                self.assertEqual(self.traded(self.mesh(places)), [False] * 4)

    def test_an_edited_part_beside_two_that_traded(self):
        a, b, _c = self.PLACES
        self.assertEqual(self.traded(self.mesh((b, a, (7, 7, 7)), own=(0, 0, 9))), [True, True, False, False])

    def test_an_edited_part_that_touches_two_that_traded(self):
        """A corner of it lies on a corner of each: which of the two is found there must not matter."""
        a, b, c = self.PLACES
        for x in (-1, 0, 1, 4, 5, 6):
            for at in ((x, -1, 0), (x, 1, 0)):
                with self.subTest(at):
                    self.assertEqual(self.traded(self.mesh((b, a, at))), [True, True, False, False])
                    before, after = self.mesh((c, a, b)), self.mesh((at, b, a))  # numbered before them
                    got = PointCloud.traded(before, after, self.FACES, 1e-6)
                    self.assertEqual(got.tolist(), [False] * 4 + [True] * 8 + [False] * 3)

    def test_two_that_traded_and_touch_one_that_stayed(self):
        a, b, c = self.PLACES
        for at in ((1, 1, 0), (-1, 1, 0), (6, 0, 0), (5, 1, 0), (4, -1, 0)):
            with self.subTest(at):
                before, after = (self.mesh(places, own=at) for places in ((a, b, c), (b, a, c)))
                got = PointCloud.traded(before, after, self.FACES, 1e-6)
                self.assertEqual(got.tolist(), [True] * 8 + [False] * 7)
                before, after = (self.mesh((at, *places)) for places in ((a, b), (b, a)))  # numbered before them
                got = PointCloud.traded(before, after, self.FACES, 1e-6)
                self.assertEqual(got.tolist(), [False] * 4 + [True] * 8 + [False] * 3)

    def test_a_long_row_each_to_the_next_ones_place(self):
        row = np.concatenate([self.SQUARE + (2 * i, 0, 0) for i in range(9)])
        faces = [[4 * i, 4 * i + a, 4 * i + a + 1] for i in range(9) for a in (1, 2)]
        self.assertFalse(PointCloud.traded(row, row + (2, 0, 0), faces, 1e-6).any())
        around = np.roll(row, 4, axis=0)  # the last to the place of the first
        self.assertTrue(PointCloud.traded(row, around, faces, 1e-6).all())

    def test_a_part_turned_onto_itself_keeps_its_numbers(self):
        """Each of its points stands where another of the same part did."""
        a, b, c = self.PLACES
        for label, order in (("a quarter", (1, 2, 3, 0)), ("half", (2, 3, 0, 1)), ("mirrored", (1, 0, 3, 2))):
            for places, traded in (((a, b, c), [False] * 4), ((a, c, b), [False, True, True, False])):
                with self.subTest(label, places=places):
                    turned = self.mesh(places)
                    turned[:4] = turned[list(order)]
                    self.assertEqual(self.traded(turned), traded)
                    self.assertEqual(self.traded(turned, own=True), [True, *traded[1:]])
        both = self.mesh((b, a, c))  # traded, and each turned besides
        both[:4], both[4:8] = np.roll(both[:4], 1, axis=0), np.roll(both[4:8], 1, axis=0)
        self.assertEqual(self.traded(both), [True, True, False, False])

    def test_a_mesh_that_moved_as_one_keeps_its_numbers(self):
        """Turned half round or mirrored onto itself: each part stands where its like did."""
        faces = [[4 * i, 4 * i + a, 4 * i + a + 1] for i in range(3) for a in (1, 2)]
        low, high = self.SQUARE + (2, 1, 0), self.SQUARE + (2, 1, 5)
        middle = (self.SQUARE - (0.5, 0.5, 0)) * 3 + (0, 0, 9)
        for label, by in (("half round", (-1, -1, 1)), ("mirrored", (-1, 1, 1))):
            whole = np.concatenate([low, low * by, middle])
            with self.subTest(label):
                self.assertFalse(PointCloud.traded(whole, whole * by, faces, 1e-6).any())
                self.assertTrue(PointCloud.traded(whole, whole * by, faces, 1e-6, own=True).all())
                self.assertFalse(PointCloud.traded(whole + 1e5, whole * by + 1e5, faces, 0.05).any())
                stayed = np.concatenate([low * by, low, middle])  # the middle did not go with them
                self.assertEqual(PointCloud.traded(whole, stayed, faces, 1e-6).tolist(), [True] * 8 + [False] * 4)
        # Two panes, each slid to the place of the other, read as the mirror image too: they were joined so.
        panes = np.concatenate([low, high])
        self.assertTrue(PointCloud.traded(panes, np.roll(panes, 4, axis=0), faces[:4], 1e-6).all())
        # What belongs to no part says nothing of the others.
        loose = np.concatenate([low, low * (-1, 1, 1), [[50, 0, 0], [np.nan] * 3]])
        after = np.concatenate([loose[:8] * (-1, 1, 1), [[0, 0, 0], [0, 0, 0]]])
        self.assertFalse(PointCloud.traded(loose, after, faces[:4], 1e-6).any())

    def test_a_part_with_a_place_left_empty(self):
        turned = self.mesh(self.PLACES)
        turned[:4] = np.roll(turned[:4], 1, axis=0)
        turned[0] = turned[1]  # one on its neighbor
        self.assertEqual(self.traded(turned), [False] * 4)

    def test_how_near_is_the_callers_to_say(self):
        a, b, c = self.PLACES
        after = self.mesh((b, a, c)) + (0.01, 0, 0)
        self.assertEqual(self.traded(after), [False] * 4)
        self.assertEqual(self.traded(after, 0.02), [True, True, False, False])
        one_each = np.full(15, 0.02)
        one_each[2] = 1e-6
        self.assertEqual(self.traded(after, one_each), [False] * 4)

    def test_nothing_to_ask_and_points_of_no_part(self):
        self.assertEqual(PointCloud.traded([], [], np.empty((0, 3), int), 1e-6).tolist(), [])
        two = [[0, 0, 0], [1, 0, 0]]
        self.assertEqual(PointCloud.traded(two, two[::-1], np.empty((0, 3), int), 1e-6).tolist(), [False, False])
        self.assertEqual(PointCloud.traded(two, [[np.nan] * 3, two[1]], [[0, 1]], 1e-6).tolist(), [False, False])


class TestPcaBasis(unittest.TestCase):
    def setUp(self):
        self.np = _np()
        if self.np is None:
            self.skipTest("numpy not available")

    def test_too_few_points(self):
        self.assertIsNone(PointCloud.pca_basis([[0, 0, 0], [1, 1, 1]]))

    def test_canonicalization_consistency(self):
        """Copies canonicalize to the same local geometry under their bases."""
        np = self.np
        pts_a = _asym_cloud(np)
        R = _rot(np, (1.0, 0.4, -0.2), 1.1)
        pts_b = pts_a @ R.T + np.array([4.0, 4.0, -1.0])

        ba = np.array(PointCloud.pca_basis(pts_a)).reshape(4, 4)[:3, :3]
        bb = np.array(PointCloud.pca_basis(pts_b)).reshape(4, 4)[:3, :3]
        ca = pts_a - pts_a.mean(axis=0)
        cb = pts_b - pts_b.mean(axis=0)
        local_a = ca @ ba.T  # coords in the stabilized frame (rows = axes)
        local_b = cb @ bb.T
        self.assertTrue(np.allclose(local_a, local_b, atol=1e-6))


class TestPcaEigenvalueSignature(unittest.TestCase):
    def setUp(self):
        self.np = _np()
        if self.np is None:
            self.skipTest("numpy not available")

    def test_rotation_and_scale_invariant(self):
        np = self.np
        pts = _asym_cloud(np)
        R = _rot(np, (0.2, 0.9, 0.1), 0.7)
        rotated_scaled = (pts @ R.T) * 2.5 + np.array([1.0, 2.0, 3.0])
        self.assertEqual(
            PointCloud.pca_eigenvalue_signature(pts),
            PointCloud.pca_eigenvalue_signature(rotated_scaled),
        )

    def test_different_shapes_differ(self):
        np = self.np
        pts = _asym_cloud(np)
        squashed = pts * np.array([1.0, 1.0, 0.05])
        self.assertNotEqual(
            PointCloud.pca_eigenvalue_signature(pts),
            PointCloud.pca_eigenvalue_signature(squashed),
        )

    def test_too_few_points_empty(self):
        self.assertEqual(
            PointCloud.pca_eigenvalue_signature([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
            (),
        )


class TestOrderPoints(unittest.TestCase):
    """``order_points``: keyed positions in a deterministic order -- what a
    numbering tool (Suffix By Location) numbers by, in every host."""

    ROW = [  # a row along X, both sides of the origin, given out of order
        ("east", (3.0, 0.0, 0.0)),
        ("far_west", (-6.0, 0.0, 0.0)),
        ("center", (0.0, 0.0, 0.0)),
        ("west", (-3.0, 0.0, 0.0)),
    ]

    def test_an_axis_orders_by_signed_position(self):
        """+X and -X never tie: a row reads from one end to the other."""
        self.assertEqual(
            PointCloud.order_points(self.ROW, "x"),
            ["far_west", "west", "center", "east"],
        )

    def test_distance_orders_from_the_reference(self):
        order = PointCloud.order_points(self.ROW, "distance")
        self.assertEqual(order[0], "center")
        self.assertEqual(order[-1], "far_west")
        self.assertEqual(
            PointCloud.order_points(self.ROW, "distance", reference=(-6, 0, 0))[0],
            "far_west",
        )

    def test_a_distance_tie_breaks_by_position_not_input_order(self):
        """east and west are equally far: the tie goes to the lower X, whatever
        order the points arrived in."""
        for points in (self.ROW, self.ROW[::-1]):
            order = PointCloud.order_points(points, "distance")
            self.assertLess(order.index("west"), order.index("east"))

    def test_axis_ties_break_by_the_other_axes_then_the_name(self):
        grid = [
            ("b", (0.0, 0.0, 1.0)),
            ("a", (0.0, 0.0, 1.0)),
            ("c", (0.0, 1.0, 0.0)),
            ("d", (0.0, 0.0, 0.0)),
        ]
        self.assertEqual(PointCloud.order_points(grid, "x"), ["d", "a", "b", "c"])

    def test_the_name_tiebreak_is_natural(self):
        same = [("post10", (0, 0, 0)), ("post2", (0, 0, 0)), ("post1", (0, 0, 0))]
        self.assertEqual(
            PointCloud.order_points(same, "x"), ["post1", "post2", "post10"]
        )

    def test_float_noise_cannot_flip_a_tie(self):
        """Symmetric copies measured 3.975473492743022 vs 3.9754734927430215:
        within the tolerance they tie, so the next key decides."""
        noisy = [
            ("p_b", (3.9754734927430215, 1.0, 0.0)),
            ("p_a", (3.975473492743022, 2.0, 0.0)),
        ]
        self.assertEqual(PointCloud.order_points(noisy, "x"), ["p_b", "p_a"])
        exact = PointCloud.order_points(noisy, "x", tolerance=0)
        self.assertEqual(exact, ["p_b", "p_a"])  # 0 disables quantization

    def test_auto_follows_the_longest_extent(self):
        column = [("top", (0.1, 9.0, 0.0)), ("bottom", (0.0, -9.0, 0.0))]
        self.assertEqual(PointCloud.spread_axis([p for _k, p in column]), "y")
        self.assertEqual(PointCloud.order_points(column, "auto"), ["bottom", "top"])
        self.assertEqual(PointCloud.order_points(self.ROW), PointCloud.order_points(self.ROW, "x"))

    def test_a_spread_tie_prefers_x_then_y(self):
        square = [(0, 0, 0), (1, 1, 0)]
        self.assertEqual(PointCloud.spread_axis(square), "x")
        self.assertEqual(PointCloud.spread_axis([(0, 0, 0), (0, 1, 1)]), "y")
        self.assertEqual(PointCloud.spread_axis([]), "x")

    def test_reverse_reverses_the_whole_order(self):
        self.assertEqual(
            PointCloud.order_points(self.ROW, "x", reverse=True),
            ["east", "center", "west", "far_west"],
        )

    def test_an_unknown_order_is_refused(self):
        with self.assertRaises(ValueError):
            PointCloud.order_points(self.ROW, "diagonal")
        self.assertEqual(PointCloud.order_points([], "x"), [])
        self.assertIn("auto", PointCloud.ORDERS)


if __name__ == "__main__":
    unittest.main()

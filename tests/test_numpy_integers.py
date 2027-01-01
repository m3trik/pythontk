# !/usr/bin/python
# coding=utf-8
"""Meshes too large for a 32-bit product: numpy 1 counts in 32 bits on Windows, an
application's own copy of it included, and says nothing when a product runs over."""

import contextlib
import unittest
from unittest import mock

import numpy as np

import pythontk as ptk


@contextlib.contextmanager
def _numpy_1_on_windows():
    """What numpy makes of plain integers there: 32 bits, unless told otherwise."""
    arange, asarray = np.arange, np.asarray

    def small(made, dtype, given):
        plain = dtype is None and made.dtype == np.int64 and not any(hasattr(value, "dtype") for value in given)
        return made.astype(np.int32) if plain else made

    with mock.patch.object(np, "arange", lambda *a, dtype=None: small(arange(*a, dtype=dtype), dtype, a)):
        with mock.patch.object(np, "asarray", lambda a, dtype=None, **k: small(asarray(a, dtype, **k), dtype, (a,))):
            yield


def _strip(count):
    """A flat strip of *count* triangles: its vertices, and three a triangle."""
    row = np.arange(count, dtype=np.int64)
    points = np.c_[np.arange(count + 2) // 2, np.arange(count + 2) % 2, np.zeros(count + 2)]
    flat = np.c_[row, row + 1, row + 2]
    flat[1::2] = flat[1::2, [1, 0, 2]]
    return points, flat


class TestLargeMeshes(unittest.TestCase):
    COUNT = 90_000

    def test_the_nearest_surface_is_found(self):
        """A mesh of 65,000 triangles or more raised: ``index -65534 out-of-bounds``.
        Fixed: 2026-12-23
        """
        points, triangles = _strip(self.COUNT)
        with _numpy_1_on_windows():
            found = ptk.TriangleTree(points, triangles).nearest([[40_000.25, 0.5, 2], [3.25, 0.5, 1]])
        np.testing.assert_allclose(found.distances, [2, 1])
        self.assertEqual(found.triangles.tolist(), [80_000, 6])

    def test_each_edge_of_a_shape_keeps_a_key_of_its_own(self):
        """Two edges could share one, their numbers multiplied past 32 bits. Fixed: 2026-12-23"""
        points, triangles = _strip(self.COUNT)
        split = (
            np.r_[points, points[:3] + [0, 0, 5]],
            np.r_[triangles, [[len(points), len(points) + 1, len(points) + 2]]],
        )
        for name, (vertices, faces) in {"one piece": (points, triangles), "two": split}.items():
            with self.subTest(name), _numpy_1_on_windows():
                surface = ptk.ShapeCheck(vertices, faces)._original
                welded, count = surface.links.welded, len(vertices)
                self.assertEqual(int((welded * count).max()), int(welded.max()) * count)
                self.assertEqual(int((surface.owner * count).max()), int(surface.owner.max()) * count)

    def test_each_corner_of_a_layout_keeps_a_key_of_its_own(self):
        """Moved corners could pair with others' by a key that ran over. Fixed: 2026-12-23"""
        points, triangles = _strip(self.COUNT)
        uvs = points[triangles][:, :, :2] / self.COUNT
        with _numpy_1_on_windows():
            check = ptk.UvCheck(uvs, vertices=triangles)
            keys = check.of_face * len(points)
        self.assertEqual(int(keys.max()), (self.COUNT - 1) * len(points))


if __name__ == "__main__":
    unittest.main()

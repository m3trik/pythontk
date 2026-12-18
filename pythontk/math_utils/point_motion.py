# !/usr/bin/python
# coding=utf-8
"""A body of points that moves, as the fewest shapes that play it back."""

from typing import Any, Tuple

import numpy as np


class PointMotion:
    """How a set of points moves over time, split into shapes and how much of each plays."""

    #: The most motions one body is split into. A rigid part, a lattice, a wave
    #: take one or two; a cloth that needs more lands at the nearest it can be.
    MOST = 64
    #: What the deformer that plays the shapes in a written file is named after its mesh,
    #: which is how an importer tells them from shapes a person made.
    DEFORMATION = "_deformation"

    @classmethod
    def shapes(cls, moved: Any, within: float, most: int = MOST) -> Tuple[Any, Any, float]:
        """Split *moved* into shapes, the strongest motion first, its own way and the
        opposite each a shape of its own: a reader may hold a weight at 0 or above.

        Parameters:
            moved: Each point's way from its rest at each frame (frames x points x 3).
            within: How far the farthest point may stand from where it was asked.
            most: How many motions it may take to get there.

        Returns:
            ``(weights, shapes, off)``: what each frame plays of each shape (shapes x
            frames, 0 to 1), each shape's way at full (shapes x points x 3), and how far
            the farthest point stands from where it was asked: at most *within* unless
            *most* ran out.
        """
        frames = moved.shape[0]
        left = np.asarray(moved, dtype=np.float64).reshape(frames, -1).copy()
        if left.shape[1] < frames:  # a long clip of few points: the points' matrix says the same
            basis = left @ np.linalg.eigh(left.T @ left)[1]
            basis /= np.maximum(np.linalg.norm(basis, axis=0), np.finfo(float).tiny)
        else:
            basis = np.linalg.eigh(left @ left.T)[1]
        weights, shapes = [], []

        def farthest(points) -> float:
            return float(np.sqrt((points.reshape(-1, 3) ** 2).sum(axis=1).max()))

        for vector in basis.T[::-1][:most]:
            if farthest(left) <= within:
                break
            shape = vector @ left
            left -= np.outer(vector, shape)
            reach = farthest(shape)
            for way in (1.0, -1.0):
                played = np.clip(way * vector, 0.0, None)
                top = float(played.max())
                if top * reach > within * 1e-3:
                    weights.append(played / top)
                    shapes.append((way * top * shape).reshape(-1, 3))
        count = moved.shape[1]
        return np.array(weights).reshape(-1, frames), np.array(shapes).reshape(-1, count, 3), farthest(left)

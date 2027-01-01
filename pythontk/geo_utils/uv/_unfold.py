# !/usr/bin/python
# coding=utf-8
"""``FlatFaces``: a few faces laid flat, for a layout whose maker lost them."""

from collections import deque
from typing import Dict, List, Sequence, Tuple

import numpy as np


class FlatFaces:
    """Faces turned into one plane at their true size, each hinged on an edge it shares with one
    already down: a strip or a flat piece keeps its shape to the digit, wound round or not; a piece
    curved two ways comes apart along the edges nothing hinged on, and may lie on itself."""

    @staticmethod
    def _own(points: np.ndarray) -> np.ndarray:
        """One face's corners in its own plane, its first corner at the origin."""
        normal = sum(np.cross(points[i] - points[0], points[i + 1] - points[0]) for i in range(1, len(points) - 1))
        edges = np.roll(points, -1, axis=0) - points
        x = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
        size, length = np.linalg.norm(normal), np.linalg.norm(x)
        if length <= 0:
            return np.zeros((len(points), 2))
        x = x / length
        y = np.cross(normal / size, x) if size > 0 else np.zeros(3)
        return np.column_stack([(points - points[0]) @ x, (points - points[0]) @ y])

    @classmethod
    def unfold(cls, points: Sequence, faces: Sequence[Sequence[int]]) -> List[List[np.ndarray]]:
        """*faces* (vertex indices into *points*, ``(N, 3)``) laid flat.

        Returns:
            The pieces that hinge together, each a list aligned with *faces*: a face's corners,
            ``(k, 2)``, or ``None`` where another piece has it."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        own = [cls._own(points[list(face)]) for face in faces]
        hinges: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for f, face in enumerate(faces):
            for i, a in enumerate(face):
                hinges.setdefault((a, face[(i + 1) % len(face)]), []).append((f, i))
        pieces: List[List[np.ndarray]] = []
        down = [False] * len(faces)
        for first in range(len(faces)):
            if down[first]:
                continue
            piece: List[np.ndarray] = [None] * len(faces)
            piece[first], down[first] = own[first], True
            waiting = deque([first])
            while waiting:
                f = waiting.popleft()
                face = faces[f]
                for i, a in enumerate(face):
                    j = (i + 1) % len(face)
                    # Its neighbor runs the edge the other way: the two then lie on either side of it.
                    for g, k in hinges.get((face[j], a), ()):
                        if down[g]:
                            continue
                        here = piece[f][i] - piece[f][j]
                        there = own[g][(k + 1) % len(faces[g])] - own[g][k]
                        turn = np.arctan2(here[1], here[0]) - np.arctan2(there[1], there[0])
                        c, s = np.cos(turn), np.sin(turn)
                        piece[g] = (own[g] - own[g][k]) @ np.array([[c, s], [-s, c]]) + piece[f][j]
                        down[g] = True
                        waiting.append(g)
            pieces.append(piece)
        return pieces

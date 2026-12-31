# !/usr/bin/python
# coding=utf-8
"""Maya's delta mush (``deltaMush``) worked out from its settings (:class:`MaMush`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_text import MaNode, MaText

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval


class MaMush:
    """A mesh made smooth, its detail laid back on it as the smooth mesh turns.

    Measured in Maya 2025, on meshes of quads, triangles, holes and poles: at each iteration a
    point goes :attr:`SHARE` of the step toward the middle of its neighbors, each drawing by its
    length at rest to the power of less the *Distance Weight*; one on a border stays, where
    borders are pinned. How far the mesh at rest stands from itself so smoothed is each point's
    detail, seen from a frame of the smooth mesh: up is the sum of what each corner of its faces
    spans, along is the way to the next point of the first face it is in.

    Parameters:
        settings: ``{a setting of SETTINGS: its value}``; Maya's own where it is not given.
    """

    #: ``{a setting: (its short name, Maya's own value)}``.
    SETTINGS: Dict[str, Tuple[str, Any]] = {
        "smoothingIterations": ("si", 10),
        "smoothingStep": ("ss", 0.5),
        "pinBorderVertices": ("pbv", True),
        "distanceWeight": ("dwt", 0.0),
        "displacement": ("dsp", 1.0),
    }
    #: What says on one told from another app's smoothing how that weighs an edge.
    MARK = "smooth_type"
    #: How much of its step an iteration goes.
    SHARE = 0.9
    #: The settings whose law is not written here, and what each is while it does nothing.
    IDLE = {"inwardConstraint": 0.0, "outwardConstraint": 0.0, "scaleX": 1.0, "scaleY": 1.0, "scaleZ": 1.0}

    def __init__(self, settings: Mapping[str, Any] = {}):
        self.settings = {name: type(own)(settings.get(name, own)) for name, (_short, own) in self.SETTINGS.items()}

    @classmethod
    def of(cls, values: MaEval, node: MaNode) -> Optional["MaMush"]:
        """What the ``deltaMush`` *node* is set to now; ``None`` where it does what only Maya
        works out (:attr:`IDLE`)."""
        if any(values.source(node, name) or abs(values.number(node, name, own) - own) > 1e-9 for name, own in cls.IDLE.items()):
            return None
        return cls({name: values.number(node, name, float(own)) for name, (_short, own) in cls.SETTINGS.items()})

    @classmethod
    def plays(cls, values: MaEval, node: MaNode) -> bool:
        """Whether anything sets a setting of the ``deltaMush`` *node* as the scene plays."""
        return any(values.source(node, name) is not None for name in cls.SETTINGS)

    @property
    def even(self) -> bool:
        """Whether each neighbor of a point draws it alike."""
        return abs(self.settings["distanceWeight"]) < 1e-9

    @classmethod
    def make(cls, ma: MaText, name: str, settings: Mapping[str, Any]) -> MaNode:
        """A ``deltaMush`` called *name* in *ma*, set to *settings*."""
        node = ma.make("deltaMush", name)
        for setting, value in cls(settings).settings.items():
            short, own = cls.SETTINGS[setting]
            if value != own:
                ma.put(node, short, value)
        return node

    # --------------------------------------------------------------------- its law
    def moved(self, points: Any, rest: Any, faces: Sequence[Sequence[int]], edges: Sequence[Sequence[int]], kept: Optional[Dict[str, Any]] = None) -> Any:
        """*points* as it leaves them, a row each; *rest*: the same points undeformed, of a mesh of
        *faces* (the points of each, in turn) and *edges* (the two ends of each). *kept*: holds
        what of that no frame changes, from one call to the next."""
        kept = {} if kept is None else kept
        if not kept:
            kept.update(self._still(np.asarray(rest, "f8"), faces, edges))
        now = self._smooth(np.asarray(points, "f8"), *kept["pairs"])
        return now + self.settings["displacement"] * np.einsum("nij,ni->nj", self._frames(now, *kept["corners"]), kept["detail"])

    def _still(self, rest: Any, faces: Sequence[Sequence[int]], edges: Sequence[Sequence[int]]) -> Dict[str, Any]:
        """What each neighbor draws and how far each point goes, the corners of the faces, and the
        detail of the mesh *rest*."""
        ends = np.array([edge[:2] for edge in edges], "i8").reshape(-1, 2)
        a, b = np.concatenate([ends, ends[:, ::-1]]).T
        far = np.linalg.norm(rest[a] - rest[b], axis=1)
        draws = np.maximum(far, 1e-12) ** -self.settings["distanceWeight"]
        draws /= np.maximum(np.bincount(a, draws, len(rest)), 1e-300)[a]
        at, after, before = self._corners(faces)
        goes = np.zeros(len(rest))
        goes[a] = self.SHARE * self.settings["smoothingStep"]
        if self.settings["pinBorderVertices"]:
            goes[self._border(at, after)] = 0.0
        along = np.arange(len(rest))
        along[at[::-1]] = after[::-1]  # the first of each stays
        pairs, corners = (a, b, draws, goes), (at, after, before, along)
        flat = self._smooth(rest, *pairs)
        return {"pairs": pairs, "corners": corners, "detail": np.einsum("nij,nj->ni", self._frames(flat, *corners), rest - flat)}

    def _smooth(self, held: Any, a: Any, b: Any, draws: Any, goes: Any) -> Any:
        """*held* made smooth: each point *a* drawn to its neighbors *b*."""
        for _ in range(self.settings["smoothingIterations"]):
            middle = np.stack([np.bincount(a, draws * held[b, axis], len(held)) for axis in range(3)], 1)
            held = held + goes[:, None] * (middle - held)
        return held

    @staticmethod
    def _corners(faces: Sequence[Sequence[int]]) -> Tuple[Any, Any, Any]:
        """``(the point, the next one, the one before)`` of each face corner."""
        sizes = np.array([len(face) for face in faces], "i8")
        at = np.array([point for face in faces for point in face], "i8")
        first = np.repeat(np.cumsum(sizes) - sizes, sizes)
        turn, size = np.arange(len(at)) - first, np.repeat(sizes, sizes)
        return at, at[first + (turn + 1) % size], at[first + (turn - 1) % size]

    @staticmethod
    def _border(at: Any, after: Any) -> Any:
        """The points of each edge one face has alone."""
        sides, faces = np.unique(np.sort(np.stack([at, after], 1), axis=1), axis=0, return_counts=True)
        return np.unique(sides[faces == 1])

    @staticmethod
    def _frames(points: Any, at: Any, after: Any, before: Any, along: Any) -> Any:
        """The frame at each of *points*, its axes in rows."""

        def unit(held: Any) -> Any:
            return held / np.maximum(np.linalg.norm(held, axis=1, keepdims=True), 1e-300)

        spans = np.cross(points[after] - points[at], points[before] - points[at])
        up = unit(np.stack([np.bincount(at, spans[:, axis], len(points)) for axis in range(3)], 1))
        side = unit(np.cross(up, points[along] - points))
        return np.stack([np.cross(side, up), up, side], 1)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

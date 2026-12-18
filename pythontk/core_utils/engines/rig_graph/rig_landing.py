# !/usr/bin/python
# coding=utf-8
"""How each node of a rig LANDED, measured against how its source states it --
pure math, no DCC.

A carrier's importer may hold a node otherwise than its source does: an FBX
importer may re-point each bone along its chain by swapping the joint's axes
(an "automatic bone orientation") and turn each light and camera, and a
builder of our own re-points a chain for a solver. A builder that assumed the
node it found WAS the node the graph describes built every record reading it
wrong, or refused it ("aim axis does not run down its bone"). So a builder
measures instead, once, before it builds: each node's CORRECTION, the source's
axes spelled in the landed node's own (:meth:`RigLanding.measure`), from the
section's sample of the node (``verify_axes``) and its own sample of what
landed, at one frame. Where the correction swaps axes (each source axis IS a
landed axis, signed: :meth:`RigLanding.swap`) the builder may leave the node
so, each channel written on the axis it landed on, or turn it back onto its
source's axes exactly -- a swap only relabels channels, keys included -- for
the records that need them; either way every record builds on the node as its
source holds it. A node turned any other way is refused to every record that
touches it, which keeps its bake, never built on a guess.

Section 15.14 of the schema (``.claude/RIG_GRAPH_SCHEMA.md``).
"""

from __future__ import annotations

from math import sqrt
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify

Matrix3 = List[List[float]]
#: The correction of a node that landed as its source holds it.
IDENTITY: Matrix3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
AXES = "xyz"


class RigLanding:
    """Each node's correction: row ``i`` is the source's axis ``i`` in the
    landed node's own axes (``C[i][j]`` = source axis ``i`` . landed axis
    ``j``), so the source frame is the landed frame turned by ``C``'s
    transpose, and a node that landed as described has :data:`IDENTITY`.

    Built by :class:`~pythontk.RigTransfer` from a ``rig`` section and handed
    to the builder, which measures it on what it found.

    Example:
        >>> landing = RigLanding({"/j": {"1": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}}, source_up_axis="z")
        >>> c = landing.measure(lambda node, frame: [(0, 1, 0), (-1, 0, 0), (0, 0, 1)], ["/j"])["/j"]
        >>> c
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        >>> RigLanding.swap(c)  # the source's x is the landed -y
        {'x': ('y', -1.0), 'y': ('x', 1.0), 'z': ('z', 1.0)}
    """

    #: How far a correction's entry may stand from a swap's (0 or +-1): an
    #: importer's swap is exact to float noise, a measured one within this.
    TOLERANCE: float = 1e-3

    def __init__(
        self,
        axes: Optional[Mapping[str, Mapping[Any, Sequence[Sequence[float]]]]],
        *,
        frame_offset: float = 0.0,
        source_up_axis: str = "y",
        target_up_axis: str = "z",
    ) -> None:
        """
        Parameters:
            axes: The section's ``verify_axes``: ``{node id: {frame: [x axis,
                y axis, z axis]}}``, each axis a world vector of the source.
            frame_offset: Added to a source frame to reach the target's.
            source_up_axis: The source's up axis; *target_up_axis* the
                target's. A Y-up source's axes are turned onto a Z-up target's
                as its points are (:meth:`RigVerify.convert_point`).
        """
        self.axes = dict(axes or {})
        self.frame_offset = float(frame_offset)
        self.source_up_axis = str(source_up_axis).lower()
        self.target_up_axis = str(target_up_axis).lower()

    # ---------------------------------------------------------------- measure
    def described(self, node_id: str) -> Optional[Tuple[int, Matrix3]]:
        """``(target frame, axes)``: the first frame the section samples
        *node_id* at, and its axes there, unit length and turned into the
        target's up axis; None where it samples none."""
        frames = self.axes.get(node_id) or {}
        if not frames:
            return None
        first = min(frames, key=float)
        turned = [
            RigVerify.convert_point(a, "m", self.source_up_axis, "m", self.target_up_axis)
            for a in frames[first]
        ]
        unit = self._unit(turned)
        if unit is None:
            return None
        return int(round(float(first) + self.frame_offset)), unit

    def measure(
        self,
        sample_axes: Callable[[str, int], Optional[Sequence[Sequence[float]]]],
        nodes: Iterable[str],
    ) -> Dict[str, Matrix3]:
        """Each of *nodes*' correction, from *sample_axes* (the builder's: a
        landed node's world axes at a frame, or None), read frame by frame;
        a node the section or the builder cannot sample is left out (it is
        taken as landed as described).

        Parameters:
            sample_axes: ``(node id, frame) -> [x, y, z axis]`` or None.
            nodes: The node ids to measure.

        Returns:
            dict: ``{node id: correction}``.
        """
        wanted: Dict[int, List[Tuple[str, Matrix3]]] = {}
        for node_id in sorted(set(nodes)):
            described = self.described(node_id)
            if described is not None:
                wanted.setdefault(described[0], []).append((node_id, described[1]))
        corrections: Dict[str, Matrix3] = {}
        for frame in sorted(wanted):
            for node_id, source in wanted[frame]:
                landed = self._unit(sample_axes(node_id, frame) or ())
                if landed is not None:
                    corrections[node_id] = self.correction(source, landed)
        return corrections

    @staticmethod
    def correction(source: Sequence[Sequence[float]], landed: Sequence[Sequence[float]]) -> Matrix3:
        """``C[i][j]`` = source axis ``i`` . landed axis ``j``, both unit
        length and in one world."""
        return [[float(sum(s[k] * axis[k] for k in range(3))) for axis in landed] for s in source]

    @staticmethod
    def _unit(axes: Sequence[Sequence[float]]) -> Optional[Matrix3]:
        if len(axes) != 3:
            return None
        out = []
        for axis in axes:
            length = sqrt(sum(float(v) * float(v) for v in axis))
            if length < 1e-12:
                return None
            out.append([float(v) / length for v in axis])
        return out

    # ------------------------------------------------------------------ read
    @classmethod
    def is_identity(cls, correction: Optional[Sequence[Sequence[float]]]) -> bool:
        """Whether *correction* (None counts) leaves the node as described."""
        if correction is None:
            return True
        return all(
            abs(correction[i][j] - (1.0 if i == j else 0.0)) <= cls.TOLERANCE
            for i in range(3)
            for j in range(3)
        )

    @classmethod
    def swap(
        cls, correction: Optional[Sequence[Sequence[float]]]
    ) -> Optional[Dict[str, Tuple[str, float]]]:
        """``{source axis: (landed axis, sign)}`` where *correction* swaps
        axes (each source axis is one landed axis or its negative), else
        None. None counts as no correction.

        Example:
            >>> RigLanding.swap([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
            {'x': ('y', 1.0), 'y': ('x', -1.0), 'z': ('z', 1.0)}
        """
        if correction is None:
            correction = IDENTITY
        mapped: Dict[str, Tuple[str, float]] = {}
        for i, row in enumerate(correction):
            k = max(range(3), key=lambda j: abs(row[j]))
            if abs(abs(row[k]) - 1.0) > cls.TOLERANCE or any(
                abs(row[j]) > cls.TOLERANCE for j in range(3) if j != k
            ):
                return None
            mapped[AXES[i]] = (AXES[k], 1.0 if row[k] > 0 else -1.0)
        if len({axis for axis, _ in mapped.values()}) != 3:
            return None
        if cls._det(correction) < 0.0:  # a mirror: no turn takes one frame onto the other
            return None
        return mapped

    @staticmethod
    def _det(m: Sequence[Sequence[float]]) -> float:
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )

    @staticmethod
    def frame(correction: Sequence[Sequence[float]]) -> Matrix3:
        """The source's axes in the landed node's own, as COLUMNS (the
        correction's transpose): the turn that takes the landed frame onto
        the source's, post-multiplied (``source = landed @ frame``)."""
        return [[float(correction[j][i]) for j in range(3)] for i in range(3)]

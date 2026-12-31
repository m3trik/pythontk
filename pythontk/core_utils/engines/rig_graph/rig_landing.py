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

A carrier may also measure a node from another POINT than its source does: a
host may turn a node about a pivot apart from the point its matrix stands at,
and an app that turns a node about its origin lands the origin there. So the
builder measures that too, before it builds (:meth:`RigLanding.stand`): how
far what landed stands from where the source states the node, in the source
node's own axes. The build is then held to the source's samples carried to
that point (``RigVerify.verify_plan``), never to a point the target has none
of.
"""

from __future__ import annotations

from math import sqrt
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify
from pythontk.math_utils.scene_crossing import Unit

Matrix3 = List[List[float]]
#: The correction of a node that landed as its source holds it.
IDENTITY: Matrix3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
AXES = "xyz"


class RigLanding:
    """Each node's correction: row ``i`` is the source's axis ``i`` in the
    landed node's own axes (``C[i][j]`` = how much of landed axis ``j`` source
    axis ``i`` is), so the source frame is the landed frame turned by ``C``'s
    transpose, and a node that landed as described has :data:`IDENTITY`.

    Built by :class:`~pythontk.RigTransfer` from a file's rig and handed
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
        samples: Optional[Mapping[str, Mapping[Any, Sequence[float]]]] = None,
        landed: Optional[Mapping[str, Mapping[str, Any]]] = None,
        stood: Optional[float] = None,
        frame_offset: float = 0.0,
        source_unit: Unit = "cm",
        source_up_axis: str = "y",
        target_unit: Unit = "m",
        target_up_axis: str = "z",
    ) -> None:
        """
        Parameters:
            axes: The section's ``verify_axes``: ``{node id: {frame: [x axis,
                y axis, z axis]}}``, each axis a world vector of the source.
            samples: The section's ``verify_samples``: ``{node id: {frame:
                [x, y, z]}}``, where the source states each node it moves
                (:meth:`stand` measures against them).
            landed: The section's ``verify_landed``: ``{node id: {"point", "axes"}}``,
                where its own channels stand a node at the frame it is measured at, where that is
                not where it plays (a key a solve takes part of over): what a landing,
                which keys those channels, is measured against there in their place.
            stood: The section's ``verify_stood``: the frame the source stood at, which what
                landed is measured at. Without it each node is at the first it is sampled at.
            frame_offset: Added to a source frame to reach the target's.
            source_unit: The source's linear unit; *target_unit* the target's.
            source_up_axis: The source's up axis; *target_up_axis* the
                target's. A Y-up source's axes are turned onto a Z-up target's
                as its points are (:meth:`RigVerify.convert_point`).
        """
        self.axes = dict(axes or {})
        self.samples = dict(samples or {})
        self.landed = dict(landed or {})
        self.stood = stood
        self.frame_offset = float(frame_offset)
        self.source_unit = source_unit
        self.source_up_axis = str(source_up_axis).lower()
        self.target_unit = target_unit
        self.target_up_axis = str(target_up_axis).lower()
        #: Each node's own point, where it landed apart from where its source states
        #: it (:meth:`stand`), in the source node's own axes.
        self.origins: Dict[str, Tuple[float, float, float]] = {}
        #: How each node stood before a record drove it (:meth:`axes_before`).
        self.before: Dict[str, Tuple[int, List[List[float]]]] = {}

    # ---------------------------------------------------------------- measure
    def described(self, node_id: str) -> Optional[Tuple[int, Matrix3]]:
        """``(target frame, axes)``: the frame *node_id* is measured at
        (:meth:`at`), and its axes there (where its own channels stand it, where the
        section says so: :attr:`landed`), each as long as it stands and turned into the
        target's up axis; None where it samples none, or one has no size."""
        frames = self.axes.get(node_id) or {}
        if not frames:
            return None
        first = self.at(frames)
        turned = [
            list(RigVerify.convert_point(a, "m", self.source_up_axis, "m", self.target_up_axis))
            for a in (self.landed.get(node_id) or {}).get("axes") or frames[first]
        ]
        return None if self._unit(turned) is None else (RigVerify.frame_of(first, self.frame_offset), turned)

    def at(self, frames: Iterable[Any]) -> Any:
        """Which of *frames*, those the section samples a node at, what landed of it is measured
        at: the one the source stood at (*stood*), where a node that landed standing and one that
        plays both are where the source has them; else the first."""
        return min(frames, key=lambda frame: (float(frame) != self.stood, float(frame)))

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
                landed = sample_axes(node_id, frame) or ()  # its size with them: how squeezed it stands
                if self._unit(landed) is not None:
                    corrections[node_id] = self.correction(source, landed)
        return corrections

    def axes_before(
        self,
        sample_axes: Callable[[str, int], Optional[Sequence[Sequence[float]]]],
        nodes: Iterable[str],
    ) -> Dict[str, Tuple[int, List[List[float]]]]:
        """How each of *nodes* stands before a record drives it: ``{node id: (target
        frame, its world axes there)}``, at the frame it is measured at (:meth:`at`), as
        *sample_axes* reads them (its size with them). Asked once the builder has
        spelled each node as its records need it, and before the first is built.
        ``RigVerify.verify_plan`` measures a node's turn from there: measured from the
        built node's own first frame, a turn a record makes at every frame alike
        cancels with the hosts' axis conventions and passes. A builder that spells a
        node on other axes afterwards (a chain it points for a solver) turns what is
        kept of it in :attr:`before` with it.

        Parameters:
            sample_axes: ``(node id, frame) -> [x, y, z axis]`` or None.
            nodes: The node ids to keep.
        """
        wanted: Dict[int, List[str]] = {}
        for node_id in sorted(set(nodes)):
            described = self.described(node_id)
            if described is not None:
                wanted.setdefault(described[0], []).append(node_id)
        self.before = {}
        for frame in sorted(wanted):
            for node_id in wanted[frame]:
                axes = sample_axes(node_id, frame)
                if axes and self._unit(axes) is not None:
                    self.before[node_id] = (frame, [[float(v) for v in axis] for axis in axes])
        return self.before

    #: How far, of the default verify tolerance, a node may land from where its source
    #: states it and still stand there: what reading a place back leaves.
    STANDS: float = 1e-3

    def stand(self, sample_world: Callable[[str, int], Optional[Sequence[float]]]) -> Dict[str, Tuple[float, float, float]]:
        """Where each node the section samples LANDED, against where its source states
        it: ``{node id: its own point}``, how far the landed node stands from the stated
        one at the frame it is measured at (:meth:`at`), of those with its place and its axes, told in
        the source node's own axes (its size with them), so the point goes where the
        node does. Asked before the build, as :meth:`measure` is: a record built wrong
        at that frame is no point of the node's. A node that landed where it is stated,
        one the builder cannot sample and one with no size there are left out. Kept as
        :attr:`origins`.

        Parameters:
            sample_world: ``(node id, frame) -> [x, y, z]`` of what landed, or None.
        """
        near = self.STANDS * RigVerify.default_tolerance(self.target_unit)
        wanted: Dict[int, List[Tuple[str, Sequence[float], Sequence[Sequence[float]]]]] = {}
        for node_id, places in sorted(self.samples.items()):
            held = self.axes.get(node_id) or {}
            both = [frame for frame in places if frame in held]
            if both:
                first = self.at(both)
                own = self.landed.get(node_id) or {}
                stands = (own.get("point") or places[first], own.get("axes") or held[first])
                wanted.setdefault(RigVerify.frame_of(first, self.frame_offset), []).append((node_id, *stands))
        self.origins = {}
        for frame in sorted(wanted):
            for node_id, place, axes in wanted[frame]:
                landed = sample_world(node_id, frame)
                if landed is None:
                    continue
                apart = [float(got) - want for got, want in zip(landed, self.carried(place))]
                own = self._along([self.carried(axis) for axis in axes], apart) if max(map(abs, apart)) > near else None
                if own is not None:
                    self.origins[node_id] = own
        return self.origins

    def carried(self, vector: Sequence[float]) -> Tuple[float, float, float]:
        """A point or an axis of the source, in the target's unit and up axis."""
        return RigVerify.convert_point(vector, self.source_unit, self.source_up_axis, self.target_unit, self.target_up_axis)

    @classmethod
    def _along(cls, axes: Sequence[Sequence[float]], vector: Sequence[float]) -> Optional[Tuple[float, float, float]]:
        """*vector* as so much of each of three *axes* (Cramer's rule); None where the
        axes span no volume."""
        if len(axes) != 3:
            return None
        whole = RigVerify.volume(axes)
        reach = max((abs(float(v)) for axis in axes for v in axis), default=0.0)
        if abs(whole) <= 1e-12 * reach**3:
            return None
        return tuple(RigVerify.volume([vector if at == i else axis for at, axis in enumerate(axes)]) / whole for i in range(3))

    @classmethod
    def correction(cls, source: Sequence[Sequence[float]], landed: Sequence[Sequence[float]]) -> Matrix3:
        """``C[i][j]`` = how much of landed axis ``j`` source axis ``i`` is, each told as long as 1
        and in one world: of axes square to each other one's length along the other, and of a
        sheared node's, which lean, what they add up from (``RigVerify.axes_in``). Of axes that stand all
        in line, each on several of the others, how long each is as handed over tells which is which."""
        return RigVerify.axes_in(source, landed) or RigVerify.by_length(source, landed) or [[sum(a * b for a, b in zip(axis, other)) for other in cls._unit(landed)] for axis in cls._unit(source)]

    #: How far a node's own channels may stand it from where it plays and say nothing.
    NEAR: float = 1e-6

    @classmethod
    def elsewhere(cls, own: Tuple[Sequence[float], Sequence[Sequence[float]]], plays: Tuple[Sequence[float], Sequence[Sequence[float]]]) -> bool:
        """Whether *own*, where a node's own channels stand it, its ``(place, axes)``, is not where it *plays*
        (what a section's ``verify_landed`` holds): each axis for as long as it is, however small the node is then.

        Example:
            >>> tiny, turned = [[1e-12, 0, 0], [0, 1e-12, 0], [0, 0, 1]], [[0, 1e-12, 0], [-1e-12, 0, 0], [0, 0, 1]]
            >>> RigLanding.elsewhere(((0, 0, 0), tiny), ((0, 0, 0), tiny)), RigLanding.elsewhere(((0, 0, 0), turned), ((0, 0, 0), tiny))
            (False, True)
        """
        if any(abs(a - b) > cls.NEAR * max(1.0, abs(b)) for a, b in zip(own[0], plays[0])):
            return True
        long = [sqrt(sum(float(v) ** 2 for v in axis)) for axis in plays[1]]
        return any(abs(a - b) > cls.NEAR * size for one, other, size in zip(own[1], plays[1], long) for a, b in zip(one, other))

    @staticmethod
    def _unit(axes: Sequence[Sequence[float]]) -> Optional[Matrix3]:
        if len(axes) != 3:
            return None
        out = []
        for axis in axes:
            length = sqrt(sum(float(v) * float(v) for v in axis))
            if not length:  # as small as an app has one of no size, it goes some way still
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
        if RigVerify.volume(correction) < 0.0:  # a mirror: no turn takes one frame onto the other
            return None
        return mapped

    @classmethod
    def exact(cls, correction: Optional[Sequence[Sequence[float]]]) -> Optional[Matrix3]:
        """*correction* as the swap of axes it is (:meth:`swap`), each number of it 0 or
        +-1: a measured one holds the sampling's error, which whatever is built from it
        would hold in turn. None where it swaps none.

        Example:
            >>> RigLanding.exact([[1e-7, 0.9999999, 0], [-1, 2e-7, 0], [0, 0, 1]])
            [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        """
        mapped = cls.swap(correction)
        if mapped is None:
            return None
        return [[mapped[axis][1] if AXES[j] == mapped[axis][0] else 0.0 for j in range(3)] for axis in AXES]

    @staticmethod
    def frame(correction: Sequence[Sequence[float]]) -> Matrix3:
        """The source's axes in the landed node's own, as COLUMNS (the
        correction's transpose): the turn that takes the landed frame onto
        the source's, post-multiplied (``source = landed @ frame``)."""
        return [[float(correction[j][i]) for j in range(3)] for i in range(3)]

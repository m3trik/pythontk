# !/usr/bin/python
# coding=utf-8
"""Point-cloud verification for a rebuilt rig -- pure math, no DCC.

Section 9.4 of the schema: verification is a step, not a hope, and it is ONE
implementation. The exporter that sampled the source, the importer that built
the target and the tests that guard both all measure through this, so the
number a ``diverged`` report entry carries (section 10) is the same number
everywhere. A DCC contributes a sampler (world-space points of one object at
one frame); everything about *comparing* them lives here.
"""

from __future__ import annotations

import logging
from collections import Counter
from contextlib import nullcontext
from itertools import permutations
from math import asin, degrees, inf, isfinite, isnan, log, sqrt
from typing import Any, Callable, ContextManager, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from pythontk.core_utils.containment import Containment
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph, RigRefusal
from pythontk.core_utils.engines.rig_graph.rig_report import ReportEntry
from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.scene_crossing import SceneCrossing, Unit

Point = Tuple[float, float, float]
Axes = Sequence[Sequence[float]]
#: How far from its source a record may stand, as a PHYSICAL length: one centimeter.
#: It is fixed in meters so a meter-scaled source is not held to a bar 100x looser
#: than a centimeter-scaled one.
VERIFY_TOLERANCE_M = 0.01
#: How far out a node's axes are compared, in meters: a turn moves a point
#: this far from the node's origin, so at :data:`VERIFY_TOLERANCE_M` a turn of
#: 0.57 degrees (or a scale of 1%) is a miss, as a 1 cm move is.
AXIS_REACH_M = 1.0
#: How much of the tolerance a record is given that its target can tell exactly another way
#: (the build's ``exact``), until it is told that way: a turn of 0.06 degrees is a miss.
#: What a record kept as built stands off by more than is named (``degraded``, reason ``near``).
EXACT = 0.1


class RigVerify:
    """Compare sampled world points of one object against ground truth.

    The measurement is split, because a single "worst distance" hides WHICH
    thing went wrong: ``rigid`` is the length of the MEAN delta -- the whole
    object displaced as one (a placement / parent-space error) -- and
    ``residual`` is the worst per-point distance from that mean -- the shape
    itself deformed differently (a skinning / solver error). A return leg
    reading 0.0126 mm rigid and 0.0605 mm residual is a different diagnosis
    from the reverse, and only the split says so.

    Units are whatever the caller sampled in; a tolerance is in the same unit.

    A node is measured as its frame where both sides sampled one: its origin,
    and its turn since its first sampled frame as the points that turn moves
    :data:`AXIS_REACH_M` out (:meth:`turn_gap`), so a node that only turns (a
    wheel's spin) is measured, and a fixed turn between the two hosts' axes (a
    bone's against its joint's) is not.
    """

    #: How many parts of a range a rig is checked at the ends of (:meth:`frames`).
    PARTS = 4

    @classmethod
    def frames(cls, start: float, end: float, *others: Tuple[float, float]) -> List[float]:
        """The whole frames a rig that plays from *start* to *end* is checked at: both, and
        those that part the range evenly between, since a rig may stand right at its ends and
        go another way from one to the other. Each of *others*, a range it plays too, is so
        checked as well.

        Example:
            >>> RigVerify.frames(1, 24)
            [1.0, 7.0, 12.0, 18.0, 24.0]
        """
        ranges = ((start, end), *others)
        return sorted({float(round(first + (last - first) * part / cls.PARTS)) for first, last in ranges for part in range(cls.PARTS + 1)})

    @staticmethod
    def worst(gaps: Iterable[float]) -> float:
        """The largest of *gaps*, infinite where one is no number: a value that could not be
        worked out is no match, and Python's ``max`` passes over it (no comparison with it is
        true). What measures against a tolerance takes its worst here, a test too.

        Raises:
            ValueError: there is none: nothing measured is no measure of 0.

        Example:
            >>> RigVerify.worst([0.5, float("nan"), 0.25])
            inf
        """
        return max(inf if isnan(gap) else gap for gap in gaps)

    @classmethod
    def compare(cls, want: Sequence[Point], got: Sequence[Point]) -> Dict[str, Any]:
        """Measure *got* against *want*, point by point, at one frame.

        Parameters:
            want: Ground-truth world points, in sample order.
            got: The rebuilt object's world points, same order.

        Returns:
            dict: ``worst`` (largest per-point distance), ``rigid`` (length of
                the mean delta), ``residual`` (largest distance from that
                mean) and ``count`` (points compared).

        Raises:
            ValueError: the point counts differ. A topology mismatch is not a
                distance, and reporting one as a large number would let it
                pass a generous tolerance.
        """
        if len(want) != len(got):
            raise ValueError(
                f"point count differs: {len(want)} expected, {len(got)} sampled"
            )
        n = len(want)
        if not n:
            return {"worst": 0.0, "rigid": 0.0, "residual": 0.0, "count": 0}
        deltas = [
            (gx - wx, gy - wy, gz - wz) for (wx, wy, wz), (gx, gy, gz) in zip(want, got)
        ]
        mean = tuple(sum(d[k] for d in deltas) / n for k in range(3))
        worst = cls.worst(sqrt(dx * dx + dy * dy + dz * dz) for dx, dy, dz in deltas)
        rigid = cls.worst([sqrt(sum(m * m for m in mean))])
        residual = cls.worst(
            sqrt(sum((d[k] - mean[k]) ** 2 for k in range(3))) for d in deltas
        )
        return {"worst": worst, "rigid": rigid, "residual": residual, "count": n}

    @staticmethod
    def volume(m: Sequence[Sequence[float]]) -> float:
        """What the three axes *m* span, less than nothing where they are mirrored."""
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )

    @staticmethod
    def _inverse(axes: Sequence[Sequence[float]], least: float = 1e-12) -> Optional[List[List[float]]]:
        """The inverse of the 3x3 whose COLUMNS are *axes*, as rows; ``None``
        where it is singular (a zero scale), the volume of the three below *least*."""
        (a, d, g), (b, e, h), (c, f, i) = axes  # columns -> m[row][col]
        det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        if abs(det) < least:
            return None
        return [
            [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
        ]

    #: What an app holds the rest of a bone to, as a turn: it keeps one by its ends and a roll.
    HELD: float = 4e-6
    #: Three axes, each as long as 1, of less volume than this lie in one plane, for what singles tell of them:
    #: those of a node turned under one sized to nothing are some length each, and all but in line.
    FLAT: float = 1e-5
    #: How far apart two directions singles hold may be and be one.
    SAME: float = 1e-6

    @classmethod
    def axes_in(cls, axes: Sequence[Sequence[float]], other: Sequence[Sequence[float]]) -> Optional[List[List[float]]]:
        """``C[i][j]`` = how much of axis ``j`` of *other* axis ``i`` of *axes* is, each as long
        as 1 and all in one world: what each adds up from, for a sheared node's axes lean. Where
        each lies on one of *other* as near as such a stand can be told, it is that one: a chain
        of joints each sized unevenly stands squeezed all but flat till the rig that takes those
        sizes back is built, and tells what its rests are held to (:attr:`HELD`) many times over.
        Each on several alike, all in line (:attr:`SAME`), how long they are tells which (:meth:`by_length`).
        None where *other* spans no volume (:attr:`FLAT`) and none lies on another, or that tells none either."""
        if not all(any(axis) for axis in (*axes, *other)):
            return None
        ones, others = cls._unit(axes), cls._unit(other)
        (laid, apart), (_other, next_apart), *_rest = cls._laid(ones, others)
        if apart <= cls._told_to(other):
            return laid if next_apart - apart > cls.SAME else cls.by_length(axes, other, sure=True)
        inverse = cls._inverse(others, cls.FLAT)
        return None if inverse is None else [[sum(axis[r] * inverse[j][r] for r in range(3)) for j in range(3)] for axis in ones]

    @classmethod
    def swaps(cls, axes: Sequence[Sequence[float]], other: Sequence[Sequence[float]]) -> List[List[List[float]]]:
        """Each ``C`` (:meth:`axes_in`) that lays each of *axes* on one of *other* or its negative, as near as such
        a stand can be told: several where they stand all in line, as those of a node under one with a size on one
        axis alone do."""
        if not all(any(axis) for axis in (*axes, *other)):
            return []
        found = cls._laid(cls._unit(axes), cls._unit(other))
        within = min(cls._told_to(other), found[0][1] + cls.SAME)
        return [laid for laid, apart in found if apart <= within]

    @classmethod
    def by_length(cls, axes: Sequence[Sequence[float]], other: Sequence[Sequence[float]], sure: bool = False) -> Optional[List[List[float]]]:
        """Of the turns that lay each of *axes* on one of *other* (:meth:`swaps`), the one whose axes are the nearest
        as long, each side's to its longest; of those as near, the one that leaves the most where they are, or none
        where it is to be *sure*. None where no turn does."""
        (long, had), found = ([cls._lengths(axes) for axes in (axes, other)], [])
        for swap in cls.swaps(axes, other):
            if cls.volume(swap) > 0.0:
                gap = max(abs(size / max(long) - sum(abs(part) * by for part, by in zip(row, had)) / max(had)) for row, size in zip(swap, long))
                found.append((round(gap, 5), -sum(swap[i][i] for i in range(3)), swap))
        found.sort()
        return None if not found or sure and len(found) > 1 and found[0][0] == found[1][0] else found[0][2]

    @classmethod
    def _told_to(cls, axes: Sequence[Sequence[float]]) -> float:
        """How near the direction and the length of a node standing on *axes*, their sizes with
        them, can be told: what a rest is held to, as many times over as the stand is squeezed."""
        whole = sqrt(sum(float(v) ** 2 for axis in axes for v in axis))
        inverse = cls._inverse([[float(v) / whole for v in axis] for axis in axes]) if whole else None
        return 0.05 if inverse is None else min(cls.HELD * sqrt(sum(v * v for row in inverse for v in row)), 0.05)

    @staticmethod
    def _unit(axes: Sequence[Sequence[float]]) -> List[List[float]]:
        """Each of *axes*, none of them nothing, as long as 1."""
        return [[float(v) / size for v in axis] for axis in axes for size in (sqrt(sum(float(v) ** 2 for v in axis)),)]

    @classmethod
    def _laid(cls, axes: Sequence[Sequence[float]], other: Sequence[Sequence[float]]) -> List[Tuple[List[List[float]], float]]:
        """Each swap that lays each of *axes* on one of *other* or its negative,
        and how far apart the farthest of them lie, the nearest first."""
        found = []
        for order in permutations(range(3)):
            signs = [1.0 if sum(a * b for a, b in zip(axis, other[at])) > 0.0 else -1.0 for axis, at in zip(axes, order)]
            apart = cls.worst(abs(a - sign * b) for axis, at, sign in zip(axes, order, signs) for a, b in zip(axis, other[at]))
            found.append(([[sign if j == at else 0.0 for j in range(3)] for at, sign in zip(order, signs)], apart))
        return sorted(found, key=lambda each: each[1])

    @classmethod
    def turn_gap(
        cls,
        want_first: Sequence[Sequence[float]],
        want_now: Sequence[Sequence[float]],
        got_first: Sequence[Sequence[float]],
        got_now: Sequence[Sequence[float]],
        reach: float,
        played: Optional[Sequence[Sequence[float]]] = None,
    ) -> Optional[float]:
        """How far apart two nodes' turns since a first frame are, *reach*
        out: the largest distance between where each side carries the tip of an
        axis the source's node had then, the target's told by its own axes there
        (:meth:`axes_in`). A fixed turn between the two sides' axes cancels,
        so the hosts' axis conventions (a bone's against its joint's) never
        count; a scale counts as a turn does. Lengths no further apart than such
        a stand can be told are one length.

        Parameters:
            want_first / want_now: The source's three world axes at its first
                sampled frame and now, in the target's unit and up axis.
            got_first / got_now: The target's, at the same frames.
            reach: How far out the tips are, in the target's unit.
            played: The source's axes the tips are that far out on, where those are not its
                first: a stand from before the rig is built may be of another size altogether.

        Returns:
            float | None: The gap, in the target's unit; ``None`` where a first
                frame's axes are degenerate: nothing is told by them (:meth:`gaps`).
        """
        long = [cls._lengths(axes) for axes in (want_first, got_first)]
        fixed = cls.axes_in(want_first, got_first)
        if fixed is None:
            return None
        near, gaps = cls._told_to(got_first), []
        out = [sqrt(sum(float(v) ** 2 for v in axis)) or was for axis, was in zip(played or want_first, long[0])]
        for want, was, parts, size in zip(want_now, long[0], fixed, out):
            parts = [part if abs(had / was - 1.0) <= near else part * was / had for part, had in zip(parts, long[1])]
            gaps.append(sqrt(sum((want[r] - sum(part * axis[r] for part, axis in zip(parts, got_now))) ** 2 for r in range(3))) / size)
        return reach * cls.worst(gaps)

    #: The size a node that has none at any frame is measured by: one app holds a size of 0 as a hundred
    #: millionth or less, another as 0, and neither draws a thing.
    NOTHING: float = 1e-4

    @staticmethod
    def _lengths(axes: Sequence[Sequence[float]]) -> List[float]:
        """How long each of *axes* is."""
        return [sqrt(sum(float(v) ** 2 for v in axis)) for axis in axes]

    @classmethod
    def gaps(cls, stands: Sequence[Tuple[Axes, Axes]], reach: float, before: Optional[Tuple[Axes, Axes]] = None) -> List[float]:
        """How far apart the axes of two nodes are at each of *stands* (``(the source's, the target's)`` at one frame),
        *reach* out, but for the one turn between them that each side names its axes by, which no frame changes
        (:meth:`turn_gap`). How both stood *before* what holds them was built tells it, whatever size they had
        then: one that pops in later has directions, and is as long as at the first frame it has a size. Else that
        first frame does. Where each stands flat, no frame tells it, but all of them do: the one turn that fits them best.

        Example:
            >>> flat = ((2.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
            >>> [round(gap, 6) for gap in RigVerify.gaps([(flat, ((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), (2.0, 0.0, 0.0)))], 1.0)]
            [0.0]
            >>> [round(gap, 6) for gap in RigVerify.gaps([(flat, ((2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 1.0)))], 1.0)]
            [1.0]
        """
        if not stands:
            return []
        sound = [stand for stand in stands if all(isfinite(v) for axes in stand for axis in axes for v in axis)]
        most = [max((max(cls._lengths(stand[side])) for stand in sound), default=0.0) for side in (0, 1)]
        whole = next((stand for stand in sound if all(max(cls._lengths(axes)) > cls.SAME * long for axes, long in zip(stand, most)) and cls.axes_in(*stand)), None)
        first = whole and (*whole, whole[0])
        if before is not None:
            if whole is None:  # an axis with no size to tell a miss by is told by the node's longest
                own, long = before, max(most[0], cls.NOTHING * reach)
                played = [[size if size > cls.SAME * long else long] for size in cls._lengths(stands[0][0])]
            else:
                own, played = cls._grown(before, whole), cls._as_long(stands[0][0], whole[0])
            first = (*own, played) if cls.axes_in(*own) else first
        if first is not None:
            return [cls.turn_gap(first[0], want, first[1], got, reach, first[2]) for want, got in stands]
        turn = cls._fitted([*((want, got, 1.0) for want, got in sound), *([(*before, 1e3)] if before is not None else [])])
        return [reach * cls._apart(turn, want, got, cls.NOTHING * reach) for want, got in stands]

    @classmethod
    def _as_long(cls, axes: Axes, like: Axes) -> List[List[float]]:
        """*axes*, each that is all but nothing beside the one *like* it as long as that."""
        long = zip(axes, cls._lengths(axes), cls._lengths(like))
        return [[float(v) * (size / had if 0.0 < had < cls.SAME * size else 1.0) for v in axis] for axis, had, size in long]

    @classmethod
    def _grown(cls, before: Tuple[Axes, Axes], whole: Tuple[Axes, Axes]) -> Tuple[Any, Any]:
        """How both nodes stood *before*, each axis that had no size then as long as in *whole*, the first frame where they
        have one: the target's as long beside the source's as it was before, or as that, whichever is nearer. A size its
        record gets wrong at every frame alike is no way one side tells sizes."""
        want, got = (cls._as_long(axes, like) for axes, like in zip(before, whole))
        (want_was, got_was), (want_now, got_now) = ([cls._lengths(axes) for axes in stand] for stand in (before, whole))
        for laid in cls.swaps(*before)[:1]:
            for i, row in enumerate(laid):
                j = next(at for at, part in enumerate(row) if part)
                if got_was[j] < cls.SAME * got_now[j] or want_was[i] < cls.SAME * want_now[i]:
                    now, was = got_now[j] / want_now[i], got_was[j] / want_was[i]
                    by = min((1.0, was), key=lambda ratio: abs(log(ratio / now))) / now
                    got[j] = [v * by for v in got[j]]
        return want, got

    @staticmethod
    def _fitted(stands: Sequence[Tuple[Axes, Axes, float]]) -> List[List[float]]:
        """The one turn (as :meth:`axes_in` tells one) that lays the target's axes on the source's the nearest at all of
        *stands*, each with how much it counts."""
        import numpy as np

        first, _sizes, second = np.linalg.svd(sum(weight * np.array(want, float) @ np.array(got, float).T for want, got, weight in stands) + np.zeros((3, 3)))
        return (first @ second).tolist()

    @classmethod
    def _apart(cls, turn: Sequence[Sequence[float]], want: Axes, got: Axes, least: float) -> float:
        """How far each of *want* is from what *turn* makes of *got*, the farthest, of the longest of them all or of *least*."""
        size = max(*cls._lengths(want), *cls._lengths(got), least)
        return cls.worst(cls._lengths([[axis[r] - sum(part * other[r] for part, other in zip(parts, got)) for r in range(3)] for axis, parts in zip(want, turn)])) / size

    @staticmethod
    def default_tolerance(unit: Unit) -> float:
        """:data:`VERIFY_TOLERANCE_M` expressed in *unit* (``"cm"`` -> 1.0,
        ``"m"`` -> 0.01); an unknown unit is taken as centimeters."""
        return VERIFY_TOLERANCE_M / MathUtils.metres_per_unit(unit, 0.01)

    @classmethod
    def demoted(cls, result: Mapping[str, Any]) -> List[Dict[str, Any]]:
        """The report entries of *result* that took a built record back --
        the ones a consumer warns about, one vocabulary for every DCC."""
        return [entry for entry in result.get("report", []) if entry.get("kind") in ReportEntry.DEMOTED]

    @classmethod
    def planned(cls, result: Mapping[str, Any]) -> List[Dict[str, Any]]:
        """The report entries of *result* the plan decided before anything was
        built: what a consumer names record by record, beside :meth:`summary`'s
        counts."""
        return [entry for entry in result.get("report", []) if entry.get("kind") in ReportEntry.PLANNED]

    @classmethod
    def summary(cls, result: Mapping[str, Any]) -> str:
        """One log line for a build result: what was built, what the bake keeps,
        what was taken back, and -- by rule -- what the plan never tried (a
        ``component`` entry names its blocker in its detail)."""
        planned = Counter(str(e.get("reason")) for e in cls.planned(result))
        line = (
            f"{len(result.get('built', []))} record(s) built, "
            f"{len(result.get('baked', []))} node(s) left to the bake, "
            f"{len(cls.demoted(result))} demoted"
        )
        if planned:
            line += f"; planned to bake by reason: {dict(planned)}"
        return line + "."

    @staticmethod
    def verdict(measured: float, tolerance: float) -> Dict[str, Any]:
        """Pass or fail one measurement, carrying both numbers.

        A ``diverged`` report entry (section 10) is only actionable with its
        numbers, so this returns them beside the boolean rather than the
        boolean alone.

        Parameters:
            measured: The distance measured (typically ``worst``).
            tolerance: How far it may be, in the same unit.

        Returns:
            dict: ``passed``, ``measured``, ``tolerance``.
        """
        return {
            "passed": measured <= tolerance,
            "measured": measured,
            "tolerance": tolerance,
        }

    @staticmethod
    def convert_point(
        point: Sequence[float],
        source_unit: Unit = "cm",
        source_up_axis: str = "y",
        target_unit: Unit = "m",
        target_up_axis: str = "z",
    ) -> Point:
        """A sampled point in the SOURCE's unit and up-axis, spelled in the
        target's -- the conversion both importers apply (a Y-up source's
        ``(x, y, z)`` is a Z-up target's ``(x, -z, y)``)."""
        meters = MathUtils.metres_per_unit(source_unit, 0.01)
        to_meters = MathUtils.metres_per_unit(target_unit, 1.0)
        return SceneCrossing(source_up_axis, meters, target_up_axis, to_meters).point(point)

    @classmethod
    def verify_plan(
        cls,
        result: Dict[str, Any],
        samples: Mapping[str, Mapping[Any, Sequence[float]]],
        sample: Callable[[str, int], Optional[Sequence[float]]],
        *,
        source_unit: Unit = "cm",
        source_up_axis: str = "y",
        target_unit: Unit = "m",
        target_up_axis: str = "z",
        frame_offset: float = 0.0,
        remove: Callable[[str], Any],
        graph: Any = None,
        axes: Optional[Mapping[str, Mapping[Any, Sequence[Sequence[float]]]]] = None,
        sample_axes: Optional[Callable[[str, int], Optional[Sequence[Sequence[float]]]]] = None,
        origins: Optional[Mapping[str, Sequence[float]]] = None,
        before: Optional[Mapping[str, Tuple[int, Sequence[Sequence[float]]]]] = None,
        again: Optional[Callable[[List[str]], Mapping[str, Optional[Exception]]]] = None,
        landed: Optional[Mapping[str, Mapping[str, Any]]] = None,
        playing: Optional[Callable[[], ContextManager[Any]]] = None,
    ) -> List[str]:
        """Section 9.4, once: measure every built record the plan wants verified,
        then demote the misses IN PLACE (each measured on the rig as built,
        before any miss is taken back) -- and, given the graph, take a missed
        record's whole rig component back with it.

        The DCC contributes *sample*: the target's world position of a node id
        at a frame (``None`` when the id resolves to nothing it can measure).
        Everything else -- unit and axis conversion, the comparison, the
        demotion and its report entry -- lives here, so mayatk's importer and
        blendertk's importer cannot drift apart on what "verified" means.

        Parameters:
            result: A builder's ``build()`` result; ``built`` / ``baked`` /
                ``report`` are updated in place.
            samples: ``{node id: {frame: [x, y, z]}}`` as the SOURCE sampled
                them, in ``source_unit`` / ``source_up_axis``.
            sample: ``sample(node_id, frame) -> point | None`` on the target.
            frame_offset: Added to a source frame to reach the target's
                (an FBX import may shift the clock by one).
            remove: ``remove(record_id)`` -- takes a demoted record's build back.
            graph: The RigGraph the plan came from (the object or its plain
                form). With it, every built record sharing a component
                (:meth:`RigGraph.components`) with a diverged or failed one is
                taken back too (``cascaded``): a component is all-or-nothing,
                because a rig with one baked link is a bake with clutter.
            axes: ``{node id: {frame: [x axis, y axis, z axis]}}``, each node's
                world axes as the SOURCE sampled them (the rig's
                ``verify_axes``); with *sample_axes* (the target's, at a
                frame), each node's turn is measured too (:meth:`gaps`).
                Either missing, places alone are compared.
                With *graph*, a chain no pole holds (``RigRecord.free_ids``) is held
                by its reach alone: each app's solver bends it its own way, so the
                nodes it lays, and what hangs under them, are measured and named, their
                turn too (``degraded``, reason ``solver``), and never taken back for it. So
                is a share the two mix two ways (reason ``mix``), but where none or all
                of it is taken: there it is held whole.
            origins: ``{node id: [x, y, z]}``, the point of each node the target
                measures it from where that is not the source's, in the source
                node's own axes (``RigLanding.stand``). Such a node is held to
                where that point stands, by its sampled axes at each frame.
            before: ``{node id: (target frame, [x axis, y axis, z axis])}``, how
                each node stood on the target before a record drove it
                (``RigLanding.axes_before``). A node's turn is measured from each
                side's own at one frame, so that the hosts' axis conventions cancel: the
                one kept here where the node is held there, the target's turn from how it
                stood then, for a record that turns its node alike at every frame would cancel
                with them; else the first it is held at.
            landed: The section's ``verify_landed``: where the source's own channels stand
                a node at that frame, where that is not where it plays: what ``before`` is
                held against there.
                One held whole that stays, and stands off by more than a tenth of the tolerance
                (:data:`EXACT`), is named as well (reason ``near``).
            playing: What each run of frames is read within, where the target has something to
                arrange for a run: nothing of the scene changes while it holds.
            again: ``again(record_ids) -> {record id: None, or the error}``: builds each of the
                records that missed the other way the target has of saying it, where it has
                one, and tells which it built, those it had to build anew beside them too
                (each the way it stood), with the error of one that could not be. Each is then
                measured once more, and taken back only where that misses too. A record *result*
                names ``exact`` turns its node by another way that is: it is asked for its turn alone, and
                before any other record is, for that turn is what else may seem off; but after one that
                stands what it hangs in or goes by wrong, for that may be all its turn is off by. Till then
                the turn is held to a tenth of the tolerance (:data:`EXACT`): what its first way comes that
                near by chance is not kept.

        Returns:
            list: The record ids demoted (``diverged``, then ``cascaded``). A
                record that had samples but nothing measurable on the target
                is reported as
                ``unverified`` and left built: the CHECK did not happen, and
                saying it passed would be the one thing worse than a miss.
        """
        demoted: List[str] = []
        bent: List[Tuple[str, List[str], float, float]] = []  # what a free chain's solver laid elsewhere
        rig = graph if graph is None or isinstance(graph, RigGraph) else RigGraph.from_dict(graph)
        loose = cls.loose(rig, result.get("built", []))
        reach = AXIS_REACH_M / MathUtils.metres_per_unit(target_unit, 1.0)
        tolerance = cls.default_tolerance(target_unit)
        nodes_of = {
            record_id: next(
                (
                    e.get("nodes", [])
                    for e in result.get("report", [])
                    if e.get("record") == record_id
                ),
                [],
            )
            for record_id in result.get("verify", ())
        }

        def said(kind: str, reason: str, record_id: str, detail: Dict[str, Any]) -> None:
            result.setdefault("report", []).append(ReportEntry(kind, reason, record_id, nodes_of.get(record_id, []), detail).to_dict())

        def reading(nodes: Set[str]) -> Any:
            with playing() if playing is not None else nullcontext():
                return cls._read_frame_major(nodes, samples, axes or {}, sample, sample_axes, frame_offset)

        def measured(nodes: Sequence[str], read: Any) -> Tuple[float, int, Optional[float], float, float, int, float]:
            """``(worst, compared, turned, bend, spun, laid, how far off a place is)`` of the *nodes* of one record."""
            worst, compared, turned, bend, spun, laid, moved = 0.0, 0, None, 0.0, 0.0, 0, 0.0
            for node_id in nodes:
                node_samples = samples.get(node_id) or {}
                node_axes = (axes or {}).get(node_id) or {}
                holds = {frame: cls._held(node_id, loose, float(frame)) for frame in node_samples}
                unbuilt: Any = None  # (source axes, target axes) before the build
                stands: List[Tuple[Any, Any, Any]] = []
                stood = (before or {}).get(node_id)
                for frame in sorted(node_samples, key=lambda at: (not holds[at], stood is None or cls.frame_of(at, frame_offset) != stood[0], float(at))):
                    held = holds[frame]
                    at = cls.frame_of(frame, frame_offset)
                    got, got_axes = read.get((node_id, at), (None, None))
                    if got is None:
                        continue
                    expected = cls.convert_point(
                        node_samples[frame], source_unit, source_up_axis, target_unit, target_up_axis
                    )
                    want_axes = node_axes.get(frame)
                    if want_axes:
                        want_axes = [
                            cls.convert_point(v, source_unit, source_up_axis, target_unit, target_up_axis)
                            for v in want_axes
                        ]
                    own = (origins or {}).get(node_id)
                    if own and want_axes:  # the point the target measures the node from
                        expected = tuple(
                            at + sum(float(part) * axis[i] for part, axis in zip(own, want_axes))
                            for i, at in enumerate(expected)
                        )
                    gap = cls.compare([expected], [tuple(got)])["worst"]
                    if held is None:  # laid by the app's own solver: named, never a miss
                        bend, laid = max(bend, gap), laid + 1
                    else:
                        worst, moved = max(worst, gap), max(moved, gap)
                        compared += 1
                    if not (want_axes and got_axes):
                        continue
                    if stood and stood[0] == at and not stands:
                        # As it stood before the build, where that is known: a record
                        # may turn its node from there on, never at that frame too.
                        # The source's own channels stood it so too, where they say otherwise
                        # than what it plays.
                        own_axes = ((landed or {}).get(node_id) or {}).get("axes")
                        unbuilt = ([cls.convert_point(v, source_unit, source_up_axis, target_unit, target_up_axis) for v in own_axes] if own_axes else want_axes, stood[1])
                    stands.append((held, want_axes, got_axes))
                for (held, _want, _got), gap in zip(stands, cls.gaps([stand[1:] for stand in stands], reach, unbuilt)):
                    if held:
                        turned = max(turned or 0.0, gap)
                        worst = max(worst, gap)
                    else:
                        spun = max(spun, gap)
            return worst, compared, turned, bend, spun, laid, moved

        order = {record_id: at for at, record_id in enumerate(result.get("built", []))}
        found: Dict[str, Tuple[float, int, Optional[float], float, float, int, float]] = {}

        def give_up(record_id: str) -> None:
            """Leave what *record_id* drives to the bake."""
            result["built"] = [r for r in result.get("built", []) if r != record_id]
            baked = result.setdefault("baked", [])
            baked.extend(node_id for node_id in nodes_of.get(record_id, ()) if node_id not in baked)

        def take_back(roots: List[str]) -> None:
            """Undo *roots*, and what is one rig with them or with a failed build."""
            taken = roots + (cls._cascade(rig, result, set(roots)) if rig is not None else [])
            # The newest first: each undo puts a node back as its record found it, which is as
            # the records before it had made it.
            for record_id in sorted(taken, key=lambda gone: order.get(gone, -1), reverse=True):
                remove(record_id)
            demoted.extend(taken)

        take_back([])
        asked = [record_id for record_id in result.get("verify", ()) if record_id not in demoted]
        exact = {*result.get("exact", ())} if again is not None else set()  # those not told their turn exactly yet
        tried = {*exact}  # those no other way is left to mend
        while asked:
            read = reading({n for record_id in asked for n in nodes_of[record_id]})
            found.update((record_id, measured(nodes_of[record_id], read)) for record_id in asked)
            verdicts = {record_id: cls.verdict(found[record_id][0], tolerance) for record_id in asked if found[record_id][1]}
            missed = [record_id for record_id, verdict in verdicts.items() if not verdict["passed"]]
            twisted = [record_id for record_id in asked if record_id in exact and (found[record_id][2] or 0.0) > tolerance * EXACT]
            rest = [record_id for record_id in missed if record_id not in twisted]
            astray = {node_id for record_id in rest if twisted and record_id not in tried for node_id in nodes_of[record_id] if measured([node_id], read)[0] > tolerance}
            first = [record_id for record_id in twisted if astray.isdisjoint(cls._grounds(record_id, rig, nodes_of))]
            roots = cls._topmost(first or rest, nodes_of)
            untried = [record_id for record_id in roots if first or record_id not in tried]
            made = again(untried) if again is not None and untried else {}
            tried.update(roots)
            exact.difference_update(roots)
            missed = [*dict.fromkeys((*missed, *twisted))]
            if made:
                lost = {record_id: error for record_id, error in made.items() if error is not None}
                for record_id, error in lost.items():
                    give_up(record_id)
                    result.setdefault("report", []).append(cls._unbuilt(error, record_id, nodes_of.get(record_id, [])))
                demoted.extend(lost)
                take_back([])
                asked = [record_id for record_id in dict.fromkeys((*missed, *made)) if record_id in nodes_of and record_id not in demoted]
                continue
            if twisted and untried:  # what was asked has no other way: each is held as any other from here on
                continue
            going = cls._limits_over(roots, rig, nodes_of, result.get("built", [])) or dict(zip(roots, roots))
            for record_id, missed_by in going.items():
                _worst, compared, turned, *_rest = found[missed_by]
                give_up(record_id)
                off = {**verdicts[missed_by], "unit": target_unit, "compared": compared, **({"turn": turned} if turned is not None else {})}
                said("diverged", "verify", record_id, off)
            take_back([*going])  # once every record asked is measured: with a part gone the rest reads otherwise
            asked = [record_id for record_id in missed if record_id not in demoted]
        for record_id, (_worst, compared, _turned, bend, spun, laid, _moved) in found.items():
            nodes = nodes_of[record_id]
            if max(bend, spun) > tolerance:
                bent.append((record_id, nodes, bend, spun))
            if not compared and not laid and any(samples.get(n) for n in nodes):
                said("unverified", "verify", record_id, {"error": "no measurable target for the sampled nodes"})

        def degraded(record_id: str, reason: str, off: float, spun: float) -> None:
            said("degraded", reason, record_id, {"measured": off, "unit": target_unit, "degrees": degrees(2.0 * asin(min(1.0, spun / (2.0 * reach))))})

        bent = [row for row in bent if row[0] not in demoted]
        for record_id, nodes, bend, spun in bent:
            ways = [loose[at][1] for node_id in nodes for at in [cls._freed(node_id, loose)] if at is not None]
            degraded(record_id, "mix" if ways and None not in ways else "solver", bend, spun)
        told = {*demoted, *(record_id for record_id, *_off in bent)}
        for record_id in cls._topmost([record_id for record_id, off in found.items() if record_id not in told and off[0] > tolerance * EXACT], nodes_of):
            degraded(record_id, "near", found[record_id][6], found[record_id][2] or 0.0)
        return demoted

    @staticmethod
    def _limits_over(roots: Sequence[str], rig: Any, nodes_of: Mapping[str, Sequence[str]], built: Sequence[str]) -> Dict[str, str]:
        """``{each of the *built* records of *rig* that sets a limit of a node one of *roots* stands: that
        one}``: they go first, for a limit holds its node last, and may be what stands it off. Its keys
        hold it the same, so what else is taken back is what misses without it."""
        off = {node_id: record_id for record_id in roots for node_id in nodes_of[record_id]}
        limits = [record for record in (rig.records if rig is not None else ()) if record.sets_limit() and record.id in built]
        return {record.id: off[node_id] for record in limits for node_id in record.target_ids() if node_id in off}

    @staticmethod
    def _grounds(record_id: str, rig: Any, nodes_of: Mapping[str, Sequence[str]]) -> Set[str]:
        """The nodes that stand those of a record as they do, but for what it does itself: what they
        hang in, and, of a record of *rig*, what it goes by and what that hangs in."""
        record, own = None if rig is None else rig.record(record_id), {*nodes_of[record_id]}
        grounds: Set[str] = set()
        for node_id in (*own, *(record.source_ids() if record is not None else ())):
            while node_id and node_id not in grounds:
                grounds.add(node_id)
                node_id = RigGraph.parent_of(node_id)
        return grounds - own

    @staticmethod
    def _topmost(missed: Sequence[str], nodes_of: Mapping[str, Sequence[str]]) -> List[str]:
        """Those of the records *missed* whose nodes hang under no node of another: what hangs
        under one stands at least as far off, so what it does itself is told only without that
        miss. One that moves the node above it too, as the solve of a chain some other record
        stretches, is under none. All of them where each hangs under another."""
        off = {node_id for record_id in missed for node_id in nodes_of[record_id]}

        def under(record_id: str) -> bool:
            for node_id in nodes_of[record_id]:
                above = RigGraph.parent_of(node_id)
                while above:
                    if above in off and above not in nodes_of[record_id]:
                        return True
                    above = RigGraph.parent_of(above)
            return False

        return [record_id for record_id in missed if not under(record_id)] or list(missed)

    @classmethod
    def loose(cls, graph: Any, built: Iterable[str]) -> Dict[str, Tuple[bool, Any]]:
        """``{node id: (whether its place is still held, the record that mixes it)}`` for the nodes
        the built records of *graph* leave to the app's own solver (``RigRecord.free_ids``), no
        record, or to its own way to mix (``RigRecord.mixed_apart``); and for those a record works
        out from one of them, or from what hangs under one, which stand apart as far as it does:
        their place is held where the record leaves it to them."""
        if graph is None:
            return {}
        rig = graph if isinstance(graph, RigGraph) else RigGraph.from_dict(graph)
        built, out = set(built), {}
        records = [record for record in rig.records if record.id in built]
        for record in records:
            mixes = record if record.mixed_apart() else None
            out.update({node_id: (placed, mixes) for node_id, placed in record.free_ids().items()})

        def led(record: Any) -> List[Any]:
            """What mixes each such node *record* reads, but a chain's end read by its place alone."""
            reads, at = record.reads(), {node_id: cls._freed(node_id, out) for node_id in record.source_ids()}
            return [out[freed][1] for node_id, freed in at.items() if freed and not (freed == node_id and out[freed][0] and reads.get(node_id) == {"translate"})]

        found = bool(out)
        while found:
            found = False
            for record in records:
                new = [node_id for node_id in record.target_ids() if node_id not in out]
                ways = led(record) if new else []
                if ways:
                    moved, found = record.moved_ids(), True
                    out.update({node_id: (node_id not in moved and cls._freed(RigGraph.parent_of(node_id), out) is None, None if None in ways else ways[0]) for node_id in new})
        return out

    @classmethod
    def left_free(cls, record: Any, loose: Mapping[str, Tuple[bool, Any]]) -> Dict[str, bool]:
        """``{node id: whether its place is still held}`` for the nodes of *record* that need not stand where the source
        stood once it is built: those it leaves to the app's own solver, or works out from one of *loose* (:meth:`loose`)."""
        if any(cls._freed(node_id, loose) for node_id in record.source_ids()):
            return {node_id: loose[node_id][0] for node_id in record.target_ids() if node_id in loose}
        return record.free_ids()

    @staticmethod
    def _freed(node_id: Optional[str], loose: Mapping[str, Tuple[bool, Any]]) -> Optional[str]:
        """The nearest node of *loose* that *node_id* is, or hangs under; ``None`` for none."""
        above = node_id if loose else None
        while above and above not in loose:
            above = RigGraph.parent_of(above)
        return above or None

    @classmethod
    def _held(cls, node_id: str, loose: Mapping[str, Tuple[bool, Any]], frame: float) -> Optional[bool]:
        """How far *node_id* is held at *frame* to where the source stood: ``True`` whole (its
        place and its turn), ``False`` by its place alone (a free chain's end), ``None``
        not at all (a node the solver lays, or one that hangs under such a node)."""
        freed = cls._freed(node_id, loose)
        if freed is None:
            return True
        placed, mixes = loose[freed]
        if mixes is not None and not mixes.mixes_at(frame) and cls._freed(RigGraph.parent_of(freed), loose) is None:
            return True
        return False if freed == node_id and placed else None

    @staticmethod
    def frame_of(frame: Any, offset: float = 0.0) -> float:
        """The target's frame of the source's *frame*, a whole one as an ``int``: a scene told in
        another rate stands between two of its own.

        Example:
            >>> RigVerify.frame_of("12.0", 1), RigVerify.frame_of(6.25)
            (13, 6.25)
        """
        at = float(frame) + offset
        return int(round(at)) if abs(at - round(at)) < 1e-6 else at

    @classmethod
    def _read_frame_major(
        cls,
        nodes: Iterable[str],
        samples: Mapping[str, Mapping[Any, Sequence[float]]],
        axes: Mapping[str, Mapping[Any, Sequence[Sequence[float]]]],
        sample: Callable[[str, int], Optional[Sequence[float]]],
        sample_axes: Optional[Callable[[str, int], Optional[Sequence[Sequence[float]]]]],
        frame_offset: float,
    ) -> Dict[Tuple[str, int], Tuple[Any, Any]]:
        """Every target reading the check needs, ``{(node id, target frame):
        (point, axes)}``, read a frame at a time: a host sampler re-evaluates
        its scene when the frame changes, so each frame is visited once and
        each node read once there, however many records share it."""
        wanted: Dict[int, List[Tuple[str, bool]]] = {}
        for node_id in sorted(nodes):
            node_axes = axes.get(node_id) or {}
            for frame in samples.get(node_id) or {}:
                at = cls.frame_of(frame, frame_offset)
                wanted.setdefault(at, []).append(
                    (node_id, bool(sample_axes and node_axes.get(frame)))
                )
        read: Dict[Tuple[str, int], Tuple[Any, Any]] = {}
        for at in sorted(wanted):
            for node_id, turns in wanted[at]:
                if (node_id, at) in read:
                    continue
                point = sample(node_id, at)
                turned = sample_axes(node_id, at) if turns and point is not None else None
                read[(node_id, at)] = (point, turned)
        return read

    @classmethod
    def unbuilt(cls, record: Any, error: Exception) -> Dict[str, Any]:
        """The report's entry of *record*, whose build raised *error*: a refusal
        (``ptk.RigRefusal``), which takes its component with it, or a ``fault`` nobody foresaw,
        which takes what drives the same alone (:meth:`_cascade`).

        Raises:
            Exception: *error*, a fault, in a run of tests (``Containment.strict``).
        """
        return cls._unbuilt(error, record.id, record.target_ids(), record.label)

    @staticmethod
    def _unbuilt(error: Exception, record_id: str, nodes: Sequence[str], label: str = "") -> Dict[str, Any]:
        """:meth:`unbuilt`, of the record *record_id*, called *label*, which drives *nodes*."""
        fault = not isinstance(error, RigRefusal)
        if fault and Containment().strict:
            raise error
        if fault:
            logging.getLogger(__name__).debug(f"The fault at {label or record_id} ({record_id}):", exc_info=error)
        reason, told = "fault" if fault else "builder_raised", {"error": f"{type(error).__name__}: {error}"}
        return ReportEntry("failed", reason, record_id, list(nodes), told).to_dict()

    @staticmethod
    def _cascade(graph: Any, result: Dict[str, Any], dead: set) -> List[str]:
        """Every built record whose rig component lost a link, given up in *result*: the
        caller takes them back.

        *dead* is this pass's demotions; a ``failed`` build in the report
        counts too. Mirrors the planner's component rule (section 9.3) at
        verify time, so the consumer ends with either a complete, verified
        component or exactly what a bake would have produced. A ``fault`` (:meth:`unbuilt`)
        takes only what drives the same as it does (``RigGraph.sharing``).
        """
        rig = graph if isinstance(graph, RigGraph) else RigGraph.from_dict(graph)
        failed = {str(e["record"]): e.get("reason") for e in result.get("report", []) if e.get("kind") == "failed" and e.get("record")}
        faults = {record_id for record_id, reason in failed.items() if reason == "fault"}
        dead = set(dead) | (failed.keys() - faults)
        built = list(result.get("built", []))
        cascaded: List[str] = []
        lost = dead | faults
        for component in [*rig.components(set(built) | dead), *rig.sharing_each([record_id] for record_id in sorted(faults))]:
            blockers = [rid for rid in component if rid in lost]
            if not blockers:
                continue
            for record_id in component:
                if record_id not in built or record_id in cascaded:
                    continue
                cascaded.append(record_id)
                record = rig.record(record_id)
                nodes = list(record.target_ids()) if record else []
                for node_id in record.baked_ids() if record else ():
                    if node_id not in result.setdefault("baked", []):
                        result["baked"].append(node_id)
                why = {"blocker": blockers[0], "component": len(component)}
                result.setdefault("report", []).append(ReportEntry("cascaded", "component", record_id, nodes, why).to_dict())
        result["built"] = [r for r in built if r not in cascaded]
        return cascaded

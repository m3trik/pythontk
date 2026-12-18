# !/usr/bin/python
# coding=utf-8
"""``MeshReduction``: a mesh made lighter and held to its shape.

Every tool that reduces a mesh asks the same two things of it: how light (a
*target*: a percent of its triangles kept, or a triangle count) and how true
(a *max deviation*: how far the reduction's surface may stray from the
mesh's, as a percent of the mesh's size). This is where both are stated,
measured and met, whatever does the reducing:

- :meth:`MeshReduction.deviation` reads how far a reduction strays, from the
  distances a host measured between the two surfaces;
- :meth:`MeshReduction.fit` makes one reduction to one goal with a host's
  reducer: the count asked where it holds the shape, else the lightest count
  that does (:meth:`MeshReduction.lightest`); :meth:`MeshReduction.reduce`
  is that for one mesh, with the sentence that says where it came out;
- :meth:`MeshReduction.broken_parts` and
  :meth:`MeshReduction.strained_parts` read each part of a combined mesh
  against its own form.

The reducer is the caller's (a DCC's, PyMeshLab's): three callables, *make*,
*measure* and *discard*. A chain of levels is ``LodChain``'s, built on this.
Plain values in and out; nothing here touches a scene or a file.
"""

import logging
import math
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Tuple

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.str_utils._str_utils import StrUtils

logger = logging.getLogger(__name__)


class MeshReduction(HelpMixin):
    """What is asked of a mesh reduction, how far one strays, and the search
    for the lightest that holds its shape."""

    # -------------------------------------------------------------- asked
    #: The units a target is stated in (:meth:`check_target`): a percent of
    #: the mesh's triangles kept, or a triangle count. No vertex count: a
    #: budget and every count here is in triangles, and an authoring tool's
    #: vertex count is not the engine's, which splits a vertex at each UV and
    #: normal seam. How far a reduction may stray is no target: it is the
    #: limit a target is held to (:meth:`check_limit`).
    TARGET_UNITS = ("percent", "triangles")
    #: The fewest triangles a target may ask for: a closed surface has four.
    MIN_TARGET = 4
    #: How far over its target a reduction lands before the mesh is taken to
    #: reduce no further: a reducer comes within a triangle or two of a count
    #: the mesh can reach. Also how much lighter than the mesh a reduction
    #: found by a search is, at the least: a near twin is no reduction.
    TARGET_TOLERANCE = 0.1
    #: How far a reduction may stray (:meth:`deviation`, a percent of the
    #: mesh's size) and still hold its shape, where a chain of levels states
    #: no max deviation. Set against pictures of production assemblies: under
    #: it their frames and rails stand, past it they fan into slivers or are
    #: gone.
    SHAPE_LIMIT = 2.0
    #: The points a host measures from, each way, spread over the surface by
    #: area (``MathUtils.sample_triangles``): a face a reduction laid across
    #: a hollow strays in its middle, where it has no vertex. Enough of them
    #: that a part a thousandth of the area still holds a score of points.
    DEVIATION_SAMPLES = 20000
    #: The axes a reduction may be held symmetric about (:meth:`check_symmetry`),
    #: each the mesh's own, in object space: ``"x"`` mirrors across the plane
    #: through the object's origin that the Y and Z axes span.
    SYMMETRY_AXES = ("x", "y", "z")

    @classmethod
    def check_symmetry(cls, symmetry: Any) -> Optional[str]:
        """*symmetry* as the object axis a reduction is held symmetric
        about: one of :attr:`SYMMETRY_AXES`, in either case, or ``None``
        for none.

        Raises:
            ValueError: Saying what a symmetry takes.
        """
        if symmetry is None:
            return None
        axis = symmetry.lower() if isinstance(symmetry, str) else None
        if axis not in cls.SYMMETRY_AXES:
            raise ValueError(
                f"A symmetry is an object axis, {', '.join(cls.SYMMETRY_AXES)} or None, not {symmetry!r}."
            )
        return axis

    @classmethod
    def typed_targets(cls, text: Optional[str]) -> Tuple[List[float], str]:
        """Targets as a field holds them: the numbers typed and the unit they
        are stated in, ``"percent"`` where the text holds a ``%`` (``50%``,
        ``50% 25%``) and ``"triangles"`` otherwise (``5000``).

        Parameters:
            text: What the field holds; ``None`` or blank holds no target.

        Returns:
            The numbers (``StrUtils.typed_numbers``) and their unit, one of
            :attr:`TARGET_UNITS`.

        Raises:
            ValueError: An entry is no number.
        """
        percent, triangles = cls.TARGET_UNITS
        return StrUtils.typed_numbers(text), percent if "%" in (text or "") else triangles

    @classmethod
    def check_unit(cls, unit: str) -> str:
        """*unit* as one of :attr:`TARGET_UNITS`, else ``ValueError``."""
        if unit not in cls.TARGET_UNITS:
            raise ValueError(f"A target is stated in {', '.join(cls.TARGET_UNITS)}, not {unit!r}.")
        return unit

    @classmethod
    def check_target(cls, target: Any, unit: str = "percent") -> float:
        """*target* as what one reduction is asked to keep, checked: a
        percent of the mesh's triangles (above 0, below 100) or, for *unit*
        ``"triangles"``, a whole count of at least :attr:`MIN_TARGET`.

        Returns:
            The percent as a float, the count as an int.

        Raises:
            ValueError: Saying what a target takes.
        """
        cls.check_unit(unit)
        try:
            stated = float(target)
        except (TypeError, ValueError):
            stated = float("nan")
        if unit == "percent":
            if not (math.isfinite(stated) and 0.0 < stated < 100.0):
                raise ValueError(f"A target is a percent of the mesh's triangles, above 0 and below 100, not {target!r}.")
            return stated
        if not (math.isfinite(stated) and stated >= cls.MIN_TARGET and stated == int(stated)):
            raise ValueError(f"A triangle count is a whole number, {cls.MIN_TARGET} or more, not {target!r}.")
        return int(stated)

    @classmethod
    def count(cls, triangles: int, target: Any, unit: str = "percent") -> int:
        """The triangles *target* in *unit* (:meth:`check_target`) asks of a
        mesh of *triangles*: the share of them, or the count as stated; never
        under :attr:`MIN_TARGET`."""
        stated = cls.check_target(target, unit)
        if unit == "triangles":
            return int(stated)
        return max(int(float(triangles) * stated / 100.0), cls.MIN_TARGET)

    @staticmethod
    def check_limit(deviation: Any) -> Optional[float]:
        """*deviation* as the max deviation one reduction is held to
        (:meth:`deviation`: mesh reducers' "max deviation"), checked: a
        percent of the mesh's size, above 0 and 100 at most. ``None`` stays
        ``None``: the reduction is not held to the shape, and not measured.

        Raises:
            ValueError: Saying what a max deviation takes.
        """
        if deviation is None:
            return None
        try:
            stated = float(deviation)
        except (TypeError, ValueError):
            stated = float("nan")
        if not (math.isfinite(stated) and 0.0 < stated <= 100.0):
            raise ValueError(
                f"A max deviation is a percent of the mesh's size, above 0 and 100 at most, not {deviation!r}."
            )
        return stated

    # ------------------------------------------------------------ measure
    @classmethod
    def deviation(
        cls, outward: Sequence[float], inward: Sequence[float], bounds: Any
    ) -> Optional[float]:
        """How far a reduction strays from its source, as a percent of the
        source's size.

        Parameters:
            outward: The distance from each point spread over the
                reduction's surface to the source's (what the reduction
                adds: a spike, a face across a hollow).
            inward: The distance from each point spread over the source's
                surface to the reduction's (what the reduction lost).
            bounds: The source's box, ``(low, high)``; its diagonal is the
                size.

        Returns:
            The farthest any point lies from the other surface, either way,
            as a percent of the diagonal (the two-sided Hausdorff distance,
            the "max deviation" of other tools). ``math.inf`` when either way
            has no distance or one that is no finite number: a reduction
            with no area, or blown up, holds no shape. None when the box is
            unknown or flat.

        The farthest point, not where most lie: a pillar or a rail is little
        of a surface's area and all of its outline. Measured on a production
        assembly whose window pillars a reduction had collapsed: 0.35 percent
        by where 99 points in 100 lay, 3 by the farthest, and the pictures
        agreed with the 3.
        """
        try:
            low, high = bounds
            diagonal = sum((float(b) - float(a)) ** 2 for a, b in zip(low, high)) ** 0.5
        except (TypeError, ValueError):
            return None
        if not (diagonal > 0.0 and math.isfinite(diagonal)):
            return None
        reach = 0.0
        for distances in (outward, inward):
            measured = [float(distance) for distance in distances]
            if not measured or not all(map(math.isfinite, measured)):  # checked first: max() skips past a NaN
                return math.inf
            reach = max(reach, max(measured))
        return 100.0 * reach / diagonal

    # ------------------------------------------------------------- search
    #: How one reduction to one goal came out (:attr:`Fit.outcome`).
    #: Made as asked: at the count asked and within its limit, or, with no
    #: count asked, the lightest within the limit.
    AS_ASKED = "as_asked"
    #: Made, over the count asked by more than :attr:`TARGET_TOLERANCE`: the
    #: mesh reduces no further (each separate piece keeps a few triangles).
    SHORT = "short"
    #: Made at the lightest count that holds: the count asked strays past
    #: the limit.
    HELD = "held"
    #: Not made: the count asked came to no fewer triangles than the mesh.
    NO_LIGHTER = "no_lighter"
    #: Not made: nothing lighter than the mesh stays within the limit.
    NONE_HOLDS = "none_holds"

    class Fit(NamedTuple):
        """One reduction to one goal (:meth:`MeshReduction.fit`)."""

        #: The reduction that stands, as the reducer made it; None when none does.
        made: Any
        #: Its triangles.
        triangles: Optional[int]
        #: How it came out: ``AS_ASKED``, ``SHORT``, ``HELD``, ``NO_LIGHTER`` or ``NONE_HOLDS``.
        outcome: str
        #: The count asked; None for the lightest within the limit.
        asked: Optional[int] = None
        #: The max deviation held to; None for none.
        limit: Optional[float] = None
        #: How far the count asked strayed, where it was made and measured.
        strays: Optional[float] = None
        #: The triangles the count asked came to, where it was made.
        landed: Optional[int] = None

    @classmethod
    def landing(cls, target: int, count: Optional[int], above: Optional[int]) -> str:
        """Where a reduction asked for *target* triangles landed with
        *count*, made from a mesh of *above*: :attr:`NO_LIGHTER` when it is
        no lighter than the mesh, :attr:`SHORT` when over its target by more
        than :attr:`TARGET_TOLERANCE`, else :attr:`AS_ASKED` (a count that is
        not known is taken as made).

        A mesh loses no more than its pieces allow (each separate piece
        keeps a few triangles), so a count below that is not reached.
        """
        if count is None or above is None:
            return cls.AS_ASKED
        if count >= above:
            return cls.NO_LIGHTER
        if count > target * (1.0 + cls.TARGET_TOLERANCE):
            return cls.SHORT
        return cls.AS_ASKED

    @classmethod
    def fit(
        cls,
        count: Optional[int],
        limit: Optional[float],
        above: int,
        make: Callable[[int], Any],
        measure: Callable[[Any], Tuple[Optional[int], Optional[float]]],
        discard: Callable[[Any], Any],
        seen: Optional[List[Tuple[int, Optional[int], Optional[float]]]] = None,
    ) -> "MeshReduction.Fit":
        """One reduction of a mesh of *above* triangles, made with a host's
        reducer and held to its shape.

        A *count* that stays within *limit* is kept as made. One that strays
        past it is discarded and made again at the lightest count that
        holds (:meth:`lightest`). With no count the lightest within the
        limit is found; with no limit the count is kept as made, whatever it
        reads. Whatever does not stand when this returns was discarded.

        Parameters:
            count: The triangles asked; ``None`` for the lightest within
                *limit*.
            limit: The max deviation held to, as *measure* reads it; ``None``
                for none.
            above: The mesh's own triangles.
            make: ``make(count)``: the mesh reduced to about *count*
                triangles, the same reduction each time it is asked the same
                count. One stands at a time.
            measure: ``measure(made)``: its ``(triangles, deviation)``
                (:meth:`deviation`), either ``None`` when not known. A
                reduction that cannot be measured is kept as made.
            discard: ``discard(made)``: remove a reduction that is not kept.
            seen: A chain's trials so far, each ``(count asked, count made,
                deviation)``; this one's are added (:meth:`lightest`).

        Returns:
            The :class:`Fit`.

        Raises:
            ValueError: With neither a count nor a limit.
        """
        seen = [] if seen is None else seen
        if count is None:
            if limit is None:
                raise ValueError("State a target or a max deviation; none given.")
            made, triangles = cls.lightest(cls.MIN_TARGET - 1, above, limit, make, measure, discard, seen)
            return cls.Fit(made, triangles, cls.AS_ASKED if made is not None else cls.NONE_HOLDS, None, limit)
        made = make(count)
        triangles, strays = measure(made)
        seen.append((count, triangles, strays))
        landing = cls.landing(count, triangles, above)
        if landing == cls.NO_LIGHTER:
            discard(made)
            return cls.Fit(None, None, landing, count, limit, strays, triangles)
        if limit is not None and strays is not None and strays > limit:
            discard(made)
            held, lighter = cls.lightest(triangles or count, above, limit, make, measure, discard, seen)
            outcome = cls.HELD if held is not None else cls.NONE_HOLDS
            return cls.Fit(held, lighter, outcome, count, limit, strays, triangles)
        return cls.Fit(made, triangles, landing, count, limit, strays, triangles)

    @classmethod
    def reduce(
        cls,
        name: str,
        triangles: int,
        make: Callable[[int], Any],
        measure: Callable[[Any], Tuple[Optional[int], Optional[float]]],
        discard: Callable[[Any], Any],
        *,
        count: Optional[int] = None,
        limit: Optional[float] = None,
        note: Optional[Callable[[str], Any]] = None,
    ) -> "MeshReduction.Fit":
        """One mesh of *triangles* reduced to one goal (:meth:`fit`), and
        the sentence that says where it came out other than as asked.

        A mesh that holds no more than the *count* asked already is left as
        it is, and nothing is made.

        Parameters:
            name: The mesh's name, for the sentence.
            triangles: Its triangles.
            make: ``make(count)``, as :meth:`fit` takes it.
            measure: ``measure(made)``, as :meth:`fit` takes it.
            discard: ``discard(made)``, as :meth:`fit` takes it.
            count: The triangles asked (:meth:`count`); ``None`` for the
                lightest within *limit*.
            limit: The max deviation held to (:meth:`check_limit`); ``None``
                for none.
            note: Where the sentence goes; this module's log when ``None``.

        Returns:
            The :class:`Fit`; its ``made`` is ``None`` for a mesh left as it
            is.

        Raises:
            ValueError: With neither a count nor a limit.
        """
        say = note or logger.warning
        if count is not None and count >= triangles:
            say(f"{name}: not reduced: its {triangles:,} triangles are no more than the {count:,} asked.")
            return cls.Fit(None, None, cls.NO_LIGHTER, count, limit)
        fit = cls.fit(count, limit, triangles, make, measure, discard)
        sentence = cls._said(name, fit)
        if sentence:
            say(sentence)
        return fit

    @classmethod
    def _said(cls, name: str, fit: "MeshReduction.Fit") -> Optional[str]:
        """The sentence for a mesh whose reduction is not what was asked
        (:meth:`reduce`), or None when it is."""
        if fit.outcome == cls.SHORT:
            return f"{name}: {fit.triangles:,} triangles, not the {fit.asked:,} asked: the mesh reduces no further."
        if fit.outcome == cls.HELD:
            return (
                f"{name}: {fit.triangles:,} triangles, not the {fit.asked:,} asked: "
                f"fewer strays past {fit.limit:g}% of its size."
            )
        if fit.outcome == cls.NO_LIGHTER:
            return f"{name}: not reduced: the mesh reduces no further."
        if fit.outcome == cls.NONE_HOLDS and fit.asked is None:
            return f"{name}: not reduced: nothing lighter stays within {fit.limit:g}% of its size."
        if fit.outcome == cls.NONE_HOLDS:
            return (
                f"{name}: not reduced: at {fit.asked:,} triangles it strays {fit.strays:.2g}% of its size, "
                f"and nothing lighter stays within {fit.limit:g}%."
            )
        return None

    @classmethod
    def lightest(
        cls,
        fails: int,
        above: int,
        limit: float,
        make: Callable[[int], Any],
        measure: Callable[[Any], Tuple[Optional[int], Optional[float]]],
        discard: Callable[[Any], Any],
        seen: Optional[List[Tuple[int, Optional[int], Optional[float]]]] = None,
    ) -> Tuple[Any, Optional[int]]:
        """One mesh reduced to the fewest triangles that stray no further
        than *limit*.

        A bisection over the count asked, between *fails* (a count known not
        to hold) and the mesh, stepping by the counts' ratio until the two
        ends are within :attr:`TARGET_TOLERANCE`: the count found is within
        that of the lightest that holds, never the lightest to the triangle.
        Where no trial held by then, the heaviest count that is still a
        reduction is tried once before none is given. It begins from *seen*, a
        chain's trials so far, and adds its own: a count that strayed past
        *limit* fails and so does every lighter one, whatever a lighter
        trial read, and the lightest count above them that stayed within it
        holds. A reading is the farthest of the points sampled: it can fall
        short of how far a reduction strays and never passes it, so the
        trial that strayed is the one believed (measured on a production
        assembly: three counts read 1.26 percent, and a lighter one, tried
        alone, had read under 1).

        A trial that fails is discarded; one that holds stands until the
        next is made, so the last trial is the reduction when it is the one
        found. Any other count found is made once more, and not measured
        again.

        Parameters:
            fails: A count known not to hold.
            above: The mesh's own triangles.
            limit: The max deviation to hold, as *measure* reads it.
            make: ``make(count)``: the mesh reduced to about *count*.
            measure: ``measure(made)``: its ``(triangles, deviation)``.
            discard: ``discard(made)``: remove a trial that is not kept.
            seen: The trials so far, each ``(count asked, count made,
                deviation)``; this search's are added.

        Returns:
            ``(the reduction, its triangles)``, or ``(None, None)`` when
            none lighter than the mesh by more than
            :attr:`TARGET_TOLERANCE` holds: the mesh stands whole.
        """
        seen = [] if seen is None else seen
        step = 1.0 + cls.TARGET_TOLERANCE
        ceiling = int(above / step)  # the heaviest count that is still a reduction of its own
        measured = [trial for trial in seen if trial[1] is not None and trial[2] is not None]
        fails = max([int(fails), cls.MIN_TARGET - 1] + [ask for ask, _, strays in measured if strays > limit])
        # best: the count to ask, and the count it makes
        best = min(
            ((ask, made) for ask, made, strays in measured if strays <= limit and made <= ceiling and ask > fails),
            default=None,
        )
        holds = best[0] if best else ceiling + 1
        standing = None  # the trial left standing: the last made, when it held
        while holds - fails > 1 and holds > fails * step:
            ask = min(max(int(round(math.sqrt(max(fails, 1) * holds))), fails + 1), holds - 1)
            if standing is not None:  # one reduction stands at a time
                discard(standing)
            standing = make(ask)
            made, strays = measure(standing)
            seen.append((ask, made, strays))
            if made is not None and made <= ceiling and strays is not None and strays <= limit:
                holds, best = ask, (ask, made)
            else:
                fails = ask
                discard(standing)
                standing = None
        if best is None and ceiling > fails:  # the bracket closed below the heaviest reduction: try it
            standing = make(ceiling)
            made, strays = measure(standing)
            seen.append((ceiling, made, strays))
            if made is not None and made <= ceiling and strays is not None and strays <= limit:
                best = (ceiling, made)
            else:
                discard(standing)
        if best is None:
            return None, None
        return (standing if standing is not None else make(best[0])), best[1]

    # -------------------------------------------------------------- parts
    #: How far a small part of a combined mesh (a shell of its own) may
    #: stray from its own form in the source before it no longer holds its shape, in
    #: percent of the PART's size, where none is stated. Set against
    #: pictures of a production assembly's reduction: the parts past 8 were the
    #: slivers left of wipers, rings, bolts and bumper studs, and the reduction
    #: showed clean without them; at 10 a crumpled ring and two studs
    #: stayed, at 6 half again as many triangles went and the picture did
    #: not change.
    PART_LIMIT = 8.0

    #: The largest part that is left out, in percent of the mesh's size. A
    #: part over it is no clutter to clear, whatever is left of it: it is
    #: held to the reduction's own max deviation, of its own size, and made
    #: again when it strays (:meth:`strained_parts`). Measured on a
    #: production assembly: lines a fifth to a quarter of the mesh long had
    #: gone, and its cab, 242 triangles of 16,894, had lost the frames of
    #: its windows while the reduction read within 2 percent of the mesh.
    PART_SIZE = 10.0

    #: The points a part is measured with, each way, while it is made again
    #: on its own (:meth:`lightest`): a part is a fraction of a mesh, and
    #: every trial of every part is measured.
    MEND_SAMPLES = 2000

    #: Triangles of each part measured at their middles, besides the points
    #: spread by area: a sliver is too little of a surface to draw one.
    PART_SAMPLES = 16

    #: A broken part stays when its absence would stray more than this many
    #: times as far as what is left of it does (and past the reduction's max
    #: deviation): a post left a flat sliver its full height still marks
    #: where the post stands. A wiper left as a spike strays about as far as
    #: no wiper does (measured on a production assembly: 1.3 times).
    PART_LOSS = 2.0

    #: The most point-and-triangle pairs one part is read against its own
    #: surface with (every pair is tried). A part past it is read as the
    #: whole mesh is: it is most of the mesh, and what stands nearest its
    #: points is its own surface.
    PART_PAIRS = 20_000_000

    @staticmethod
    def check_part_deviation(part_deviation: Any) -> Optional[float]:
        """*part_deviation* as how far a part may stray from its own form
        (:meth:`broken_parts`), checked: a percent of the part's size, above
        0. ``None`` stays ``None``: no part is judged.

        Raises:
            ValueError: Saying what it takes.
        """
        if part_deviation is None:
            return None
        try:
            stated = float(part_deviation)
        except (TypeError, ValueError):
            stated = float("nan")
        if not (math.isfinite(stated) and stated > 0.0):
            raise ValueError(f"A part's max deviation is a percent of its own size, above 0, not {part_deviation!r}.")
        return stated

    @classmethod
    def _read_parts(cls, source, reduced, nearest, samples):
        """What *reduced* kept of each part of *source* (a shell of its own), for
        :meth:`broken_parts` and :meth:`strained_parts`: each triangle's
        part in both meshes, each part's box and size, and how far it strays
        from its OWN form (``share``, a percent of its size). ``None`` for a
        mesh of one part, or one cut into loose faces (under four triangles
        a part: no part to judge).

        Each part is read against its own surface both ways: how far its
        the source points stand from the reduction's own remains of it, and how far
        those stand from the part. Another part's surface close by does not
        vouch for it: a wiper left as a spike lies along the frame it wiped,
        and a cab that lost its window frames has the seats right behind
        them."""
        from types import SimpleNamespace

        import numpy as np

        from pythontk.math_utils._math_utils import MathUtils

        meshes = {}
        for name, (points, triangles) in (("source", source), ("reduced", reduced)):
            rows = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
            if not len(points) or not len(rows):
                return None
            meshes[name] = (np.asarray(points, dtype=float).reshape(len(points), -1)[:, :3], rows)
        (points0, rows0), (points1, rows1) = meshes["source"], meshes["reduced"]

        def search(points, surface, without=None):
            if nearest is not None:
                distances, hits = nearest(points, surface, without)
                return np.asarray(distances, dtype=float), np.asarray(hits, dtype=np.int64)
            vertices, rows = meshes[surface]
            if without is None:
                return MathUtils.nearest_triangles(points, vertices, rows)
            kept = np.setdiff1d(np.arange(len(rows)), without)
            distances, hits = MathUtils.nearest_triangles(points, vertices, rows[kept])
            return distances, np.where(hits >= 0, kept[hits], -1)

        def shells(points, rows):
            """Each triangle's shell, numbered 0 up."""
            labels = np.asarray(MathUtils.connected_components(len(points), rows))[rows[:, 0]]
            return np.unique(labels, return_inverse=True)[1].reshape(-1)

        def spread(points, rows, labels):
            """Points by area and the middles of some triangles of every
            label, with the triangle each lies on."""
            by_area, drawn = MathUtils.sample_triangles(points, rows, samples, faces=True)
            order = np.argsort(labels, kind="stable")
            ranked = np.arange(len(order)) - np.searchsorted(labels[order], labels[order], side="left")
            # Evenly through each label's triangles, not its first few: those
            # sit at one end of a part, and the other end is where it broke.
            steps = ranked * cls.PART_SAMPLES // np.bincount(labels)[labels[order]]
            cover = order[np.r_[True, (steps[1:] != steps[:-1]) | (ranked[1:] == 0)]]
            return np.concatenate([by_area, points[rows[cover]].mean(axis=1)]), np.concatenate([drawn, cover])

        part0 = shells(points0, rows0)
        parts = int(part0.max()) + 1
        if parts < 2 or parts * 4 > len(rows0):
            return None
        shell1 = shells(points1, rows1)
        low, high = np.full((parts, 3), np.inf), np.full((parts, 3), -np.inf)
        corners = points0[rows0.reshape(-1)]
        np.minimum.at(low, np.repeat(part0, 3), corners)
        np.maximum.at(high, np.repeat(part0, 3), corners)
        size = np.linalg.norm(high - low, axis=1)
        diagonal = float(np.linalg.norm(high.max(axis=0) - low.min(axis=0)))

        spread0, face0 = spread(points0, rows0, part0)
        spread1, face1 = spread(points1, rows1, shell1)
        # Each way: the reduction's points from the source, the source's from the reduction, and
        # the triangle each stands nearest. A shell of the reduction is the part
        # most of its own points lie nearest. (the source's points are no witness:
        # those of a part that is gone stand nearest the panel it sat on,
        # and would name that panel the part's remains.)
        back, hit = search(spread1, "source")
        forward, near = search(spread0, "reduced")
        pairs, tally = np.unique(shell1[face1] * parts + part0[hit], return_counts=True)
        order = np.lexsort((tally, pairs // parts))
        of_shell = (pairs // parts)[order]
        last = np.flatnonzero(np.r_[of_shell[1:] != of_shell[:-1], True])
        owner = np.zeros(int(shell1.max()) + 1, dtype=np.int64)
        owner[of_shell[last]] = (pairs % parts)[order][last]
        part1 = owner[shell1]
        left = np.bincount(part1, minlength=parts) > 0

        def own(distances, points, of_point, nearest_part, vertices, rows, of_row):
            """*distances* with each point that stands nearest ANOTHER part
            measured again, to the triangles of its own."""
            distances = distances.copy()
            strangers = of_point != nearest_part
            for part in np.unique(of_point[strangers]):
                mine = np.flatnonzero(strangers & (of_point == part))
                theirs = rows[of_row == part]
                if len(theirs) and len(mine) * len(theirs) <= cls.PART_PAIRS:
                    distances[mine] = MathUtils.nearest_triangles(points[mine], vertices, theirs)[0]
            return distances

        stray = np.zeros(parts)
        np.maximum.at(stray, part0[face0], own(forward, spread0, part0[face0], part1[near], points1, rows1, part1))
        np.maximum.at(stray, part1[face1], own(back, spread1, part1[face1], part0[hit], points0, rows0, part0))
        share = np.where(size > 0, 100.0 * stray / np.where(size > 0, size, 1.0), 0.0)
        return SimpleNamespace(
            points0=points0, rows0=rows0, points1=points1, rows1=rows1, search=search, parts=parts,
            part0=part0, part1=part1, low=low, high=high, size=size, diagonal=diagonal,
            spread0=spread0, face0=face0, near=near, left=left, stray=stray, share=share,
        )  # fmt: skip

    @classmethod
    def broken_parts(
        cls,
        source: Tuple[Any, Any],
        reduced: Tuple[Any, Any],
        nearest: Optional[Callable[[Any, str, Optional[Sequence[int]]], Tuple[Any, Any]]] = None,
        *,
        deviation: Optional[float] = None,
        part_deviation: float = PART_LIMIT,
        samples: int = DEVIATION_SAMPLES,
    ) -> Tuple[List[int], int]:
        """The triangles of *reduced* to remove: those of the small parts that
        no longer hold their own shape.

        A part is a shell of the source of its own (a wiper, a bolt, a panel of a
        combined mesh). A reduction's whole surface can stay within its max
        deviation while a small part of it is left as a sliver: that is
        little of the mesh's size and most of the part's. So each part is
        read against its OWN size (:meth:`_read_parts`), and one that strays
        past *part_deviation* is broken. A broken part is left out only
        where that reads better than what is left of it: with it gone, its
        own surface may stand no further than :attr:`PART_LOSS` times as far
        as its remains stray (a sliver or a spike goes; a block set a little
        aside stays, whatever the reduction's own limit allows). No part over
        :attr:`PART_SIZE` percent of the mesh's size is left out
        (:meth:`strained_parts` holds those). A broken part also stays where
        another part's surface would stand past the reduction's limit
        (*deviation*) without it, or where its remains still close an
        opening of another part (a lamp in its socket, a cap on a tube: most
        of an open border of a part that stays lies within *part_deviation*
        of its form and of what is left of it). One part always stays.

        Parameters:
            source: ``(points, triangles)``: the mesh the reduction was made from.
            reduced: ``(points, triangles)``: its reduction, in the same space.
            nearest: ``nearest(points, surface, without)``: how far each
                point is from ``"source"`` or ``"reduced"``, and the triangle of
                it each is nearest, as ``(distances, triangles)``;
                *without* names reduction triangles to leave out (a trial, of
                which only the distances are read). A host's accelerated
                search; every triangle is tried when
                ``None`` (``MathUtils.nearest_triangles``: exact, and slow
                on a dense mesh).
            deviation: The reduction's max deviation, in percent of the source's size
                (:meth:`deviation`): how far another part's surface may
                stand once a part is left out. ``None`` when the reduction is
                held to none (the default limit is used).
            part_deviation: How far a part may stray, in percent of its own
                size.
            samples: Points spread over each surface, besides
                :attr:`PART_SAMPLES` triangles of every part.

        Returns:
            ``(the reduction's triangles to remove, how many parts they are)``;
            none for a mesh of one part, or one cut into loose faces (under
            four triangles a part: no part to judge).
        """
        import numpy as np

        from pythontk.math_utils._math_utils import MathUtils

        none: Tuple[List[int], int] = ([], 0)
        read = cls._read_parts(source, reduced, nearest, samples)
        if read is None:
            return none
        points0, rows0, points1, rows1, search = read.points0, read.rows0, read.points1, read.rows1, read.search
        part0, part1, low, high, size, diagonal = read.part0, read.part1, read.low, read.high, read.size, read.diagonal
        spread0, face0, near, left, stray, share = read.spread0, read.face0, read.near, read.left, read.stray, read.share
        broken = left & (share > float(part_deviation)) & (size <= cls.PART_SIZE * diagonal / 100.0)

        def closing() -> List[int]:
            """The broken parts whose remains still close another part's
            opening: left out, the opening shows, which a coarse part in it
            does not."""
            edges = np.sort(rows1[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
            _edge, first, uses = np.unique(
                edges[:, 0] * len(points1) + edges[:, 1], return_index=True, return_counts=True
            )
            first = first[uses == 1]  # an open border: an edge one triangle uses
            first = first[~broken[part1[first // 3]]]  # of a part that stays
            if not len(first):
                return []
            border, of_border = edges[first], part1[first // 3]
            loop = np.unique(
                np.asarray(MathUtils.connected_components(len(points1), border))[border[:, 0]], return_inverse=True
            )[1].reshape(-1)
            length, middle = np.bincount(loop), points1[border].mean(axis=1)
            found = []
            for part in np.flatnonzero(broken):
                within = float(part_deviation) * size[part] / 100.0
                close = (of_border != part) & (
                    (middle >= low[part] - within) & (middle <= high[part] + within)
                ).all(axis=1)
                form, remains = rows0[part0 == part], rows1[part1 == part]
                if not close.any() or int(close.sum()) * len(form) > cls.PART_PAIRS:
                    continue
                closed = (MathUtils.nearest_triangles(middle[close], points0, form)[0] <= within) & (
                    MathUtils.nearest_triangles(middle[close], points1, remains)[0] <= within
                )
                if (np.bincount(loop[close], weights=closed, minlength=len(length)) * 2 > length).any():
                    found.append(int(part))
            return found

        broken[closing()] = False
        if broken[left].all():  # one part always stays: the one that kept most of its shape
            standing = np.flatnonzero(left)
            broken[standing[np.argmin(share[standing])]] = False
        # A trial without them: only the source's points that stood nearest a
        # removed triangle can stand further now. A removed part's own
        # points may stand as far as PART_LOSS times what was left of the
        # part strayed, and no further: the reduction's limit is no leave to
        # lose a part whose remains read better than its absence (measured
        # on a production assembly: with that leave a first reduction lost the
        # corner blocks of a cab's windows, 3 units across and a third of a
        # unit off, and showed the notches). Another part's points may
        # stand as far as the reduction's limit (the default one where none is
        # stated: they must keep their surface), and those of a part the
        # reduction kept nothing of as far as that or PART_LOSS times what the
        # part they leaned on strayed (that part is lost already: a
        # neighbor's sliver does not stand for it). Where one stands
        # further, the part it leaned on is put back and the rest tried
        # again; a reduction still past it after a few rounds is left as it is.
        reach = float(cls.SHAPE_LIMIT if deviation is None else deviation) * diagonal / 100.0
        for _round in range(4):
            if not broken.any():
                return none
            gone = np.flatnonzero(broken[part1])
            moved = np.flatnonzero(broken[part1[near]])
            if not len(moved):
                break
            mine, leaned = part0[face0[moved]], part1[near[moved]]
            others = np.maximum(reach, cls.PART_LOSS * np.where(left[mine], 0.0, stray[leaned]))
            allowed = np.where(broken[mine], cls.PART_LOSS * stray[mine], others)
            over = moved[search(spread0[moved], "reduced", gone)[0] > allowed]
            if not len(over):
                break
            broken[np.unique(part1[near[over]])] = False
        else:
            return none
        return np.flatnonzero(broken[part1]).tolist(), int(broken.sum())

    @classmethod
    def strained_parts(
        cls,
        source: Tuple[Any, Any],
        reduced: Tuple[Any, Any],
        nearest: Optional[Callable[[Any, str, Optional[Sequence[int]]], Tuple[Any, Any]]] = None,
        *,
        deviation: Optional[float],
        samples: int = DEVIATION_SAMPLES,
    ) -> List[Tuple[List[int], List[int]]]:
        """The large parts of *reduced* that stray past its max deviation of
        their OWN size: each for a host to make again on its own
        (:meth:`lightest`), in place of what the reduction kept of it.

        A reduction weighs a whole mesh at once, and a reduction's max deviation
        is read of the whole mesh (:meth:`deviation`): a part of few
        triangles can lose its outline for the count a hundred bolts kept,
        and the surface of another part close behind it vouches for the
        points it lost. So each part over :attr:`PART_SIZE` percent of the
        mesh's size is held to the same limit against its own form
        (:meth:`_read_parts`); a smaller one is :meth:`broken_parts`'.
        Measured on a production assembly's reduction of 1,000 triangles: its
        cab had lost its window frames, 9 percent of the mesh from where
        they stood, and the reduction read 3.

        Parameters:
            source: ``(points, triangles)``: the mesh the reduction was made from.
            reduced: ``(points, triangles)``: its reduction, in the same space.
            nearest: A host's search, as :meth:`broken_parts` takes it (no
                trial is asked: *without* is always ``None``).
            deviation: The reduction's max deviation, here a percent of each
                PART's size. ``None``: the reduction is held to none, and no
                part is named.
            samples: Points spread over each surface, besides
                :attr:`PART_SAMPLES` triangles of every part.

        Returns:
            Each part as ``(its triangles in lod0, the reduction's triangles
            left of it)``, in the source's order; the second is empty for a part
            the reduction kept nothing of. None for a mesh of one part (the
            reduction's own limit is that part's).
        """
        import numpy as np

        if deviation is None:
            return []
        read = cls._read_parts(source, reduced, nearest, samples)
        if read is None:
            return []
        strained = (read.size > cls.PART_SIZE * read.diagonal / 100.0) & (read.share > float(deviation))
        found = [
            (np.flatnonzero(read.part0 == part).tolist(), np.flatnonzero(read.part1 == part).tolist())
            for part in np.flatnonzero(strained)
        ]
        return sorted(found, key=lambda pair: pair[0][0])

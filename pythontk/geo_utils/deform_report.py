# !/usr/bin/python
# coding=utf-8
"""What a :class:`~pythontk.geo_utils.deform_check.DeformCheck` may find, the limits it is held to,
and how it is told."""

import math
from typing import Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

from pythontk.core_utils.operation_catalog.outcome import Issue


class DeformLimits(NamedTuple):
    """The most of each fault a changed mesh may have and still deform as the original does.

    ``None`` leaves a fault unread; ``math.inf`` reads it and lets any amount pass. What a count lets
    through is told all the same (:attr:`DeformReport.allowed`), and the report's first line says how far
    off the worst vertex is.
    """

    #: How far a vertex may go from where the original's surface takes its place, in percent of the
    #: original's size (its box's diagonal): in a pose given, or with any one influence turned. Right
    #: results stay under 0.05, and four influences in place of seven pass 0.15. A mesh made larger needs
    #: about as much more as it stands off, where it bends.
    stray: Optional[float] = 0.1
    #: The same for a vertex that stands between the original's (a reduction, a smoothing), its weights
    #: mixed anew. Nearly all right ones stay under 0.5. A vertex that went over to another influence may
    #: too where that turns something small: an eyelid's, held by the eye. 0.3 shows it, and a few right ones.
    between: Optional[float] = 0.5
    #: How many vertices may be past those two, in percent of the vertices compared: 0.1 is one in a
    #: thousand.
    most: Optional[float] = 0.0
    #: How far off a vertex may stand in the first pose already, in percent of the size. Unread by
    #: default: a reduction moves the surface, and ``ShapeCheck`` measures that.
    apart: Optional[float] = None
    #: Influences that hold the original there and are not in the changed mesh's skin; and those in it by
    #: another name.
    lost: Optional[float] = 0
    renamed: Optional[float] = 0
    #: Vertices blended by another method, linear for dual quaternion, where several influences hold them.
    method: Optional[float] = 0
    #: Vertices no influence holds, and those whose weights do not add up to 1 (:attr:`sums`), where the
    #: original's do.
    unweighted: Optional[float] = 0
    uneven: Optional[float] = 0
    #: Vertices standing where the original has nothing (:attr:`reach`), so nothing says how they should
    #: go: a part added.
    new: Optional[float] = 0
    #: The most influences a vertex may have: 4 for most engines.
    influences: Optional[int] = None
    #: How far each influence is turned, in degrees. ``None`` turns none: the poses alone say how it goes.
    degrees: Optional[float] = 60.0
    #: How far from 1 a vertex's weights may add up.
    sums: Optional[float] = 0.01
    #: How far from the original's surface a vertex is still held to it, in percent of the size. ``None`` holds
    #: all to it, and compares a copy set aside with its influences as if it stood on the original.
    reach: Optional[float] = 2.0


class DeformStray(NamedTuple):
    """The vertex farthest from where the original's surface took its place, over the poses."""

    #: In percent of the original's size.
    percent: float
    pose: str
    vertex: int
    #: The vertices past the limit, and the poses they are in.
    vertices: List[int]
    poses: List[str]


class DeformTurn(NamedTuple):
    """The vertices one influence no longer holds as it did."""

    #: The influence that lost the most of them, or gained it where none lost; empty where the weights are
    #: the original's.
    influence: str
    #: The one whose turn shows it most, how far off the worst vertex then is, in percent, and which it is.
    turned: str
    percent: float
    vertex: int
    #: What the influence held of that vertex, and holds; and the one that took the most of the rest.
    was: float
    now: float
    gained: str
    #: How far off the place is that *turned* turns about, in percent.
    pivot: float
    vertices: List[int]


class DeformReport(NamedTuple):
    """What :meth:`DeformCheck.compare` read. ``str()`` of it is a few lines to print."""

    limits: DeformLimits
    #: The original's size: its box's diagonal, which every percent is of.
    size: float
    #: How the two were matched: by ``"number"``; by ``"place"``, all of it or the parts whose numbers are
    #: another's; or ``""`` where neither could be: it stands elsewhere.
    matched: str
    #: Vertices compared, and those standing where the original has nothing.
    judged: int
    new: List[int]
    #: How far apart the two stand in the first pose at the farthest, in percent, and that vertex.
    apart: Tuple[float, int]
    #: Whether it went there as one with its influences. Then it is compared as if it had not.
    aside: bool
    #: What the poses show; ``None`` where nothing was compared.
    stray: Optional[DeformStray]
    #: What the weights show, the farthest first; and the worst any turn leaves a vertex, past the limit or
    #: not, in percent: ``None`` without two skins.
    turns: List[DeformTurn]
    turned: Optional[float]
    #: Every vertex past ``stray`` or ``between``, in a pose or a turn.
    past: List[int]
    #: Vertices held by no influence, and by weights that do not add up to 1, where the original's are not so.
    unweighted: List[int]
    uneven: List[int]
    #: Vertices with more influences than the limit, and the most weight one loses when the least are cut.
    crowded: List[int]
    cut: float
    #: Influences gone, each with how many of the vertices compared it held; and those with another name.
    lost: Dict[str, int]
    renamed: Dict[str, str]
    #: Vertices blended by another method; and the one the most so, how much of it dual quaternions
    #: blended, and how much they do.
    blended: List[int]
    blends: Tuple[int, float, float]
    #: Whether a skin holds the changed mesh.
    bound: bool
    #: Whether any pose moves the original or the changed mesh.
    moves: bool
    #: Vertices whose place, or what holds them, is no finite number: they fail any limits.
    broken: List[int]

    #: The influences told each by its own issue; the rest share one.
    SHOWN = 5

    @property
    def ok(self) -> bool:
        """Whether nothing passes its limit."""
        return not self.issues

    @property
    def issues(self) -> List[Issue]:
        """Each fault past its limit. Its code is one of ``deform.broken``, ``deform.unmatched`` and
        ``deform.unread``, which fail any limits, ``deform.weights``, ``deform.method``,
        ``deform.strayed``, ``deform.apart``, ``deform.unbound``, ``deform.lost``, ``deform.renamed``,
        ``deform.unweighted``, ``deform.uneven``, ``deform.new``, ``deform.influences``."""
        return [issue for passes, issue in self._found() if not passes]

    @property
    def allowed(self) -> List[Issue]:
        """Each fault the limits let through, told alike."""
        return [issue for passes, issue in self._found() if passes]

    def _found(self) -> Iterator[Tuple[bool, Issue]]:
        """Each fault, and whether its limit lets it pass."""
        limits = self.limits

        def told(code: str, message: str, where: Optional[str] = None, passes: bool = False) -> Tuple[bool, Issue]:
            return passes, Issue(code=f"deform.{code}", message=message, location=where or None)

        if self.broken:
            yield told("broken", f"{self._vertices(self.broken)} with a place, a weight or a pivot that is no number.")
        if not self.matched:
            yield told("unmatched", self._unmatched())
            return
        if self.turned is None and not self.moves and not (self.lost and limits.lost is not None):
            why = "no influence is turned" if limits.degrees is None else "there are not two skins to read"
            yield told("unread", f"No pose moves it and {why}: nothing says how it deforms.")
        few = limits.most is not None and 100 * len(self.past) <= limits.most * self.judged
        if limits.most is not None:
            yield from (told(*one, passes=few) for one in self._weights())
        if self.blended and limits.method is not None:
            was, now = (self._blend(much) for much in self.blends[1:])
            said = f"{self._vertices(self.blended)} blended by another method (vertex {self.blends[0]}: {now}, "
            yield told("method", f"{said}where its place was {was}).", passes=len(self.blended) <= limits.method)
        if self.stray and self.stray.vertices and limits.most is not None:
            yield told("strayed", self._strayed(self.stray), self.stray.pose, few)
        if limits.apart is not None and self.apart[0] > limits.apart:
            said = f"It stands up to {self.apart[0]:.3g}% of the size off in the first pose (vertex {self.apart[1]})"
            yield told("apart", f"{said}; the limit is {limits.apart:g}%.")
        if limits.lost is not None and self.lost:
            few = len(self.lost) <= limits.lost
            if not self.bound:
                said = f"No skin holds its vertices; {len(self.lost)} influences held the original there."
                yield told("unbound", said, passes=few)
            else:
                for name, count in self.lost.items():
                    yield told("lost", f"It is not in the skin; it held {self._vertices(count)}.", name, few)
        if limits.renamed is not None:
            for name, now in self.renamed.items():
                yield told("renamed", f"It is called {now} now.", name, len(self.renamed) <= limits.renamed)
        for code, rows, limit, what in (
            ("unweighted", self.unweighted, limits.unweighted, "held by no influence, where the original was."),
            ("uneven", self.uneven, limits.uneven, "whose weights do not add up to 1, where the original's did."),
        ):
            if limit is not None and rows:
                yield told(code, f"{self._vertices(rows)} {what}", passes=len(rows) <= limit)
        if limits.new is not None and self.new:
            said = f"{self._vertices(self.new)} of {len(self.new) + self.judged:,} where the original has nothing"
            yield told("new", f"{said}: not judged.", passes=len(self.new) <= limits.new)
        if self.crowded:
            said = f"{self._vertices(self.crowded)} with more than {limits.influences} influences"
            yield told("influences", f"{said}: cut to that, one loses {self.cut:.2g} of its weight.")

    def _unmatched(self) -> str:
        far = f"up to {self.apart[0]:.3g}% of the size off"
        if self.aside:
            far += " in the first pose, its influences with it"
            return f"It stands {far}: put it back, or compare it where it is, with `reach=None`."
        far = f" ({far})" if self.apart[0] else ""
        return f"None of it stands where the original does in the first pose{far}: nothing to compare."

    @staticmethod
    def _blend(much: float) -> str:
        return {0.0: "linear", 1.0: "dual quaternion"}.get(round(much, 2), f"{much:.0%} dual quaternion")

    @staticmethod
    def _vertices(rows) -> str:
        count = rows if isinstance(rows, int) else len(rows)
        return f"{count:,} {'vertex' if count == 1 else 'vertices'}"

    def _weights(self) -> Iterator[Tuple[str, str, str]]:
        """What the weights show: ``(code, message, influence)``, one to an influence."""
        for t in self.turns[: self.SHOWN]:
            if t.influence:
                how = f"{t.influence} holds {t.now:.2g} of it, where it held {t.was:.2g}"
                how += f"; {t.gained} took the most" if t.gained not in ("", t.influence) else ""
            elif 2 * t.pivot > t.percent:
                how = f"its weights are the original's, but {t.turned} turns about a place {t.pivot:.3g}% off"
            else:
                how = "its weights are the original's, but it was bound in another pose or from another shape"
            off = f"up to {t.percent:.3g}% of the size off with {t.turned} turned {self.limits.degrees:g} degrees"
            yield "weights", f"{self._vertices(t.vertices)}, {off} (vertex {t.vertex}: {how}).", t.influence or t.turned
        rest = self.turns[self.SHOWN :]
        if rest:
            many = f"{len(rest)} more influence{'s' * (len(rest) > 1)}"
            count = sum(len(t.vertices) for t in rest)
            yield "weights", f"{self._vertices(count)}, up to {rest[0].percent:.3g}% of the size off.", many

    def _strayed(self, s: DeformStray) -> str:
        said = f"{self._vertices(s.vertices)}, up to {s.percent:.3g}% of the size off (vertex {s.vertex}), "
        said += "in the one pose given." if len(s.poses) == 1 and not self.moves else f"in {len(s.poses)} of the poses."
        if self.turns or self.turned is None or self.blended:
            return said
        return said + " Its weights are the original's, so something else moves it: another deformer, a shape."

    def __str__(self) -> str:
        issues, allowed = self.issues, self.allowed
        read = [f"matched by {self.matched}, {self._vertices(self.judged)}" if self.matched else "not matched"]
        # As one with its influences; or by number only, and so far off these may be another part's.
        reach = DeformLimits().reach if self.limits.reach is None else self.limits.reach
        if self.matched and (self.aside or self.apart[0] > reach):
            read.append(f"up to {self.apart[0]:.3g}% from where it stood")
        if self.stray is not None and self.moves:
            read.append(f"{self.stray.percent:.3g}% off in the poses")
        if self.turned is not None and math.isfinite(self.turned):
            read.append(f"{self.turned:.3g}% with an influence turned")
        verdict = f"{len(issues)} fault{'s' * (len(issues) > 1)}" if issues else "ok"
        lines = [f"deform: {', '.join(read)}: {verdict}", *self._lines(issues)]
        return "\n".join(lines + ["  let through by the limits:"] * bool(allowed) + self._lines(allowed))

    @staticmethod
    def _lines(issues: Sequence[Issue]) -> List[str]:
        return [f"  {i.code:18} {i.location + ': ' if i.location else ''}{i.message}" for i in issues]

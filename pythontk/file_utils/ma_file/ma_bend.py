# !/usr/bin/python
# coding=utf-8
"""How Maya's rotate plane and single chain solvers bend a chain of joints, with no Maya."""

import math
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from pythontk.file_utils.ma_file.ma_math import MaMatrix


class MaBend:
    """The angles of every joint of a chain by how far it spans, from those its joints prefer and
    before it is swung to its goal (measured in Maya 2025, over two joints to six whose axes stand
    any way to the bend).

    Maya takes the chain's end toward a place by a minimizer (:meth:`_search`) of how far that
    stands, squared, over a length (*scale*). Where the chain is to fold the place is its own
    start, and it goes along that search's own lines until it spans what it should. Where it is to
    extend the place lies past its end (:attr:`BEYOND`), the first joint turns in the search too,
    and it goes along the one straight line to where that ends.
    """

    #: How far apart two angles are read to tell a slope (radians): far past the turn so small that it is
    #: none (``MaMatrix.spun``); and how far each step along a line goes to look for its bottom.
    APART, STEP = 1e-4, math.radians(5.0)
    #: The least slope a search goes down, the most lines it goes by, and the least share of its
    #: slope one that meets a limit goes on by.
    FLAT, LINES, LEFT = 1e-6, 60, 0.01
    #: How far off the place a chain extends toward stands, of its whole length; and how near,
    #: of that, two spans are one.
    BEYOND, NEAR = 1.5, 1e-13
    #: The spans, shares of its length, at which a chain is asked how far it bends off its hinge (:meth:`leans`).
    SPANS = (0.99, 0.7, 0.4, 0.2, 0.01)
    #: The least and the most of an angle, None where that side has none (``MaEval.limits``).
    Sides = Optional[Tuple[Optional[float], Optional[float]]]
    #: Where a line of the search starts, its way, how far it goes, and what the chain spans there.
    Line = Tuple[List[float], List[float], float, float]

    def __init__(self, bones: Callable[[Sequence[float]], List[List[float]]], rest: Sequence[float], limits: Sequence[Sides] = (), scale: float = 1.0):
        """
        Parameters:
            bones: ``bones(angles)``: each bone, from joint to joint, at the angles of every joint.
            rest: The angles the joints prefer.
            limits: The least and the most of each angle; one value holds it still.
            scale: How many times the longest bone the length is the search goes by (``MaIk.scale``).
        """
        self._bones, ends = bones, (-math.inf, math.inf)
        self._sides = [tuple(end if side is None else side for side, end in zip(sides or (None, None), ends)) for sides in limits or [None] * len(rest)]
        self.rest = [min(max(angle, least), most) for angle, (least, most) in zip(rest, self._sides)]
        lengths = [self._long(way) for way in bones(self.rest)]
        self.length, self.longest = sum(lengths), max(lengths)
        self._size, self._bends = (scale * self.longest or 1.0) ** -2, len(lengths) > 1
        self._lines: Dict[Tuple[float, ...], Tuple[List[MaBend.Line], Iterator[MaBend.Line]]] = {}

    def reached(self, far: float) -> List[float]:
        """The angles at which the chain spans *far*, or as near as it comes."""
        if not self._bends:
            return self.rest
        now = self._span(self.rest)
        if 0.0 < now < far:
            end = self.rest
            for at, way, by, _far in self._toward([v * self.BEYOND * self.length / now for v in self._tip(self.rest)]):
                end = self._along(at, way)(by)
            line = self._along(self.rest, [0.0] * 3 + [b - a for a, b in zip(self.rest[3:], end[3:])])
            return line(self._met(line, far, 1.0))
        end = self.rest
        for at, way, by, short in self._toward((0.0, 0.0, 0.0)):
            line = self._along(at, way)
            if short <= far:
                return line(self._met(line, far, by))
            end = line(by)
        return end

    def corners(self) -> Iterator[float]:
        """How far the chain spans wherever it turns to another line as it folds, farthest first:
        between two of these, and from the farthest out, each angle goes smoothly."""
        return (far for *_line, far in self._toward((0.0, 0.0, 0.0)))

    def leans(self, carried: Callable[[Sequence[float]], Sequence[float]]) -> float:
        """How far (radians) the one hinge it rests by is turned off itself, the most, as the chain bends
        here: a solver that goes by a hinge keeps it whatever axes its joints have, and Maya goes
        along a line in their angles, which leaves it where it is no axis of theirs. *carried*: the
        way that hinge points as the last bone takes it along, with the joints at some angles."""
        rests = carried(self.rest)
        return max(math.dist(rests, carried(self.reached(share * self.length))) for share in self.SPANS)

    # ------------------------------------------------------------- the pieces
    @staticmethod
    def _long(way: Sequence[float]) -> float:
        return math.sqrt(MaMatrix.dot(way, way))

    @staticmethod
    def _along(start: Sequence[float], way: Sequence[float]) -> Callable[[float], List[float]]:
        return lambda by: [a + w * by for a, w in zip(start, way)]

    def _tip(self, angles: Sequence[float]) -> List[float]:
        return [sum(v) for v in zip(*self._bones(angles))]

    def _span(self, angles: Sequence[float]) -> float:
        return self._long(self._tip(angles))

    def _met(self, line: Callable[[float], List[float]], far: float, by: float) -> float:
        """Where on *line* the chain comes to span *far*, *by* where it does not before that: by
        false position, an end that stays counted half as far off (Illinois)."""
        ends = [[0.0, self._span(line(0.0)) - far], [by, self._span(line(by)) - far]]
        at, last = by, None
        if ends[0][1] * ends[1][1] > 0.0:
            return at
        for _ in range(self.LINES):
            (low, short), (high, over) = ends
            if short == over:
                break
            at = (low * over - high * short) / (over - short)
            now = self._span(line(at)) - far
            if abs(now) <= self.NEAR * self.length:
                break
            side = int(now * over > 0.0)
            ends[side] = [at, now]
            if side == last:
                ends[1 - side][1] /= 2.0
            last = side
        return at

    @staticmethod
    def until(length: Callable[[float], float], far: float, low: float, high: float, halves: int = 48) -> float:
        """Where between *low* and *high* what *length* tells, which falls from the one to
        the other, is *far*."""
        for _ in range(halves):
            middle = (low + high) / 2
            low, high = (middle, high) if length(middle) > far else (low, middle)
        return (low + high) / 2

    @classmethod
    def slope(cls, tell: Callable[[Sequence[float]], float], at: Sequence[float]) -> List[float]:
        """How what *tell* says of some angles rises with each of them, at *at*."""
        out = []
        for index in range(len(at)):
            ends = []
            for step in (cls.APART, -cls.APART):
                near = list(at)
                near[index] += step
                ends.append(tell(near))
            out.append((ends[0] - ends[1]) / (2 * cls.APART))
        return out

    def _toward(self, place: Sequence[float]) -> Iterator[Line]:
        """The search's own lines for the chain's end to come to *place*, each worked out once."""

        def off(angles: Sequence[float]) -> float:
            return self._size * sum((a - b) ** 2 for a, b in zip(self._tip(angles), place))

        done, going = self._lines.setdefault(tuple(place), ([], self._search(off)))
        for at in range(self.LINES):
            if at == len(done):
                line = next(going, None)
                if line is None:
                    return
                done.append(line)
            yield done[at]

    def _search(self, tell: Callable[[Sequence[float]], float]) -> Iterator[Line]:
        """The straight lines by which Maya's solvers take what *tell* says of the angles down from
        rest to where nothing is left to fall. A quasi-Newton's (BFGS), each to the bottom of its
        line. An angle that meets a limit stops there, and the others go on the way they went; once
        they have about spent theirs, it may leave it again (Goldfarb)."""
        at, stopped, sides = list(self.rest), {}, self._sides
        count = range(len(at))
        learned = [[float(row == column) for column in count] for row in count]

        def stop(axis: int, side: int) -> None:
            stopped[axis] = side
            for other in count:
                learned[axis][other] = learned[other][axis] = 0.0

        slope = self.slope(tell, at)
        for axis, (least, most) in enumerate(sides):
            side = 1 if at[axis] >= most else -1 if at[axis] <= least else 0
            if side and (least >= most or side * slope[axis] <= 0.0):
                stop(axis, side)
        for _line in range(self.LINES):
            way = [-MaMatrix.dot(row, slope) for row in learned]
            back, axis = max(((side * slope[axis], axis) for axis, side in stopped.items() if sides[axis][0] < sides[axis][1]), default=(0.0, -1))
            if self._long(way) <= max(self.FLAT, back / 2.0):
                if back <= self.FLAT:
                    return
                del stopped[axis]
                learned[axis][axis] = 1.0
                continue
            steep = MaMatrix.dot(slope, way)
            while MaMatrix.dot(slope, way) < self.LEFT * steep:
                size = self._long(way)
                unit = [v / size for v in way]
                line, by, last = self._along(at, unit), 0.0, tell(at)
                most, axis = min(((sides[axis][int(v > 0.0)] - at[axis]) / v, axis) for axis, v in enumerate(unit) if v)
                while by < most:
                    now = tell(line(min(by + self.STEP, most)))
                    if now >= last:
                        break
                    by, last = min(by + self.STEP, most), now

                def falls(to: float) -> float:
                    return tell(line(to - self.APART)) - tell(line(to + self.APART))

                met = by == most and falls(most) > 0.0
                if not met:  # its bottom is a step before or a step past the lowest told
                    by = self.until(falls, 0.0, max(by - self.STEP, 0.0), min(by + self.STEP, most), 28)
                here, was = line(by), slope
                yield at, unit, by, self._span(here)
                if met:
                    here[axis] = sides[axis][int(unit[axis] > 0.0)]
                slope = self.slope(tell, here)
                if met:
                    stop(axis, 1 if unit[axis] > 0.0 else -1)
                    way[axis] = 0.0
                else:
                    move, turned = [b - a for a, b in zip(at, here)], [0.0 if axis in stopped else b - a for axis, (a, b) in enumerate(zip(was, slope))]
                    known, told = [MaMatrix.dot(row, turned) for row in learned], MaMatrix.dot(move, turned)
                    if told <= 0.0:
                        return
                    more = (1.0 + MaMatrix.dot(turned, known) / told) / told
                    learned = [[v + more * a * b - (a * q + p * b) / told for v, b, q in zip(row, move, known)] for row, a, p in zip(learned, move, known)]
                at = here
                if not met:
                    break

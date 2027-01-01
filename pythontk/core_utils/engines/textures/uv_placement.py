# !/usr/bin/python
# coding=utf-8
"""How a map lies on its UVs (:class:`UvPlacement`)."""

import math
from typing import Any, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple


class UvPlacement(NamedTuple):
    """Where an image is read: a surface's UV (0, 0 at the bottom left) is scaled, then
    turned about 0, 0, then moved; or, where :attr:`about` names a point, scaled, then
    moved, then turned about that point.

    An image that lies still lies alike told either way (:meth:`plain`). One that moves is
    told in the order that keeps its numbers apart: an image that spins in place holds its
    offset in the second and swings it in the first. An app may turn about the middle of
    the image alone (:meth:`centered`), or count V down (:meth:`from_gltf`).

    Example:
        >>> UvPlacement.from_centered(scale=(4, 2), offset=(0.25, 0.0)).stated()
        {'scale': [4.0, 2.0], 'offset': [0.25, 0.0]}
    """

    scale: Tuple[float, float] = (1.0, 1.0)
    rotation: float = 0.0  #: Degrees, counterclockwise.
    offset: Tuple[float, float] = (0.0, 0.0)
    uv_set: str = ""  #: Which of the surface's UV sets, by name; blank: the one an image reads by itself.
    about: Optional[Tuple[float, float]] = None  #: The point it is turned about once it is moved; none: 0, 0, before it is.

    #: The middle of the image.
    MIDDLE = (0.5, 0.5)

    @staticmethod
    def _turned(u: float, v: float, degrees: float) -> Tuple[float, float]:
        if not degrees:
            return u, v
        turn = math.radians(degrees)
        return u * math.cos(turn) - v * math.sin(turn), u * math.sin(turn) + v * math.cos(turn)

    # ------------------------------------------------------------------ a hand-off's
    def stated(self) -> Optional[Dict[str, Any]]:
        """It as a map of a ``MaterialReading`` states it (``uv``): what differs from the
        surface's own UVs, ``None`` where nothing does."""
        # To what a host's 32-bit number holds of each.
        tidy = lambda value, places=6: round(float(value), places) + 0.0  # noqa: E731
        found = {"scale": [tidy(v) for v in self.scale], "rotation": tidy(self.rotation, 4), "offset": [tidy(v) for v in self.offset], "set": self.uv_set}
        found["about"] = [tidy(v) for v in self.about] if self.about else None
        plain = {"scale": [1.0, 1.0], "rotation": 0.0, "offset": [0.0, 0.0], "set": "", "about": None}
        return {key: value for key, value in found.items() if value != plain[key]} or None

    @classmethod
    def of(cls, stated: Optional[Mapping[str, Any]]) -> "UvPlacement":
        """What a map states of its ``uv``; the surface's own UVs where it states nothing."""
        stated = stated or {}
        scale, offset, about = stated.get("scale") or (1.0, 1.0), stated.get("offset") or (0.0, 0.0), stated.get("about")
        return cls(tuple(scale), float(stated.get("rotation") or 0.0), tuple(offset), str(stated.get("set") or ""), tuple(about) if about else None)

    def at(self, u: float, v: float) -> Tuple[float, float]:
        """Where of the image the surface's *u*, *v* reads."""
        held = self.plain()
        u, v = self._turned(u * held.scale[0], v * held.scale[1], held.rotation)
        return u + held.offset[0], v + held.offset[1]

    # ------------------------------------------------------------------ the two orders
    @property
    def slants(self) -> bool:
        """Whether its turn is no right angle: moving it along one axis before the turn then
        moves it along both after."""
        return abs(math.remainder(self.rotation, 90.0)) > 1e-6

    @property
    def fills(self) -> bool:
        """Whether the image ends where the square of the surface's UVs does, 0 to 1 each way:
        as it is, or flipped, or turned by right angles, in place.

        Example:
            >>> UvPlacement(scale=(-1.0, 1.0), offset=(1.0, 0.0)).fills, UvPlacement(scale=(2.0, 1.0)).fills
            (True, False)
        """
        square = {(u, v) for u in (0.0, 1.0) for v in (0.0, 1.0)}
        return {tuple(round(part, 5) + 0.0 for part in self.at(*corner)) for corner in square} == square

    def plain(self) -> "UvPlacement":
        """The one that lies alike and names no point: turned about 0, 0, then moved."""
        if self.about is None:
            return self
        (x, y), (u, v) = self.about, self.offset
        u, v = self._turned(u - x, v - y, self.rotation)
        return self._replace(offset=(u + x, v + y), about=None)

    def turned_about(self, point: Sequence[float]) -> "UvPlacement":
        """The one that lies alike, moved first, then turned about *point*."""
        x, y = map(float, point)
        if self.about == (x, y):
            return self
        plain = self.plain()
        u, v = self._turned(plain.offset[0] - x, plain.offset[1] - y, -plain.rotation)
        return plain._replace(offset=(u + x, v + y), about=(x, y))

    @classmethod
    def from_centered(cls, scale: Sequence[float] = (1.0, 1.0), offset: Sequence[float] = (0.0, 0.0), rotation: float = 0.0) -> "UvPlacement":
        """Of one that scales, then moves, then turns about the middle of the image, told
        plain (:meth:`plain`)."""
        return cls((float(scale[0]), float(scale[1])), float(rotation), (float(offset[0]), float(offset[1])), about=cls.MIDDLE).plain()

    def centered(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        """The ``(scale, offset, rotation)`` that does the same turned last, about the middle."""
        held = self.turned_about(self.MIDDLE)
        return held.scale, held.offset, held.rotation

    # ------------------------------------------------------------------ one picture in a frame
    @staticmethod
    def _across(sizes: Sequence[float], degrees: float) -> Tuple[float, float]:
        """*sizes*, one along each axis, each along the axis a turn by right angles lays it on."""
        return (sizes[1], sizes[0]) if round(degrees / 90.0) % 2 else (sizes[0], sizes[1])

    def framed(self) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float, "UvPlacement"]]:
        """``(coverage, translate, rotation, how the image lies inside)``: the frame of the UVs
        that one picture of the image fills, as an app that places it by its frame holds one: the
        UVs are turned about the middle of their square, then moved back by *translate*, then
        divided by *coverage*; the image fills it, flipped in place where its scale is negative.
        ``None`` where the picture is no such frame: its scale is 0, or uneven under a slanted
        turn, which shears it. :meth:`within` is the way back.

        Example:
            >>> UvPlacement(scale=(2.0, 2.0), offset=(-0.5, 0.0)).framed()[:3]
            ((0.5, 0.5), (0.25, 0.0), 0.0)
        """
        held = self.plain()
        flips, sizes = [-1.0 if v < 0.0 else 1.0 for v in held.scale], [abs(v) for v in held.scale]
        if min(sizes) <= 1e-6 or held.slants and not math.isclose(*sizes, rel_tol=1e-5):
            return None
        turn = held.rotation * flips[0] * flips[1]
        coverage = tuple(1.0 / size for size in self._across(sizes, turn))
        inside = UvPlacement((flips[0], flips[1]), 0.0, (float(flips[0] < 0.0), float(flips[1] < 0.0)))
        swings = self._turned(*self.MIDDLE, turn)
        rows = zip(self.MIDDLE, swings, coverage, flips, held.offset, inside.offset)
        return coverage, tuple(mid - swing - size * flip * (at - by) + 0.0 for mid, swing, size, flip, at, by in rows), turn + 0.0, inside

    def within(self, coverage: Sequence[float], translate: Sequence[float], rotation: float) -> Optional["UvPlacement"]:
        """How the image lies that lies so inside a frame (:meth:`framed`), on the surface's own
        UVs; ``None`` where no scale, turn and move say it: an uneven coverage under a slanted
        turn shears it.

        Example:
            >>> UvPlacement().within((0.5, 0.5), (0.25, 0.0), 0.0)
            UvPlacement(scale=(2.0, 2.0), rotation=0.0, offset=(-0.5, 0.0), uv_set='', about=None)
        """
        held, turned = self.plain(), UvPlacement(rotation=float(rotation))
        by = [scale / size for scale, size in zip(held.scale, coverage)]
        flips, sizes = [-1.0 if v < 0.0 else 1.0 for v in by], [abs(v) for v in by]
        if turned.slants and not math.isclose(*sizes, rel_tol=1e-5):
            return None
        corner = self._turned(-self.MIDDLE[0], -self.MIDDLE[1], turned.rotation)
        corner = [(at + mid - move) / size for at, mid, move, size in zip(corner, self.MIDDLE, translate, coverage)]
        scale = tuple(flip * size for flip, size in zip(flips, self._across(sizes, turned.rotation)))
        return held._replace(scale=scale, rotation=held.rotation + turned.rotation * flips[0] * flips[1], offset=held.at(*corner))

    def swung(self, offsets: Sequence[Sequence[float]]) -> Optional["UvPlacement"]:
        """This one, turned about the middle, told about the point the *offsets* it has at a
        turn of 0, 90 and 180 degrees swing it about: what an app that turns an image about
        its middle alone holds of one turned about another; ``None`` where they swing it
        about no one point.

        Example:
            >>> UvPlacement(rotation=30.0, about=UvPlacement.MIDDLE).swung([(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)])
            UvPlacement(scale=(1.0, 1.0), rotation=30.0, offset=(0.0, 0.0), uv_set='', about=None)
        """
        (u, v), quarter, half = offsets
        held, (x, y) = ((u + half[0]) / 2.0, (v + half[1]) / 2.0), ((u - half[0]) / 2.0, (v - half[1]) / 2.0)
        near = lambda one, two: all(abs(a - b) <= 1e-6 for a, b in zip(one, two))  # noqa: E731
        if not near(quarter, (held[0] + y, held[1] - x)):
            return None
        about, offset = (x + self.MIDDLE[0], y + self.MIDDLE[1]), (held[0] + x, held[1] + y)
        return self._replace(offset=offset, about=None if near(about, offset) else about)

    # ------------------------------------------------------------------ glTF's
    @classmethod
    def from_gltf(cls, transform: Optional[Mapping[str, Any]]) -> "UvPlacement":
        """Of a ``KHR_texture_transform``, whose V is counted from the top."""
        transform = transform or {}
        (u, v), scale = transform.get("offset") or (0.0, 0.0), transform.get("scale") or (1.0, 1.0)
        turn = float(transform.get("rotation") or 0.0)
        return cls(
            (float(scale[0]), float(scale[1])),
            math.degrees(turn),
            (u + scale[1] * math.sin(turn), 1.0 - scale[1] * math.cos(turn) - v),
        )

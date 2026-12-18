# !/usr/bin/python
# coding=utf-8
"""How a map lies on its UVs (:class:`UvPlacement`)."""

import math
from typing import Any, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple


class UvPlacement(NamedTuple):
    """Where an image is read: a surface's UV (0, 0 at the bottom left) is scaled, then
    turned about 0, 0, then moved.

    An app may say the same another way: turned last and about the middle of the image
    (:meth:`centered`), or with V counted down (:meth:`from_gltf`).

    Example:
        >>> UvPlacement.from_centered(scale=(4, 2), offset=(0.25, 0.0)).stated()
        {'scale': [4.0, 2.0], 'offset': [0.25, 0.0]}
    """

    scale: Tuple[float, float] = (1.0, 1.0)
    rotation: float = 0.0  #: Degrees, counterclockwise.
    offset: Tuple[float, float] = (0.0, 0.0)
    uv_set: str = ""  #: Which of the surface's UV sets, by name; blank: the one an image reads by itself.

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
        plain = {"scale": [1.0, 1.0], "rotation": 0.0, "offset": [0.0, 0.0], "set": ""}
        return {key: value for key, value in found.items() if value != plain[key]} or None

    @classmethod
    def of(cls, stated: Optional[Mapping[str, Any]]) -> "UvPlacement":
        """What a map states of its ``uv``; the surface's own UVs where it states nothing."""
        stated = stated or {}
        scale, offset = stated.get("scale") or (1.0, 1.0), stated.get("offset") or (0.0, 0.0)
        return cls(tuple(scale), float(stated.get("rotation") or 0.0), tuple(offset), str(stated.get("set") or ""))

    def at(self, u: float, v: float) -> Tuple[float, float]:
        """Where of the image the surface's *u*, *v* reads."""
        u, v = self._turned(u * self.scale[0], v * self.scale[1], self.rotation)
        return u + self.offset[0], v + self.offset[1]

    # ------------------------------------------------------------------ about the middle
    @classmethod
    def from_centered(cls, scale: Sequence[float] = (1.0, 1.0), offset: Sequence[float] = (0.0, 0.0), rotation: float = 0.0) -> "UvPlacement":
        """Of one that scales, then moves, then turns about the middle of the image (0.5, 0.5)."""
        u, v = cls._turned(offset[0] - 0.5, offset[1] - 0.5, rotation)
        return cls((float(scale[0]), float(scale[1])), float(rotation), (u + 0.5, v + 0.5))

    def centered(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        """The ``(scale, offset, rotation)`` that does the same turned last, about the middle."""
        u, v = self._turned(self.offset[0] - 0.5, self.offset[1] - 0.5, -self.rotation)
        return self.scale, (u + 0.5, v + 0.5), self.rotation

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

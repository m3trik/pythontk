# !/usr/bin/python
# coding=utf-8
"""Planar shadow projection — the geometry of a ground shadow, pure numpy, no DCC.

A shadow on the ground is the occluder projected onto the ground plane along
the light's rays: through the light's POSITION for a point, spot or area
source (a perspective projection — the shadow grows and stretches as the
source nears the occluder's height) and along one fixed DIRECTION for a sun
(a parallel projection — the shadow's length is height x cot(elevation),
wherever the sun sits). Both are the same map once the sun is written as a
source a very long way off, which is how :meth:`ShadowProjection.model`
treats it, so a live expression needs a single body for either.

Two levels, for the two things a shadow rig needs:

- :meth:`ShadowProjection.project` maps world points (mesh vertices) onto the
  ground exactly — the shape a texture is rasterized from. Each point also
  reports its penumbra *spread*: how much wider the source's finite size
  blurs that point's shadow, which grows with the occluder's distance from
  the ground (sharp at the contact, soft at the tip — the real thing).
- :meth:`ShadowProjection.model` reduces the occluder to its bounding
  cylinder (footprint radius, height) and returns the rectangle that
  cylinder's shadow spans, in a frame the plane is placed in: the anchor
  (where the base centre lands), the bearing (away from the light), and the
  near edge / length / width. Every term is a few clamps and ratios, so a
  Maya expression or a Blender driver evaluates it per frame; the DCCs mirror
  it symbolically and their tests pin the two against this reference.

A texture rasterized at one light position is exact only there. Between
rasterizations the plane follows the model via the canvas *fractions* the
rasterizer records: the canvas's far edge is stamped in projected-head (top
disk) radii from where the head lands, and its near edge as a fraction of
that far edge's distance from the anchor. Ground points project onto
themselves at any light height, so the anchor — a grounded target's feet —
must keep its place in the texture as the shadow grows: a stamp measured as
a fraction of the whole length slid the texture away from the feet (the
first reported gap), and one that pinned the canvas's back edge in footprint
radii let the drawn feet slide forward with the far edge instead (the
second). Measured against the far edge, the feet stay under the silhouette's
feet; the cost is the part behind them stretching with the reach, which only
bridges the moves between two renders (the DCCs re-render as the source or
the target moves). So the shadow's direction, reach and perspective growth
track the light live, while the silhouette inside is re-rendered on demand.

Axis convention: ``up`` is the index of the vertical axis (Maya ``1``,
Blender ``2``); the two horizontal axes are the remaining indices in order,
so a 2D horizontal coordinate is ``(x, z)`` in Maya and ``(x, y)`` in
Blender. The across-bearing axis is ``w = (u[1], -u[0])`` in both — the
plane's local +X in either DCC — which is what keeps one rasterized texture
readable by both.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

import numpy as np

Vec2 = Tuple[float, float]
Rect = Tuple[float, float, float, float]  # (u_lo, u_hi, w_lo, w_hi)


class ShadowModel(NamedTuple):
    """The analytic shadow of a bounding cylinder (see :meth:`ShadowProjection.model`).

    Lengths are along the bearing ``u`` (away from the light) and across it
    (``w``); both are measured from :attr:`anchor`, where the base disk's
    centre lands on the ground. The shadow runs from the projected base disk
    (radius :attr:`base`, centered on the anchor) to the projected top disk
    (radius :attr:`top`, centered :attr:`reach` further along ``u``).
    """

    #: Where the base-disk centre lands on the ground — 2D horizontal, world.
    anchor: Vec2
    #: Unit bearing ``u``: horizontal, from the light through the target.
    bearing: Vec2
    #: Base-disk projection factor: 1 while grounded, >1 as the target rises.
    k_base: float
    #: Top-disk factor — the perspective growth a near source gives the head
    #: of the shadow. Clamped so a source dropping toward the top stays finite.
    k_top: float
    #: How far past the anchor the top's projection lands, along ``u``.
    reach: float
    #: The base disk's projected radius (``radius x k_base``) — the footprint
    #: on the ground, centered on the anchor.
    base: float
    #: The top disk's projected radius (``radius x k_top``) — the head of the
    #: shadow, centered ``reach`` along ``u``.
    top: float
    #: Extent across ``u`` (``2 x radius x max(k_top, k_base)``).
    width: float
    #: True when the light had no horizontal bearing and the fallback was used.
    overhead: bool

    @property
    def near(self) -> float:
        """The near edge along ``u``, relative to the anchor (``-base``)."""
        return -self.base

    @property
    def length(self) -> float:
        """Extent along ``u`` (``reach + base + top``)."""
        return self.reach + self.base + self.top

    @property
    def across(self) -> Vec2:
        """Unit ``w`` — across the bearing, the plane's local +X."""
        return (self.bearing[1], -self.bearing[0])

    def rect(self, fractions: Sequence[float]) -> Rect:
        """The canvas rectangle *fractions* denote at this model, absolute in
        the ``(u, w)`` frame — the inverse of :meth:`ShadowProjection.fractions`.

        ``u1`` is the far edge in top radii from the head's centre (``+1`` =
        its far side), so the far edge lands where the head projects at every
        light height. ``u0`` is the near edge as a fraction of that far edge's
        distance from the anchor (negative: behind it), so the anchor keeps
        its place in the texture — a grounded target's feet stay under the
        silhouette's feet however far the shadow stretches. ``w0`` / ``w1``
        are fractions of the width from the centre line. A source at or
        below the head has no reach and no top, so the canvas collapses to
        the anchor (the model has no shadow there) -- a stamp cannot be
        re-derived from that rect, which is why a refresh that does not
        refit keeps the plane's own stamp.
        """
        u0, u1, w0, w1 = (float(f) for f in fractions)
        far = max(self.reach + u1 * self.top, 0.0)
        return (u0 * far, far, w0 * self.width, w1 * self.width)

    def placement(self, fractions: Sequence[float]) -> Tuple[Vec2, float, float]:
        """Where a plane carrying a canvas of *fractions* sits at this model:
        ``(centre 2D world, extent along u, extent along w)``."""
        u_lo, u_hi, w_lo, w_hi = self.rect(fractions)
        cu, cw = 0.5 * (u_lo + u_hi), 0.5 * (w_lo + w_hi)
        ux, uz = self.bearing
        wx, wz = self.across
        centre = (
            self.anchor[0] + ux * cu + wx * cw,
            self.anchor[1] + uz * cu + wz * cw,
        )
        return centre, u_hi - u_lo, w_hi - w_lo


class ShadowProjection:
    """Planar shadow projection: exact per-point mapping plus the live model."""

    #: ``u`` when the light is straight overhead: the second horizontal axis
    #: (Maya +Z, Blender +Y). The DCC expressions use the same fallback.
    OVERHEAD_BEARING: Vec2 = (0.0, 1.0)
    #: How many object sizes back a directional source is placed when it is
    #: written as a point — far enough that its rays are parallel to well
    #: under a milliradian, near enough to stay in double precision.
    FAR_FACTOR = 1.0e6
    #: Default cap on the shadow's reach, in object heights (a sun at
    #: ``atan(1/6)`` = 9.5 deg elevation); the DCC ``maxStretch`` attr.
    DEFAULT_MAX_STRETCH = 6.0
    #: Default exponent of the fade's elongation falloff (:meth:`fade`); the
    #: DCC ``falloffPower`` attr.
    DEFAULT_FALLOFF_POWER = 1.2
    EPS = 1.0e-6

    @staticmethod
    def horizontal_axes(up: int = 1) -> Tuple[int, int]:
        """The two horizontal axis indices, in order, for the vertical *up*."""
        return tuple(i for i in range(3) if i != int(up))  # type: ignore[return-value]

    @classmethod
    def default_source(cls, low, high, up: int = 1) -> Tuple[float, float, float]:
        """Where a new source stands for an occluder whose world bounds are
        *low* to *high*: above its top, off to one side, at a key light's
        elevation (about 55 degrees), as far out as the occluder is large. In
        the scene's own units and *up* axis, so the first shadow reads as a cast
        shadow at any scale: a fixed spot sat under a 1 m cart's top in a
        centimeter scene and fanned its legs' shadows across the room.

        Its own rule, not ``SpotPlacement``'s: that one frames a camera or a
        spot on what it looks at, where this one stands a light where it casts.

        Parameters:
            low, high: The occluder's world bounding box corners (either way round).
            up: The vertical axis index (1: Y up, 2: Z up).

        Returns:
            The source's world position.

        Raises:
            ValueError: A corner that is not finite, or a box with no size at
                all (a point: it casts nothing a source could be placed for).
        """
        a, b = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError("ShadowProjection.default_source: a corner is not finite.")
        low, high = np.minimum(a, b), np.maximum(a, b)
        center, extent = (low + high) / 2.0, high - low
        reach = float(extent.max())
        if reach <= cls.EPS:
            raise ValueError("ShadowProjection.default_source: the occluder has no size.")
        source = center.copy()
        for axis in cls.horizontal_axes(up):
            source[axis] += reach / 2.0
        source[int(up)] = high[int(up)] + reach
        return tuple(float(v) for v in source)

    @staticmethod
    def _unit(vec) -> np.ndarray:
        v = np.asarray(vec, dtype=float).reshape(3)
        n = float(np.linalg.norm(v))
        if n < 1e-12:
            raise ValueError("ShadowProjection: a zero-length direction.")
        return v / n

    @classmethod
    def far_point(cls, contact, direction, scale: float) -> Tuple[float, float, float]:
        """A directional source written as a point: *scale* x :attr:`FAR_FACTOR`
        back along *direction* (the way the light shines) from *contact*."""
        d = cls._unit(direction)
        far = cls.FAR_FACTOR * max(float(scale), 1e-3)
        c = np.asarray(contact, dtype=float).reshape(3)
        return tuple(float(v) for v in (c - d * far))

    # ---------------------------------------------------------------- model
    @classmethod
    def model(
        cls,
        contact,
        light=None,
        ground: float = 0.0,
        radius: float = 0.5,
        height: float = 1.0,
        *,
        up: int = 1,
        direction=None,
        max_stretch: Optional[float] = None,
    ) -> ShadowModel:
        """The shadow of the bounding cylinder standing on *contact*.

        The cylinder has its base disk (radius *radius*) centered on *contact*
        and its top disk *height* above it. Each disk projects through the
        light onto the ground at its own factor ``k = (L - G) / (L - disk
        height)``; the shadow runs from the base disk's projection (the
        anchor) to the top disk's, which lands ``reach`` further along the
        bearing and ``k_top`` times larger. Clamps keep the result finite as
        the source drops toward the top: the reach never exceeds
        *max_stretch* object heights and no factor exceeds ``1 + max_stretch``.

        Parameters:
            contact: World point at the footprint centre, on the target's
                underside (the DCC contact locator).
            light: World position of a positional source. Ignored when
                *direction* is given.
            ground: Height of the ground plane along the up axis.
            radius: Footprint radius (half the footprint's diagonal).
            height: Target height above *contact*.
            up: Index of the vertical axis (Maya 1, Blender 2).
            direction: Unit direction a directional source shines along;
                written as a far point (:meth:`far_point`).
            max_stretch: Reach cap in object heights (default
                :attr:`DEFAULT_MAX_STRETCH`).

        Returns:
            :class:`ShadowModel`.
        """
        if max_stretch is None:
            max_stretch = cls.DEFAULT_MAX_STRETCH
        c = np.asarray(contact, dtype=float).reshape(3)
        if direction is not None:
            light = cls.far_point(c, direction, max(height, 2.0 * radius))
        if light is None:
            raise ValueError(
                "ShadowProjection.model: a light position or direction is required."
            )
        light_v = np.asarray(light, dtype=float).reshape(3)
        a, b = cls.horizontal_axes(up)
        ch, lh = c[[a, b]], light_v[[a, b]]
        cu, lu = float(c[up]), float(light_v[up])
        g = float(ground)
        d = ch - lh
        dist = float(math.hypot(d[0], d[1]))
        if dist > cls.EPS:
            bearing = (float(d[0] / dist), float(d[1] / dist))
            overhead = False
        else:
            bearing = cls.OVERHEAD_BEARING
            overhead = True

        k_max = 1.0 + float(max_stretch)
        k_base = min(max((lu - g) / max(1e-4, lu - cu), 0.0), k_max)
        k_cap = min(k_max, k_base + float(max_stretch) * height / max(dist, cls.EPS))
        k_top = min(max((lu - g) / max(1e-4, lu - cu - height), 0.0), k_cap)
        reach = max(0.0, dist * (k_top - k_base))
        width = 2.0 * radius * max(k_top, k_base)
        anchor = (float(lh[0] + d[0] * k_base), float(lh[1] + d[1] * k_base))
        return ShadowModel(
            anchor=anchor,
            bearing=bearing,
            k_base=float(k_base),
            k_top=float(k_top),
            reach=float(reach),
            base=float(radius * k_base),
            top=float(radius * k_top),
            width=float(width),
            overhead=overhead,
        )

    # ----------------------------------------------------------------- fade
    @classmethod
    def fade(
        cls,
        contact,
        light=None,
        ground: float = 0.0,
        radius: float = 0.5,
        height: float = 1.0,
        *,
        up: int = 1,
        direction=None,
        max_stretch: Optional[float] = None,
        intensity: float = 1.0,
        falloff_power: Optional[float] = None,
        fade_height: Optional[float] = None,
        source_ramp: float = 1.0,
    ) -> float:
        """How strongly the plane draws its shadow, 0 to *intensity*: the one
        definition of a shadow plane's fade, which every reader evaluates each
        frame from the same placement :meth:`model` makes.

        ``fade = clamp(dist * source * rise, 0, 1)``, the lengths in meters:

        - ``dist = intensity / max(0.001, stretch ** falloff_power)``, where
          ``stretch = max(1, length / max(1e-4, 2 * radius))`` and ``length``
          is the model's (:attr:`ShadowModel.length`): a shadow lightens as
          it elongates past its footprint.
        - ``source = clamp((L_up - C_up) / max(1e-4, source_ramp), 0, 1)``: none once
          the source drops under the contact, all of it *source_ramp* over it -- the ramp the plane's producer previews
          (one unit of its rig), which the record states as the plane's
          ``source_ramp``. ``L`` is a directional source's far point
          (:meth:`far_point`), as in the model.
        - ``rise = clamp(1 - max(0, C_up - ground) / max(0.001, fade_height),
          0, 1)``: a target rising off the ground fades out by *fade_height*.

        The 1e-4 and 0.001 floors are guards, in meters as the model's are.

        Parameters:
            contact, light, ground, radius, height, up, direction,
                max_stretch: As :meth:`model`, in meters.
            intensity: The shadow's overall darkness, 0 to 1: the fade's
                ceiling.
            falloff_power: The elongation falloff's exponent
                (:attr:`DEFAULT_FALLOFF_POWER` when None).
            fade_height: The rise above the ground at which the shadow is
                gone, in meters (twice *height*, the rigs' default, when None).
            source_ramp: The source's height over the contact at which the
                shadow is all in, in meters (the plane's ``source_ramp``
                times the record's ``unit_scale``); positive, as the record
                requires -- a file that does not is floored at 1e-4, as every
                port floors it.

        Returns:
            The fade, ``0 <= fade <= intensity``.
        """
        if falloff_power is None:
            falloff_power = cls.DEFAULT_FALLOFF_POWER
        if fade_height is None:
            fade_height = 2.0 * float(height)
        c = np.asarray(contact, dtype=float).reshape(3)
        if direction is not None:
            light = cls.far_point(c, direction, max(height, 2.0 * radius))
        model = cls.model(
            c, light, ground, radius, height, up=up, max_stretch=max_stretch
        )
        light_up = float(np.asarray(light, dtype=float).reshape(3)[up])
        contact_up = float(c[up])
        stretch = max(1.0, model.length / max(1e-4, 2.0 * float(radius)))
        dist = float(intensity) / max(0.001, stretch ** float(falloff_power))
        source = min(
            max((light_up - contact_up) / max(1e-4, float(source_ramp)), 0.0), 1.0
        )
        rise = 1.0 - max(0.0, contact_up - float(ground)) / max(
            0.001, float(fade_height)
        )
        rise = min(max(rise, 0.0), 1.0)
        return min(max(dist * source * rise, 0.0), 1.0)

    # -------------------------------------------------------------- project
    @classmethod
    def project(
        cls,
        points,
        light=None,
        ground: float = 0.0,
        *,
        up: int = 1,
        direction=None,
        max_length: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Project world *points* onto the ground plane along the light's rays.

        Parameters:
            points: ``(N, 3)`` world points.
            light: World position of a positional source (ignored with
                *direction*).
            ground: Height of the ground plane along the up axis.
            up: Index of the vertical axis.
            direction: Unit direction a directional source shines along.
            max_length: Cap on any point's horizontal displacement — a
                source level with a point would otherwise send its shadow to
                infinity. Always pass one when the result is rasterized.

        Returns:
            ``(ground, spread)`` — ``ground`` the ``(N, 2)`` horizontal
            coordinates where each point's shadow lands, ``spread`` the
            ``(N,)`` penumbra growth: multiply by a positional source's
            diameter, or a directional source's angular diameter in radians,
            for the penumbra width (world units) at that point's shadow.
            ``None`` when the source casts nothing onto the ground (a
            position at or below it; a direction not pointing down).
            Points below the ground stay where they are.
        """
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        a, b = cls.horizontal_axes(up)
        ph, pu = pts[:, [a, b]], pts[:, up]
        g = float(ground)
        if direction is not None:
            d = cls._unit(direction)
            du = float(d[up])
            if du >= -cls.EPS:
                return None
            ray = np.maximum(0.0, (pu - g) / -du)  # ray length to the ground
            disp = ray[:, None] * d[[a, b]][None, :]
            spread = ray
        else:
            if light is None:
                raise ValueError(
                    "ShadowProjection.project: a light position or direction is required."
                )
            light_v = np.asarray(light, dtype=float).reshape(3)
            lh, lu = light_v[[a, b]], float(light_v[up])
            if lu <= g + cls.EPS:
                return None
            denom = lu - pu
            # A point level with (or above) the source has no finite shadow:
            # cap its factor, then let max_length bound the displacement.
            safe = np.where(denom > cls.EPS, denom, cls.EPS)
            t = np.minimum((lu - g) / safe, 1.0e6)
            t = np.maximum(t, 1.0)  # below the ground: cast nowhere, stay put
            disp = (ph - lh[None, :]) * (t - 1.0)[:, None]
            spread = t - 1.0
        if max_length is not None:
            cap = max(float(max_length), 0.0)
            mag = np.hypot(disp[:, 0], disp[:, 1])
            over = mag > cap
            if over.any():
                scale = np.where(over, cap / np.where(over, mag, 1.0), 1.0)
                disp = disp * scale[:, None]
                spread = spread * scale
        return ph + disp, spread

    # ----------------------------------------------------------------- frame
    @staticmethod
    def to_frame(ground_points, model: ShadowModel) -> np.ndarray:
        """``(N, 2)`` ground coordinates -> ``(u, w)`` relative to the model's
        anchor along its bearing and across it."""
        p = np.asarray(ground_points, dtype=float).reshape(-1, 2)
        rel = p - np.asarray(model.anchor, dtype=float)[None, :]
        ux, uz = model.bearing
        wx, wz = model.across
        return np.column_stack(
            [rel[:, 0] * ux + rel[:, 1] * uz, rel[:, 0] * wx + rel[:, 1] * wz]
        )

    @staticmethod
    def fractions(rect: Rect, model: ShadowModel) -> Tuple[float, float, float, float]:
        """Express a ``(u, w)`` canvas *rect* as the stamp a plane carries so a
        live expression re-places it at any light position — the far edge in
        top-disk radii from the head's centre, the near edge as a fraction of
        the far edge, the across-extents as fractions of the width
        (:meth:`ShadowModel.rect` inverts it, and explains why)."""
        u_lo, u_hi, w_lo, w_hi = (float(v) for v in rect)
        top = max(model.top, 1e-9)
        width = max(model.width, 1e-9)
        far = max(u_hi, 1e-9)
        return (
            u_lo / far,
            (u_hi - model.reach) / top,
            w_lo / width,
            w_hi / width,
        )


class ShadowRaster(NamedTuple):
    """What a rasterized shadow texture was drawn into (``ImgUtils.rasterize_shadow``)."""

    #: The live model at the light position the texture was rendered from.
    model: ShadowModel
    #: The canvas the texture covers, absolute in the model's ``(u, w)`` frame.
    rect: Rect
    #: The canvas as fractions of the model (:meth:`ShadowProjection.fractions`).
    fractions: Tuple[float, float, float, float]
    #: The widest penumbra drawn, world units (0 for a sizeless source).
    penumbra: float


class ShadowConformance:
    """The golden cases every port of :meth:`ShadowProjection.model` is held to.

    The model runs outside Python twice -- the WebXR runtime's ``shadow_rig``
    feature (JavaScript) and unitytk's ``ShadowPlaneModel`` (C#, ``Features/ShadowPlane/Model/``) --
    each placing a plane from it every frame. A port runs every case through
    its own model and compares within :attr:`TOLERANCE`; the cases are
    generated from this reference at test time
    (``Conformance.cases("shadow_projection")``), so they cannot drift from it.

    Every case is Y-up, the frame both runtimes place planes in: one source
    -- a position, or the direction a sun shines -- over one bounding
    cylinder; the point the model projects through (a sun's
    :meth:`ShadowProjection.far_point`, which a port derives the same way);
    the model the reference makes of it; where a plane carrying the case's
    canvas lands (:meth:`ShadowModel.placement`); and how strongly it draws
    (:meth:`ShadowProjection.fade`, from the plane's fade terms as the
    ``shadows`` record names them, its lengths in meters). The named cases come first -- each clamp and fallback the
    model has -- then random ones, then the guards: the model scales with its
    lengths but for its guard constants (the overhead ``EPS``, the factors'
    1e-4 floors, the far point's 1e-3 scale floor), so each guard case sits
    at the tiny scale where one binds, and a port that changes a constant
    fails it. Last come the fade's own cases, one per term that decides it.

    No case has a zero direction: :meth:`case` normalizes each one, and the
    reference raises on a zero one, so what a port does there is its own
    choice (unitytk's ``FarPoint`` reads it as noon, straight down).
    """

    #: Per quantity, the largest difference a port may show, in the cases'
    #: units. The model and the placement are closed forms that agree to
    #: rounding (measured 7e-15 and 1.4e-14 in the browser over 89 cases). The
    #: far point a sun is written as sits a million object sizes out, where one
    #: unit in the last place is ~5e-10 -- and the reference normalizes the
    #: (already unit) direction once more on the way (measured 4.7e-10).
    #: The fade is the model's length through a power and three clamps, and
    #: rounds alike.
    TOLERANCE: Dict[str, float] = {
        "source": 1.0e-8,
        "model": 1.0e-9,
        "placement": 1.0e-9,
        "fade": 1.0e-9,
    }

    #: The canvas a plane whose record carries none is placed with (the
    #: ``shadow_rig`` feature's default): as far behind the anchor as the far
    #: edge is past it, to one top radius past the head, the full width.
    CANVAS = (-1.0, 1.0, -0.5, 0.5)

    @classmethod
    def case(
        cls,
        contact: Sequence[float],
        light: Optional[Sequence[float]] = None,
        *,
        direction: Optional[Sequence[float]] = None,
        ground: float = 0.0,
        radius: float = 0.5,
        height: float = 1.0,
        max_stretch: float = ShadowProjection.DEFAULT_MAX_STRETCH,
        canvas: Sequence[float] = CANVAS,
        intensity: float = 1.0,
        falloff_power: float = ShadowProjection.DEFAULT_FALLOFF_POWER,
        fade_height: Optional[float] = None,
        source_ramp: float = 1.0,
        name: str = "",
    ) -> Dict[str, Any]:
        """One case: its inputs and what the reference makes of them.

        Parameters:
            contact: The footprint centre on the target's underside.
            light: A positional source (ignored with *direction*).
            direction: The way a directional source shines; normalized here,
                so a case carries the unit vector a port is handed.
            ground, radius, height, max_stretch: As :meth:`ShadowProjection.model`.
            canvas: The plane's canvas fractions (:meth:`ShadowModel.rect`).
            intensity, falloff_power, fade_height, source_ramp: As
                :meth:`ShadowProjection.fade` (*fade_height* twice *height*,
                the rigs' default, when None).
            name: A label for a failure message.

        Returns:
            ``{"name", "input": {"contact", "light", "direction", "ground",
            "radius", "height", "max_stretch", "canvas", "intensity",
            "falloff_power", "fade_height", "source_ramp"}, "source", "model":
            {"anchor", "bearing", "k_base", "k_top", "reach", "base", "top",
            "width", "overhead"}, "placement": {"centre", "along",
            "across"}, "fade"}`` -- plain JSON-able values.
        """
        if fade_height is None:
            fade_height = 2.0 * float(height)
        contact = [float(v) for v in contact]
        if direction is not None:
            shine = ShadowProjection._unit(direction)
            direction = [float(v) for v in shine]
            source = list(
                ShadowProjection.far_point(
                    contact, direction, max(height, 2.0 * radius)
                )
            )
            light = None
        else:
            source = [float(v) for v in light]
            light = list(source)
        model = ShadowProjection.model(
            contact,
            light,
            ground,
            radius,
            height,
            direction=direction,
            max_stretch=max_stretch,
        )
        centre, along, across = model.placement(canvas)
        fade = ShadowProjection.fade(
            contact,
            light,
            ground,
            radius,
            height,
            direction=direction,
            max_stretch=max_stretch,
            intensity=intensity,
            falloff_power=falloff_power,
            fade_height=fade_height,
            source_ramp=source_ramp,
        )
        return {
            "name": name,
            "input": {
                "contact": contact,
                "light": light,
                "direction": direction,
                "ground": float(ground),
                "radius": float(radius),
                "height": float(height),
                "max_stretch": float(max_stretch),
                "canvas": [float(f) for f in canvas],
                "intensity": float(intensity),
                "falloff_power": float(falloff_power),
                "fade_height": float(fade_height),
                "source_ramp": float(source_ramp),
            },
            "source": source,
            "model": {
                "anchor": list(model.anchor),
                "bearing": list(model.bearing),
                "k_base": model.k_base,
                "k_top": model.k_top,
                "reach": model.reach,
                "base": model.base,
                "top": model.top,
                "width": model.width,
                "overhead": model.overhead,
            },
            "placement": {"centre": list(centre), "along": along, "across": across},
            "fade": fade,
        }

    @classmethod
    def cases(cls, seed: int = 0, per_kind: int = 8) -> Dict[str, Any]:
        """The conformance document: ``{"tolerance", "cases"}``.

        Parameters:
            seed: The random stream's seed -- the same seed, the same cases.
            per_kind: Random cases of each kind (a point source, a sun) after
                the named ones. The guard cases come after them, then the
                fade's, so every earlier case keeps its place.
        """
        contact = (0.2, 0.0, 0.3)
        named = [
            cls.case(contact, (1.5, 2.0, -0.5), radius=0.6, height=1.2, name="point"),
            # Within EPS of straight overhead: the bearing falls back.
            cls.case(contact, (0.2 + 1e-8, 3.0, 0.3), name="overhead"),
            # Between the contact and the top: the top disk projects nowhere.
            cls.case(contact, (1.0, 0.6, 1.0), height=1.2, name="below_top"),
            # A floating target, the source under its contact.
            cls.case((0.0, 0.8, 0.0), (1.0, 0.5, 0.0), name="below_contact"),
            # A floating target: the base disk grows too.
            cls.case((0.0, 0.5, 0.0), (2.0, 3.0, 1.0), name="raised"),
            cls.case(contact, direction=(-0.4, -0.8, 0.3), name="sun"),
            # A grazing sun: the reach meets its cap.
            cls.case(
                contact, direction=(0.99, -0.05, 0.1), max_stretch=4.0, name="low_sun"
            ),
            cls.case(
                (1.0, 0.25, -1.0), (0.0, 2.5, 0.0), ground=0.25, name="ground_offset"
            ),
            cls.case(
                contact, (1.5, 2.0, -0.5), canvas=(-0.4, 1.6, -0.8, 0.6), name="canvas"
            ),
        ]
        rng = random.Random(seed)
        randoms = []
        for k in range(per_kind):
            for kind in ("point", "sun"):
                foot = [rng.uniform(-3, 3), rng.uniform(0.0, 1.0), rng.uniform(-3, 3)]
                shape = {
                    "ground": foot[1] - rng.uniform(0.0, 0.5),
                    "radius": rng.uniform(0.1, 2.0),
                    "height": rng.uniform(0.2, 3.0),
                    "max_stretch": rng.uniform(2.0, 8.0),
                    "canvas": (
                        rng.uniform(-1.2, -0.2),
                        rng.uniform(0.5, 1.5),
                        rng.uniform(-0.8, -0.2),
                        rng.uniform(0.2, 0.8),
                    ),
                    "name": f"{kind}_{k}",
                }
                if kind == "point":
                    light = [
                        foot[0] + rng.uniform(-4, 4),
                        foot[1] + rng.uniform(0.2, 6),
                        foot[2] + rng.uniform(-4, 4),
                    ]
                    randoms.append(cls.case(foot, light, **shape))
                else:
                    shine = [
                        rng.uniform(-1, 1),
                        rng.uniform(-1.0, -0.05),
                        rng.uniform(-1, 1),
                    ]
                    randoms.append(cls.case(foot, direction=shine, **shape))
        # Each guard where it binds: a source within a few EPS of overhead,
        # and a target a few 1e-4 units tall under a source close over it,
        # where the floors decide the factors. Fixed, not drawn, so
        # each binds at every seed and the random stream above is unchanged.
        tiny = {"radius": 1e-4, "height": 3e-4}
        guards = [
            # 5 EPS off overhead: the bearing is still the light's.
            cls.case(contact, (0.2 + 5e-6, 3.0, 0.3), name="near_overhead"),
            # Half an EPS off: the bearing falls back.
            cls.case(contact, (0.2 + 5e-7, 3.0, 0.3), name="overhead_within_eps"),
            # 2 EPS off overhead: the top factor meets the reach cap, which
            # divides by ``max(dist, EPS)``. The floors bound how fast a
            # factor grows, so the cap binds this close only for a reach cap
            # under dist / 1e-4 heights.
            cls.case(
                contact,
                (0.2 + 2e-6, 1.51e-4, 0.3),
                radius=5e-7,
                height=1e-6,
                max_stretch=0.01,
                name="tiny_near_overhead",
            ),
            # 5e-5 over the top: the top factor's 1e-4 floor, under the cap.
            cls.case(contact, (0.2 + 1e-4, 3.5e-4, 0.3), **tiny, name="tiny_over_top"),
            # 5e-5 over a floating target's underside: the base factor's floor.
            cls.case(
                (0.2, 2e-4, 0.3),
                (0.2 + 1e-4, 2.5e-4, 0.3),
                **tiny,
                name="tiny_over_contact",
            ),
            # Under 1e-3 across: the far point's scale floor.
            cls.case(
                contact,
                direction=(-0.4, -0.8, 0.3),
                radius=1e-4,
                height=4e-4,
                name="tiny_sun",
            ),
        ]
        # The fade's own, one per term that decides it, fixed as the guards
        # are. The flat ones (no falloff) leave the clamp under test alone.
        flat = {"falloff_power": 0.0, "intensity": 0.8}
        fades = [
            # The source under the contact: nothing.
            cls.case(
                (0.0, 0.5, 0.0), (1.0, 0.4, 0.0), name="fade_source_below", **flat
            ),
            # A quarter of its ramp over it: a quarter of the way in.
            cls.case(
                (0.0, 0.5, 0.0), (1.0, 0.75, 0.0), name="fade_source_ramp", **flat
            ),
            # The same under a centimeter rig's ramp, one centimeter.
            cls.case(
                (0.0, 0.5, 0.0),
                (1.0, 0.5025, 0.0),
                source_ramp=0.01,
                name="fade_ramp_cm",
                **flat,
            ),
            # A target risen 0.3 of its fade height off the ground.
            cls.case(
                (0.0, 0.6, 0.0),
                (0.5, 8.0, 0.0),
                fade_height=2.0,
                name="fade_rising",
                **flat,
            ),
            # Past its fade height: gone.
            cls.case(
                (0.0, 2.5, 0.0),
                (0.5, 8.0, 0.0),
                fade_height=2.0,
                name="fade_risen_away",
            ),
            # A long shadow lightened by its falloff.
            cls.case(
                contact,
                (3.0, 1.6, -0.5),
                intensity=0.6,
                falloff_power=2.0,
                name="fade_falloff",
            ),
            # A sun: its far point stands far over the contact.
            cls.case(
                contact,
                direction=(-0.6, -0.5, 0.3),
                intensity=0.9,
                falloff_power=1.5,
                name="fade_sun",
            ),
            # A file whose ramp is not over 0: the ramp's 1e-4 floor, the
            # source half a floor over the contact (half way in), on the
            # ground (no rise).
            cls.case(
                (0.0, 0.0, 0.0),
                (1.0, 5e-5, 0.0),
                source_ramp=0.0,
                name="fade_ramp_floor",
                **flat,
            ),
        ]
        return {
            "tolerance": dict(cls.TOLERANCE),
            "cases": named + randoms + guards + fades,
        }

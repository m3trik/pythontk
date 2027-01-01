# !/usr/bin/python
# coding=utf-8
"""Tests for the ShadowProjection primitive — the ground-shadow geometry the
mayatk / blendertk ShadowRig twins share.

The physics is pinned once here: a sun's shadow is height x cot(elevation)
long, a positional source's grows with perspective, an overhead source draws
the footprint, a floating target's shadow slides away from the light, and the
reach cap keeps a grazing source finite. The DCC tests then only have to show
their expression / drivers agree with this reference.
"""

import math
import unittest

import numpy as np

from pythontk import (
    ImgUtils,
    ShadowConformance,
    ShadowHorizonConformance,
    ShadowProjection,
)


class TestProject(unittest.TestCase):
    def test_sun_at_45_degrees_lands_one_height_away(self):
        """A parallel projection: a point 1 up, sun from -X at 45 deg -> +1 in x."""
        d = (1.0, -1.0, 0.0)  # shines toward +X and down
        ground, spread = ShadowProjection.project([(0, 1, 0)], direction=d)
        self.assertAlmostEqual(ground[0][0], 1.0, places=6)
        self.assertAlmostEqual(ground[0][1], 0.0, places=6)
        # spread = the ray length (sqrt 2 for a unit rise at 45 deg)
        self.assertAlmostEqual(spread[0], math.sqrt(2.0), places=6)

    def test_point_source_is_a_perspective_projection(self):
        """Light at (0, 4, 0): a point 2 up at x=1 lands at x=2 (t = 4/2)."""
        ground, spread = ShadowProjection.project([(1, 2, 0)], light=(0, 4, 0))
        self.assertAlmostEqual(ground[0][0], 2.0, places=6)
        self.assertAlmostEqual(spread[0], 1.0, places=6)  # t - 1

    def test_points_on_or_below_the_ground_stay_put(self):
        ground, spread = ShadowProjection.project(
            [(3, 0, 1), (3, -2, 1)], light=(0, 4, 0)
        )
        for row in ground:
            self.assertAlmostEqual(row[0], 3.0, places=6)
            self.assertAlmostEqual(row[1], 1.0, places=6)
        self.assertTrue((spread == 0).all())

    def test_a_point_level_with_the_source_is_capped(self):
        ground, _ = ShadowProjection.project(
            [(1, 4, 0)], light=(0, 4, 0), max_length=10.0
        )
        self.assertAlmostEqual(ground[0][0], 11.0, places=5)  # 1 + the cap

    def test_a_source_below_the_ground_casts_nothing(self):
        self.assertIsNone(ShadowProjection.project([(0, 1, 0)], light=(0, -1, 0)))
        self.assertIsNone(ShadowProjection.project([(0, 1, 0)], direction=(1, 0.2, 0)))

    def test_blender_z_up_matches_maya_y_up(self):
        """The same scene in Z-up projects to the same horizontal result."""
        y_up, _ = ShadowProjection.project([(1, 2, 3)], light=(0, 4, 0), up=1)
        z_up, _ = ShadowProjection.project([(1, 3, 2)], light=(0, 0, 4), up=2)
        np.testing.assert_allclose(y_up, z_up, atol=1e-9)


class TestDefaultSource(unittest.TestCase):
    """Where a new source stands: above the occluder at a key light's angle, at any scale or up axis."""

    def test_a_first_source_stands_above_the_occluder_at_a_key_lights_angle(self):
        """Bug: a source was created at (5, 10, 5) whatever it shadowed, 10 cm off the floor in a centimeter scene,
        under a 1 m cart's top: the first preview fanned the legs' shadows across the room, pixelated. Fixed:
        2026-11-30."""
        for scale in (0.01, 1.0, 100.0):  # meters, a unit scene, centimeters
            with self.subTest(scale=scale):
                low, high = np.array([-0.4, 0.0, -0.3]) * scale, np.array([0.4, 1.0, 0.3]) * scale
                source = np.array(ShadowProjection.default_source(low, high))
                top_center = np.array([0.0, high[1], 0.0])
                rise = source[1] - high[1]
                run = math.hypot(source[0] - top_center[0], source[2] - top_center[2])
                self.assertGreater(rise, 0.0, "above the occluder's top")
                self.assertTrue(40.0 <= math.degrees(math.atan2(rise, run)) <= 70.0, "a key light's elevation")
                self.assertGreater(rise, high[1] - low[1] - 1e-9, "as far above as the occluder is tall, or more")

    def test_a_box_given_either_way_round_or_flat_places_it_and_a_point_is_refused(self):
        """Corners swapped are the same box; a flat one (a plane) still places a source; a point or a non-finite
        corner cannot, and says so for the caller's default (the second review, 2026-11-30)."""
        self.assertEqual(
            ShadowProjection.default_source((1.0, 1.0, 1.0), (-1.0, 0.0, -1.0)),
            ShadowProjection.default_source((-1.0, 0.0, -1.0), (1.0, 1.0, 1.0)),
        )
        self.assertEqual(ShadowProjection.default_source((0.0, 0.0, 0.0), (100.0, 0.0, 100.0)), (100.0, 100.0, 100.0))
        for low, high in (((10.0, 20.0, 30.0), (10.0, 20.0, 30.0)), ((0.0, float("nan"), 0.0), (1.0, 1.0, 1.0))):
            with self.subTest(low=low), self.assertRaises(ValueError):
                ShadowProjection.default_source(low, high)

    def test_its_up_axis_is_the_hosts(self):
        """Z up (Blender): the source rises along Z."""
        source = ShadowProjection.default_source((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0), up=2)
        self.assertGreater(source[2], 2.0)


class TestModel(unittest.TestCase):
    R, H = 0.5, 2.0  # a 1-wide, 2-tall cylinder on the origin

    def test_sun_reach_is_height_times_cot_elevation(self):
        for deg in (30.0, 45.0, 60.0):
            rad = math.radians(deg)
            d = (math.cos(rad), -math.sin(rad), 0.0)
            m = ShadowProjection.model(
                (0, 0, 0), direction=d, radius=self.R, height=self.H
            )
            self.assertAlmostEqual(m.reach, self.H / math.tan(rad), places=3, msg=deg)
            self.assertAlmostEqual(m.k_base, 1.0, places=3)
            self.assertAlmostEqual(m.k_top, 1.0, places=3)
            self.assertAlmostEqual(m.width, 2 * self.R, places=3)
            self.assertAlmostEqual(m.bearing[0], 1.0, places=6)
            self.assertAlmostEqual(m.anchor[0], 0.0, places=6)
            self.assertFalse(m.overhead)

    def test_point_source_grows_the_head(self):
        """Light at (-4, 4, 0): the top disk projects at k_top = 4/2 = 2, the
        base at 1; the head lands dist x (k_top - k_base) = 4 further."""
        m = ShadowProjection.model((0, 0, 0), (-4, 4, 0), radius=self.R, height=self.H)
        self.assertAlmostEqual(m.k_base, 1.0, places=6)
        self.assertAlmostEqual(m.k_top, 2.0, places=6)
        self.assertAlmostEqual(m.reach, 4.0, places=6)
        self.assertAlmostEqual(m.near, -self.R, places=6)
        self.assertAlmostEqual(m.length, 4.0 + self.R * 3.0, places=6)
        self.assertAlmostEqual(m.width, 2.0 * self.R * 2.0, places=6)

    def test_overhead_source_draws_the_footprint(self):
        m = ShadowProjection.model((0, 0, 0), (0, 4, 0), radius=self.R, height=self.H)
        self.assertTrue(m.overhead)
        self.assertEqual(m.bearing, ShadowProjection.OVERHEAD_BEARING)
        self.assertAlmostEqual(m.reach, 0.0, places=6)
        # Perspective still grows the head: k_top = 4/2 = 2.
        self.assertAlmostEqual(m.width, 2.0 * self.R * 2.0, places=6)
        self.assertAlmostEqual(m.length, self.R * 3.0, places=6)

    def test_floating_target_slides_away_from_the_light(self):
        """Contact 2 up under a light at (-4, 10, 0): k = 10/8 -> the anchor
        lands 4 x 1.25 past the light, i.e. at x = +1."""
        m = ShadowProjection.model((0, 2, 0), (-4, 10, 0), radius=self.R, height=self.H)
        self.assertAlmostEqual(m.k_base, 1.25, places=6)
        self.assertAlmostEqual(m.anchor[0], 1.0, places=6)

    def test_reach_cap(self):
        rad = math.radians(2.0)
        d = (math.cos(rad), -math.sin(rad), 0.0)
        m = ShadowProjection.model(
            (0, 0, 0), direction=d, radius=self.R, height=self.H, max_stretch=3.0
        )
        self.assertAlmostEqual(m.reach, 3.0 * self.H, places=3)

    def test_fractions_round_trip_and_placement(self):
        m = ShadowProjection.model((1, 0, 2), (-3, 4, 2), radius=self.R, height=self.H)
        rect = (m.near + 0.1, m.near + 0.9 * m.length, -0.3 * m.width, 0.4 * m.width)
        f = ShadowProjection.fractions(rect, m)
        np.testing.assert_allclose(m.rect(f), rect, atol=1e-9)
        centre, du, dw = m.placement(f)
        self.assertAlmostEqual(du, rect[1] - rect[0], places=9)
        self.assertAlmostEqual(dw, rect[3] - rect[2], places=9)
        # The canvas centre, re-expressed in the frame, is the rect's centre.
        uw = ShadowProjection.to_frame([centre], m)[0]
        self.assertAlmostEqual(uw[0], 0.5 * (rect[0] + rect[1]), places=9)
        self.assertAlmostEqual(uw[1], 0.5 * (rect[2] + rect[3]), places=9)

    def test_across_is_the_planes_local_x(self):
        m = ShadowProjection.model((0, 0, 0), (0, 4, -4), radius=self.R, height=self.H)
        self.assertAlmostEqual(m.bearing[1], 1.0, places=6)  # away = +Z
        self.assertAlmostEqual(m.across[0], 1.0, places=6)  # across = +X


class TestRasterizeShadow(unittest.TestCase):
    """The rasterizer draws the true projection into a canvas it reports."""

    _box = staticmethod(ShadowHorizonConformance._box)

    def _alpha(self, rgba):
        return rgba[:, :, 3].astype(float) / 255.0

    def test_overhead_source_draws_the_footprint_only(self):
        box = self._box(-1, 1, 0, 2, -1, 1)
        rgba, raster = ImgUtils.rasterize_shadow(
            [box], light=(0, 10, 0), size=64, blur_amount=0
        )
        a = self._alpha(rgba)
        self.assertTrue(raster.model.overhead)
        # The canvas is the top face's projection (k = 10/8) plus padding: a
        # 2.5-wide square, and the coverage fills most of it.
        u_lo, u_hi, w_lo, w_hi = raster.rect
        self.assertAlmostEqual(u_hi - u_lo, w_hi - w_lo, places=6)
        self.assertGreater(u_hi - u_lo, 2.5)
        self.assertLess(u_hi - u_lo, 3.0)
        self.assertGreater((a > 0.5).mean(), 0.6)

    def test_sun_stretches_the_shadow_away_from_the_light(self):
        """A 45 deg sun from -X on a 2-tall box: the shadow runs from the
        footprint's near edge (x=-1) to x = +1 + 2 = 3 — canvas length ~4."""
        box = self._box(-1, 1, 0, 2, -1, 1)
        rgba, raster = ImgUtils.rasterize_shadow(
            [box], direction=(1, -1, 0), size=64, blur_amount=0, padding=0.0
        )
        u_lo, u_hi, w_lo, w_hi = raster.rect
        self.assertAlmostEqual(u_lo, -1.0, places=3)  # near edge = footprint
        self.assertAlmostEqual(u_hi, 3.0, places=3)
        self.assertAlmostEqual(w_hi - w_lo, 2.0, places=3)  # no growth across
        a = self._alpha(rgba)
        self.assertGreater((a > 0.5).mean(), 0.9)  # a box's shadow fills its rect
        # The saved image's top row is the light-side (near) edge, bottom the tip.
        self.assertGreater(a[1].mean(), 0.5)
        self.assertGreater(a[-2].mean(), 0.5)

    def test_orientation_a_post_on_the_across_side_lands_right_of_centre(self):
        """A tall post standing on the +w side of a low slab: its long shadow
        shows up in the right-hand columns and the far (bottom) rows."""
        slab = self._box(-2, 2, 0, 0.2, -2, 2)
        post = self._box(1.5, 2, 0, 4, -0.25, 0.25)  # tall, at +X
        # Light from -Z: away = +Z (bearing (0,1)), across w = (1, 0) = +X.
        rgba, raster = ImgUtils.rasterize_shadow(
            [slab, post], light=(0, 4, -20), size=64, blur_amount=0
        )
        self.assertAlmostEqual(raster.model.bearing[1], 1.0, places=3)
        a = self._alpha(rgba)
        rows, cols = np.nonzero(a[40:, :] > 0.5)  # the far rows: the post's shadow
        self.assertTrue(len(cols))
        self.assertGreater(cols.mean(), 32)  # right of centre (= +X = +w)

    def test_penumbra_widens_away_from_the_contact(self):
        """A sized source blurs the tip more than the contact edge."""
        box = self._box(-1, 1, 0, 2, -1, 1)
        kw = dict(direction=(1, -1, 0), size=128, blur_amount=0, padding=0.1)
        sharp, _ = ImgUtils.rasterize_shadow([box], source_size=0.0, **kw)
        soft, raster = ImgUtils.rasterize_shadow([box], source_size=0.2, **kw)
        s = self._alpha(sharp)
        p = self._alpha(soft)
        self.assertGreater(raster.penumbra, 0.0)
        # More partial coverage with a sized source...

        def partial(arr):
            return ((arr > 0.05) & (arr < 0.95)).sum()

        self.assertGreater(partial(p), partial(s) * 3)
        # ...and the transition is wider at the far edge than at the near edge:
        # count partial pixels along the shadow's centre column in each half.
        col = p[:, 64]
        near_half, far_half = col[:64], col[64:]
        self.assertGreater(
            ((far_half > 0.05) & (far_half < 0.95)).sum(),
            ((near_half > 0.05) & (near_half < 0.95)).sum(),
        )

    def test_given_canvas_is_honoured(self):
        box = self._box(-1, 1, 0, 2, -1, 1)
        canvas = (-3.0, 5.0, -4.0, 4.0)
        rgba, raster = ImgUtils.rasterize_shadow(
            [box], direction=(1, -1, 0), size=64, canvas=canvas
        )
        self.assertEqual(raster.rect, canvas)
        np.testing.assert_allclose(
            raster.model.rect(raster.fractions), canvas, atol=1e-9
        )
        # Drawn small inside the big canvas: the corners stay empty.
        a = self._alpha(rgba)
        self.assertEqual(a[0, 0], 0.0)
        self.assertGreater((a > 0.5).mean(), 0.05)

    def test_given_model_inputs_define_the_frame(self):
        """The DCC passes the contact and constants its expression reads; the
        fractions are then measured in that frame (the rect itself is the
        same shadow either way)."""
        box = self._box(-1, 1, 0, 2, -1, 1)
        kw = dict(direction=(1, -1, 0), size=32, padding=0.0)
        _, own = ImgUtils.rasterize_shadow([box], **kw)
        _, given = ImgUtils.rasterize_shadow(
            [box], contact=(0.5, 0.0, 0.0), radius=2.0, height=3.0, **kw
        )
        self.assertAlmostEqual(given.model.anchor[0], 0.5, places=6)
        self.assertAlmostEqual(given.model.length, 3.0 + 4.0, places=4)
        # The same canvas in world space, expressed against a different model.
        (cx, cz), du, dw = own.model.placement(own.fractions)
        (gx, gz), gu, gw = given.model.placement(given.fractions)
        self.assertAlmostEqual(gx, cx, places=6)
        self.assertAlmostEqual(gz, cz, places=6)
        self.assertAlmostEqual(gu, du, places=6)
        self.assertAlmostEqual(gw, dw, places=6)
        self.assertNotEqual(given.fractions, own.fractions)

    def test_penumbra_is_capped_for_a_point_level_with_the_source(self):
        """A tall box whose top sits at the lamp's height: the spread there is
        unbounded, and the canvas must not blow up with it."""
        box = self._box(-1, 1, 0, 4, -1, 1)
        _, raster = ImgUtils.rasterize_shadow(
            [box], light=(0, 4, 0), size=32, source_size=1.0, max_stretch=3.0
        )
        self.assertLessEqual(raster.penumbra, 3.0 * 4.0 + 1e-6)
        u_lo, u_hi, w_lo, w_hi = raster.rect
        self.assertLess(u_hi - u_lo, 60.0)

    def test_source_below_the_ground_is_transparent(self):
        box = self._box(-1, 1, 0, 2, -1, 1)
        rgba, raster = ImgUtils.rasterize_shadow([box], light=(0, -3, 0), size=32)
        self.assertEqual(rgba[:, :, 3].max(), 0)
        self.assertEqual(len(raster.rect), 4)

    def test_contact_falloff_is_optional(self):
        box = self._box(-1, 1, 0, 2, -1, 1)
        kw = dict(direction=(1, -1, 0), size=64, blur_amount=0)
        flat, _ = ImgUtils.rasterize_shadow([box], uniform_alpha=True, **kw)
        faded, _ = ImgUtils.rasterize_shadow([box], uniform_alpha=False, **kw)
        f, d = self._alpha(flat), self._alpha(faded)
        self.assertLess(f[f > 0].std(), 0.05)
        self.assertGreater(d[d > 0].std(), 0.1)

    def test_blender_z_up_gives_the_same_canvas(self):
        box_y = self._box(-1, 1, 0, 2, -1, 1)
        pts, tris = box_y
        box_z = (pts[:, [0, 2, 1]], tris)  # swap y/z -> Z-up
        _, ry = ImgUtils.rasterize_shadow([box_y], direction=(1, -1, 0), size=32, up=1)
        _, rz = ImgUtils.rasterize_shadow([box_z], direction=(1, 0, -1), size=32, up=2)
        np.testing.assert_allclose(ry.rect, rz.rect, atol=1e-6)
        np.testing.assert_allclose(ry.fractions, rz.fractions, atol=1e-6)


class TestCanvasAttachment(unittest.TestCase):
    """The reported gap, twice: a grounded target's shadow drifted away from
    its feet as the light lowered. A canvas stamped as fractions of the
    model's LENGTH slid with that length; one stamped in footprint radii
    pinned the canvas's back edge but let the drawn feet slide forward as
    the far edge grew. Ground points project onto themselves at any light
    height, so the anchor -- the feet -- must keep its place in the texture:
    the near edge is stamped against the far edge, and the far edge in
    top-disk radii from where the head lands."""

    R = math.hypot(2.0, 2.0) / 2.0  # a 2 x 2 x 2 box's footprint radius
    H = 2.0

    @staticmethod
    def _corners():
        return np.array(
            [(x, y, z) for x in (-1.0, 1.0) for y in (0.0, 2.0) for z in (-1.0, 1.0)]
        )

    def _rect(self, light):
        model = ShadowProjection.model((0, 0, 0), light, radius=self.R, height=self.H)
        ground, _ = ShadowProjection.project(self._corners(), light)
        uw = ShadowProjection.to_frame(ground, model)
        return (uw[:, 0].min(), uw[:, 0].max(), uw[:, 1].min(), uw[:, 1].max()), model

    @staticmethod
    def _feet(rect):
        """Where the anchor (u = 0) sits along the canvas, as a fraction."""
        return (0.0 - rect[0]) / (rect[1] - rect[0])

    def test_grounded_feet_keep_their_place_as_the_light_lowers(self):
        """Rasterized under a high light at +X, then re-placed under a low one:
        the far edge lands where the top's far corner projects (reach + 1 x
        k_top) and the anchor sits at the same fraction of the canvas as it
        did in the texture -- the drawn feet stay under the box's feet. The
        part behind the feet stretches with the reach (the accepted cost: it
        only bridges the moves between two renders)."""
        rect_high, high = self._rect((6.0, 20.0, 0.0))
        stamp = ShadowProjection.fractions(rect_high, high)
        rect_low, low = self._rect((6.0, 4.0, 0.0))
        self.assertAlmostEqual(low.k_top, 2.0, places=6)  # no cap in play
        placed = low.rect(stamp)
        self.assertAlmostEqual(placed[1], rect_low[1], places=6)
        self.assertAlmostEqual(self._feet(placed), self._feet(rect_high), places=9)
        # The overhead-ish rect it was stamped from was much shorter, and
        # the canvas's back edge (not the feet) is what moved to keep them.
        self.assertLess(rect_high[1] - rect_high[0], 0.5 * (rect_low[1] - rect_low[0]))
        self.assertLess(placed[0], rect_low[0])
        # The near-edge stamp of old (the near face pinned, the far edge on
        # the head) would have put the feet 0.36 of the canvas -- 2.2 units
        # -- ahead of the box's feet here.
        drifted = (rect_low[0], placed[1])
        self.assertGreater(
            self._feet(rect_high) * (drifted[1] - drifted[0]) + drifted[0], 2.0
        )

    def test_floating_feet_keep_their_place_too(self):
        """A target 1 up: its footprint projects at k_base = 4/3 under a light
        at height 4 and the anchor slides away from the light -- the canvas
        keeps the anchor at its stamped fraction, whatever the base factor."""
        model = ShadowProjection.model((0, 1, 0), (6, 4, 0), radius=self.R, height=1.0)
        self.assertAlmostEqual(model.k_base, 4.0 / 3.0, places=6)
        drawn = (-1.0, 3.0, -1.0, 1.0)  # a canvas with the feet a quarter in
        stamp = ShadowProjection.fractions(drawn, model)
        np.testing.assert_allclose(model.rect(stamp), drawn, atol=1e-9)
        higher = ShadowProjection.model((0, 1, 0), (6, 9, 0), radius=self.R, height=1.0)
        self.assertAlmostEqual(self._feet(higher.rect(stamp)), 0.25, places=9)


def _producer_fade(C, L, ground, radius, height, max_stretch, intensity, power, fade_h):
    """Both producers' fade as their live preview spells it (mayatk's
    ``_expr_opacity``, blendertk's material driver), in the rig's OWN unit:
    every length here is in that unit, and so is each constant."""
    model = ShadowProjection.model(
        C, L, ground, radius, height, max_stretch=max_stretch
    )
    length = model.reach + model.base + model.top
    stretch = max(1.0, length / max(1e-4, 2.0 * radius))
    dist_opacity = intensity / max(0.001, stretch**power)
    height_fade = min(max(L[1] - C[1], 0.0), 1.0)
    rise_fade = min(max(1.0 - max(0.0, C[1] - ground) / max(0.001, fade_h), 0.0), 1.0)
    return min(max(dist_opacity * height_fade * rise_fade, 0.0), 1.0)


class TestFade(unittest.TestCase):
    """``ShadowProjection.fade``: how strongly a plane draws, from its
    placement and its terms, in meters -- the fade both producers previewed
    and baked as keys, now every reader's to evaluate each frame."""

    def test_a_grounded_target_under_a_high_source_lightens_as_it_stretches(self):
        model = ShadowProjection.model((0, 0, 0), (2.0, 4.0, 0.0), 0.0, 0.5, 1.0)
        stretch = model.length / 1.0
        fade = ShadowProjection.fade(
            (0, 0, 0), (2.0, 4.0, 0.0), 0.0, 0.5, 1.0, intensity=0.8, falloff_power=1.5
        )
        self.assertAlmostEqual(fade, 0.8 / stretch**1.5, places=12)

    def test_an_overhead_source_draws_near_its_intensity(self):
        """No reach past the footprint: the stretch is the top disk's growth
        alone, so the shadow draws all but at its intensity."""
        fade = ShadowProjection.fade(
            (0, 0, 0), (0.0, 50.0, 0.0), 0.0, 0.5, 0.2, intensity=0.7
        )
        k_top = 50.0 / 49.8
        self.assertAlmostEqual(fade, 0.7 / ((1.0 + k_top) / 2.0) ** 1.2, places=12)
        self.assertGreater(fade, 0.69)

    def test_a_source_under_the_contact_casts_nothing_and_ramps_in_over_its_ramp(self):
        """The source-height ramp spans the plane's ``source_ramp`` (meters):
        one unit of the rig that previews it -- 1 cm for a centimeter rig,
        1 m for a meter one -- whatever unit its record is in. No falloff
        (power 0), so the ramp alone sets the fade."""
        C = (0.0, 0.5, 0.0)
        flat = dict(ground=0.5, falloff_power=0.0, intensity=0.9)
        for ramp in (1.0, 0.01):
            with self.subTest(ramp=ramp):
                span = ramp
                below = ShadowProjection.fade(
                    C, (1.0, 0.4, 0.0), source_ramp=ramp, **flat
                )
                self.assertEqual(below, 0.0)
                half = ShadowProjection.fade(
                    C, (1.0, 0.5 + 0.5 * span, 0.0), source_ramp=ramp, **flat
                )
                self.assertAlmostEqual(half, 0.45, places=6)
                full = ShadowProjection.fade(
                    C, (1.0, 0.5 + 1.0 * span, 0.0), source_ramp=ramp, **flat
                )
                self.assertAlmostEqual(full, 0.9, places=9)

    def test_a_ramp_at_or_under_zero_is_floored_as_every_port_floors_it(self):
        """A file whose ``source_ramp`` is not over 0 (the record requires it
        to be) fades by a 1e-4 m ramp, as the viewer's ``shadowFade`` and the
        C# port floor it -- never a ZeroDivisionError. Added: 2026-11-08"""
        flat = dict(falloff_power=0.0, intensity=0.8)
        for ramp in (0.0, -1.0):
            with self.subTest(ramp=ramp):
                half = ShadowProjection.fade(
                    (0.0, 0.0, 0.0), (1.0, 5e-5, 0.0), source_ramp=ramp, **flat
                )
                self.assertAlmostEqual(half, 0.4, places=6)

    def test_a_target_rising_off_the_ground_fades_out_at_its_fade_height(self):
        L = (0.0, 100.0, 0.0)
        flat = dict(fade_height=2.0, falloff_power=0.0)
        self.assertEqual(ShadowProjection.fade((0, 0, 0), L, **flat), 1.0)
        self.assertAlmostEqual(
            ShadowProjection.fade((0, 1.0, 0), L, **flat), 0.5, places=12
        )
        self.assertEqual(ShadowProjection.fade((0, 2.5, 0), L, **flat), 0.0)

    def test_a_sun_fades_from_its_far_point(self):
        """A directional source is its far point (``far_point``), so it fades
        as a point that far back does: by its stretch alone above the
        horizon, to nothing below it."""
        up = ShadowProjection.fade((0, 0, 0), direction=(1.0, -1.0, 0.0), radius=0.5)
        stretch = ShadowProjection.model(
            (0, 0, 0), direction=(1.0, -1.0, 0.0), radius=0.5
        ).length
        self.assertAlmostEqual(up, 1.0 / stretch**1.2, places=9)
        down = ShadowProjection.fade((0, 0, 0), direction=(1.0, 0.1, 0.0))
        self.assertEqual(down, 0.0)

    def test_it_is_what_both_producers_baked_in_any_rig_unit(self):
        """The producers evaluate the fade in their rig's unit; the model, in
        meters (the record's lengths, version 4) with a ramp of that one rig
        unit (``source_ramp``), is the same number at every unit -- a
        centimeter Maya rig and a meter Blender rig alike."""
        rng = np.random.default_rng(5)
        for _ in range(200):
            C = (rng.uniform(-2, 2), rng.uniform(0, 1.5), rng.uniform(-2, 2))
            L = (rng.uniform(-6, 6), rng.uniform(-0.5, 6), rng.uniform(-6, 6))
            terms = dict(
                ground=0.0,
                radius=rng.uniform(0.1, 1.0),
                height=rng.uniform(0.2, 2.0),
                max_stretch=rng.uniform(2, 8),
            )
            fade = dict(
                intensity=rng.uniform(0.2, 1.0),
                power=rng.uniform(0.0, 3.0),
                fade_h=rng.uniform(0.5, 4.0),
            )
            for unit in (1.0, 0.01, 0.0254):
                # The record's lengths in its unit; the model reads meters.
                rec = {k: v / unit for k, v in terms.items() if k != "max_stretch"}
                want = _producer_fade(
                    [c / unit for c in C],
                    [c / unit for c in L],
                    rec["ground"],
                    rec["radius"],
                    rec["height"],
                    terms["max_stretch"],
                    fade["intensity"],
                    fade["power"],
                    fade["fade_h"] / unit,
                )
                got = ShadowProjection.fade(
                    C,
                    L,
                    terms["ground"],
                    terms["radius"],
                    terms["height"],
                    max_stretch=terms["max_stretch"],
                    intensity=fade["intensity"],
                    falloff_power=fade["power"],
                    fade_height=fade["fade_h"],
                    source_ramp=unit,
                )
                self.assertAlmostEqual(got, want, places=12)


#: The fade cases :meth:`ShadowConformance.cases` appends after the guards.
_FADES = 8


class TestShadowConformance(unittest.TestCase):
    """The golden cases the ports run: each is the reference's own answer."""

    def setUp(self):
        self.doc = ShadowConformance.cases(seed=3, per_kind=4)

    def test_every_case_is_the_reference_model_and_placement(self):
        for case in self.doc["cases"]:
            given = case["input"]
            model = ShadowProjection.model(
                given["contact"],
                given["light"],
                given["ground"],
                given["radius"],
                given["height"],
                direction=given["direction"],
                max_stretch=given["max_stretch"],
            )
            centre, along, across = model.placement(given["canvas"])
            fade = ShadowProjection.fade(
                given["contact"],
                given["light"],
                given["ground"],
                given["radius"],
                given["height"],
                direction=given["direction"],
                max_stretch=given["max_stretch"],
                intensity=given["intensity"],
                falloff_power=given["falloff_power"],
                fade_height=given["fade_height"],
                source_ramp=given["source_ramp"],
            )
            self.assertEqual(case["fade"], fade, case["name"])
            self.assertEqual(case["model"]["anchor"], list(model.anchor), case["name"])
            self.assertEqual(case["model"]["reach"], model.reach, case["name"])
            self.assertEqual(case["placement"]["centre"], list(centre), case["name"])
            self.assertEqual(case["placement"]["along"], along, case["name"])
            self.assertEqual(case["placement"]["across"], across, case["name"])

    def test_a_sun_carries_its_unit_direction_and_far_point(self):
        sun = next(c for c in self.doc["cases"] if c["name"] == "sun")
        given = sun["input"]
        self.assertIsNone(given["light"])
        self.assertAlmostEqual(math.hypot(*given["direction"]), 1.0, places=12)
        far = ShadowProjection.far_point(
            given["contact"],
            given["direction"],
            max(given["height"], 2 * given["radius"]),
        )
        self.assertEqual(sun["source"], list(far))

    def test_the_named_cases_reach_every_clamp_and_fallback(self):
        named = {c["name"]: c["model"] for c in self.doc["cases"]}
        self.assertTrue(named["overhead"]["overhead"])
        self.assertFalse(named["point"]["overhead"])
        # A source under the top: the top disk's factor meets its cap.
        self.assertGreater(named["below_top"]["k_top"], named["below_top"]["k_base"])
        # A source under a floating contact: the base factor meets 1 + max_stretch.
        self.assertAlmostEqual(
            named["below_contact"]["k_base"], 1.0 + ShadowProjection.DEFAULT_MAX_STRETCH
        )
        self.assertGreater(named["raised"]["k_base"], 1.0)
        # A grazing sun: the reach is capped at max_stretch heights.
        self.assertAlmostEqual(named["low_sun"]["reach"], 4.0)

    def test_the_random_cases_cover_both_kinds(self):
        randoms = self.doc["cases"][9 : 9 + 2 * 4]
        kinds = {c["name"].rsplit("_", 1)[0] for c in randoms}
        self.assertEqual(kinds, {"point", "sun"})
        self.assertEqual(len(self.doc["cases"]), 9 + 2 * 4 + 6 + _FADES)

    def test_the_guard_cases_come_after_the_draw_whatever_it_is(self):
        """Appended after the random ones, fixed: every earlier case keeps its
        index, and each guard case binds at any seed."""
        guards = self.doc["cases"][-6 - _FADES : -_FADES]
        other = ShadowConformance.cases(seed=11, per_kind=1)["cases"]
        self.assertEqual(guards, other[-6 - _FADES : -_FADES])
        self.assertTrue(all(c["name"].startswith(("tiny", "near", "overhead")) for c in guards))

    def test_the_fade_cases_come_last_and_reach_every_branch(self):
        """The fade's own cases (2026-11-07), appended after the guards so
        every earlier case keeps its index: each term of the fade decides one
        -- the source under the contact, inside its ramp, the target risen
        part way and past its fade height, a falloff, a sun, a centimeter
        rig's ramp -- and they are the same at any seed."""
        fades = {c["name"]: c for c in self.doc["cases"][-_FADES:]}
        other = ShadowConformance.cases(seed=11, per_kind=1)["cases"][-_FADES:]
        self.assertEqual(list(fades.values()), other)
        self.assertTrue(all(name.startswith("fade_") for name in fades))
        self.assertEqual(fades["fade_source_below"]["fade"], 0.0)
        self.assertEqual(fades["fade_risen_away"]["fade"], 0.0)
        for name in ("fade_source_ramp", "fade_rising", "fade_ramp_cm"):
            with self.subTest(case=name):
                given = fades[name]["input"]
                self.assertTrue(0.0 < fades[name]["fade"] < given["intensity"])
        self.assertEqual(fades["fade_ramp_cm"]["input"]["source_ramp"], 0.01)
        # The ramp's 1e-4 floor, where it binds: a ramp of 0, the source half
        # a floor over the contact (appended last: every case keeps its index).
        floor = self.doc["cases"][-1]
        self.assertEqual(floor["name"], "fade_ramp_floor")
        self.assertEqual(floor["input"]["source_ramp"], 0.0)
        self.assertAlmostEqual(floor["fade"], 0.5 * floor["input"]["intensity"], places=6)
        self.assertIsNotNone(fades["fade_sun"]["input"]["direction"])

    def test_every_case_states_the_fade_terms_a_record_carries(self):
        """A case hands a port the plane's fade terms as the record names
        them (``intensity``, ``falloff_power``, ``fade_height``,
        ``source_ramp``), and the fade's tolerance."""
        self.assertIn("fade", self.doc["tolerance"])
        for case in self.doc["cases"]:
            with self.subTest(case=case["name"]):
                for key in ("intensity", "falloff_power", "fade_height", "source_ramp"):
                    self.assertIsInstance(case["input"][key], float)
                self.assertIsInstance(case["fade"], float)

    def test_each_guard_case_sits_where_its_guard_binds(self):
        """The model scales with its lengths but for its guard constants, so
        each guard case is built where one decides the answer: change the
        constant (in a port) and that case's model changes."""
        eps = ShadowProjection.EPS
        guard = {c["name"]: c for c in self.doc["cases"][-6 - _FADES : -_FADES]}

        def given(name):
            case = guard[name]
            g = case["input"]
            (cx, cy, cz), (lx, ly, lz) = g["contact"], case["source"]
            return case["model"], g, math.hypot(cx - lx, cz - lz), ly - cy, ly

        # The bearing's EPS, from both sides.
        model, _, dist, _, _ = given("near_overhead")
        self.assertTrue(eps < dist < 10 * eps, dist)
        self.assertFalse(model["overhead"])
        model, _, dist, _, _ = given("overhead_within_eps")
        self.assertTrue(0.1 * eps < dist <= eps, dist)
        self.assertTrue(model["overhead"])
        # The reach cap's max(dist, EPS): the top factor is the cap through dist.
        model, g, dist, rise, ly = given("tiny_near_overhead")
        self.assertTrue(eps < dist < 10 * eps, dist)
        cap = model["k_base"] + g["max_stretch"] * g["height"] / dist
        self.assertAlmostEqual(model["k_top"], cap, places=12)
        self.assertGreater(rise - g["height"], 1e-4)  # clear of the top's floor
        self.assertLess(cap, (ly - g["ground"]) / (rise - g["height"]))
        self.assertLess(cap, 1.0 + g["max_stretch"])
        # The top factor's 1e-4 floor, under the cap.
        model, g, _, rise, ly = given("tiny_over_top")
        self.assertLess(rise - g["height"], 1e-4)
        self.assertAlmostEqual(model["k_top"], (ly - g["ground"]) / 1e-4, places=9)
        self.assertLess(model["k_top"], 1.0 + g["max_stretch"])
        # The base factor's 1e-4 floor, under 1 + max_stretch.
        model, g, _, rise, ly = given("tiny_over_contact")
        self.assertLess(rise, 1e-4)
        self.assertAlmostEqual(model["k_base"], (ly - g["ground"]) / 1e-4, places=9)
        self.assertLess(model["k_base"], 1.0 + g["max_stretch"])
        # The far point's 1e-3 scale floor.
        sun = guard["tiny_sun"]
        g = sun["input"]
        self.assertLess(max(g["height"], 2 * g["radius"]), 1e-3)
        far = math.dist(sun["source"], g["contact"])
        self.assertAlmostEqual(far, ShadowProjection.FAR_FACTOR * 1e-3, places=9)


class TestRigMeasures(unittest.TestCase):
    """What a rig measures of its scene, once for every host: *up* is the only
    thing that tells a Y-up scene from a Z-up one."""

    def test_the_footprint_is_the_bounding_cylinder_the_model_projects(self):
        contact, radius, height = ShadowProjection.footprint((-1, 2, -4), (3, 7, 0), up=1)
        self.assertEqual(contact, (1.0, 2.0, -2.0))
        self.assertAlmostEqual(radius, math.hypot(4, 4) / 2)
        self.assertEqual(height, 5.0)
        contact, radius, height = ShadowProjection.footprint((-1, -4, 2), (3, 0, 7), up=2)
        self.assertEqual(contact, (1.0, -2.0, 2.0))
        self.assertAlmostEqual(radius, math.hypot(4, 4) / 2)
        self.assertEqual(height, 5.0)

    def test_a_flat_or_pointlike_target_keeps_a_measurable_cylinder(self):
        _, radius, height = ShadowProjection.footprint((1, 1, 1), (1, 1, 1))
        self.assertEqual((radius, height), (0.001, 0.001))

    @staticmethod
    def _frame(scale=(1.0, 1.0, 1.0), turn=0.0, origin=(0.0, 0.0, 0.0)):
        """A Y-up frame, its axes in the rows, turned *turn* degrees about Y."""
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        frame = np.eye(4)
        frame[:3, :3] = np.diag(scale) @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        frame[3, :3] = origin
        return frame

    def test_the_rigid_frame_drops_the_scale_and_keeps_the_origin(self):
        rigid = ShadowProjection.rigid_frame(self._frame((2, 3, 0.5), 30, (4, 5, 6)))
        np.testing.assert_allclose(rigid, self._frame(turn=30, origin=(4, 5, 6)), atol=1e-12)

    def test_the_bearing_runs_from_the_source_to_the_contact_in_the_contacts_frame(self):
        bearing, distance = ShadowProjection.source_bearing((0, 0, 0), (10, 0, 0))
        np.testing.assert_allclose(bearing, (-1, 0, 0), atol=1e-12)
        self.assertEqual(distance, 10.0)
        # The target turned under a still source reads as a source moved.
        turned, _ = ShadowProjection.source_bearing(
            (0, 0, 0), (10, 0, 0), frame=self._frame((3, 3, 3), 90)
        )
        np.testing.assert_allclose(turned, (0, 0, -1), atol=1e-12)

    def test_a_directional_source_has_its_direction_and_no_distance(self):
        bearing, distance = ShadowProjection.source_bearing(
            (5, 0, 0), (1, 1, 1), direction=(0, -4, 0)
        )
        self.assertEqual((bearing, distance), ((0.0, -1.0, 0.0), 0.0))

    def test_a_source_at_the_contact_shines_straight_down(self):
        self.assertEqual(
            ShadowProjection.source_bearing((1, 2, 3), (1, 2, 3)), ((0.0, -1.0, 0.0), 0.0)
        )
        self.assertEqual(
            ShadowProjection.source_bearing((1, 2, 3), (1, 2, 3), up=2),
            ((0.0, 0.0, -1.0), 0.0),
        )

    def test_nothing_is_measured_in_a_frame_scaled_to_nothing(self):
        """A set popping in from scale 0: one host keeps the zero, another
        clamps it to 1e-12, and in either the offsets are noise."""
        for scale in (0.0, 1e-12):
            with self.subTest(scale=scale):
                frame = self._frame((scale,) * 3)
                self.assertIsNone(ShadowProjection.frame_inverse(frame))
                bearing, _ = ShadowProjection.source_bearing((0, 0, 0), (1, 1, 1), frame=frame)
                self.assertEqual(bearing, (0.0, 0.0, 0.0))
        frame = self._frame((2, 2, 2), 20, (1, 2, 3))
        np.testing.assert_allclose(
            ShadowProjection.frame_inverse(frame) @ frame, np.eye(4), atol=1e-12
        )

    def test_a_set_flattened_in_one_direction_reads_the_same_wherever_it_is_carried(self):
        """A host keeps a scale of 0 or clamps it to 1e-12, and a turned parent
        shears the contact's axes until none is short: they share a plane. Bugs:
        with terms near 1e12 in the inverse the layout was a new one at each
        place; a source carried round the flat side read as still; and the zero
        kept had no inverse at all. Fixed: 2026-12-24"""
        rng = np.random.default_rng(7)
        members = [self._frame(origin=(0.3, 0, 0.2)), self._frame(turn=20, origin=(1.5, 0.4, -0.7))]
        tilt = self._frame(turn=25)[:, [1, 0, 2, 3]][[1, 0, 2, 3]] @ self._frame(turn=-40)
        source = np.array([4.0, 6.0, 3.0, 1.0])
        for scale in ((1, 1e-12, 1), (0.9, 1e-12, 1), (1e-3, 1e-12, 1e-3), (1, 0, 1), (0, 0.5, 0.5)):
            for own in (np.eye(4), tilt):
                contact = own.copy()
                contact[3, :3] = 0.4, -0.5, 0.1
                keys, bearings = set(), []
                for x, z, turn in rng.uniform((-50, -50, -180), (50, 50, 180), (60, 3)):
                    place = self._frame(turn=turn, origin=(x, 2.0, z))
                    flat = self._frame(scale) @ place
                    frame, light = contact @ flat, source @ place
                    inverse = ShadowProjection.frame_inverse(frame)
                    self.assertIsNotNone(inverse, scale)
                    keys.add(ShadowProjection.layout_key([m @ flat @ inverse for m in members]))
                    bearings.append(
                        ShadowProjection.source_bearing(frame[3, :3], light[:3], frame=frame)[0]
                    )
                with self.subTest(scale=scale, sheared=own is tilt):
                    self.assertEqual(len(keys), 1)
                    np.testing.assert_allclose(bearings, [bearings[0]] * 60, atol=1e-9)
                    self.assertGreater(np.linalg.norm(bearings[0]), 0.5, "of every side")
                    columns = ShadowProjection.frame_inverse(frame.T)
                    np.testing.assert_allclose(columns, inverse.T, rtol=1e-9, atol=1e-9)
        for scale in ((100, 1e-12, 1e-12), (1, 0, 0)):  # a line, which casts nothing
            self.assertIsNone(ShadowProjection.frame_inverse(self._frame(scale)))

    def test_a_mirrored_set_flattened_stands_up_the_way_it_stood(self):
        """Bug: stood up right-handed, a set mirrored in a ground axis had its
        up axis below the ground, and its map was baked empty. Fixed: 2026-12-24"""
        for up in (1, 2):
            swap = [0, 1, 2, 3] if up == 1 else [0, 2, 1, 3]
            for mirror in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                for height in (0.0, 1e-12):
                    with self.subTest(up=up, mirror=mirror, height=height):
                        stood = self._frame((mirror[0], 1e-3, mirror[1]), 35, (1, 2, 3))
                        flat = self._frame((mirror[0], height, mirror[1]), 35, (1, 2, 3))
                        stood, flat = stood[swap][:, swap], flat[swap][:, swap]
                        np.testing.assert_allclose(
                            ShadowProjection.rigid_frame(flat, up),
                            ShadowProjection.rigid_frame(stood, up),
                            atol=1e-9,
                        )
                        inverse = ShadowProjection.frame_inverse(flat, up)
                        self.assertGreater(inverse[up, up], 0)
                        columns = ShadowProjection.frame_inverse(flat.T, up)
                        np.testing.assert_allclose(columns, inverse.T, atol=1e-9)
        tilted = self._frame((1, 1, 1), 0)[[1, 0, 2, 3]] @ self._frame((1, 0, 1), 20)
        np.testing.assert_allclose(  # its own up axis lies along the ground: either is its way
            abs(np.linalg.det(ShadowProjection.rigid_frame(tilted)[:3, :3])), 1.0, atol=1e-9
        )

    def test_a_frame_that_is_not_flat_is_inverted_as_it_is(self):
        """Saved scenes hold keys of these."""
        for scale in ((1, 1, 1), (2, 1e-4, 0.5), (-1, 3, 1), (1e-5, 1e-5, 1e-5)):
            frame = self._frame(scale, 20, (1, 2, 3))
            np.testing.assert_array_equal(
                ShadowProjection.frame_inverse(frame), np.linalg.inv(frame)
            )

    def test_the_layout_key_is_the_one_saved_scenes_hold(self):
        """A plane is stamped with it (``silhouetteLayout``), so a scene saved
        before must read as unmoved: the digest is pinned, not only its
        behavior."""
        a, b = self._frame(origin=(1, 2, 3)), self._frame(turn=45, origin=(4, 5, 6))
        self.assertEqual(ShadowProjection.layout_key([a, b]), "613b2b6d73dec122cb0579418ffcca8f")
        self.assertEqual(ShadowProjection.layout_key([]), "d41d8cd98f00b204e9800998ecf8427e")
        noisy = a.copy()
        noisy[0, 1] = -1e-9  # rounds to -0.0
        self.assertEqual(ShadowProjection.layout_key([noisy, b]), ShadowProjection.layout_key([a, b]))
        moved = a.copy()
        moved[3, 0] += 0.01
        self.assertNotEqual(ShadowProjection.layout_key([moved, b]), ShadowProjection.layout_key([a, b]))

    def test_a_silhouette_is_stale_past_a_bearing_or_a_distance(self):
        def at(degrees, distance=10.0):
            r = math.radians(degrees)
            return (math.sin(r), -math.cos(r), 0.0), distance

        stale = ShadowProjection.silhouette_stale
        self.assertFalse(stale(at(0), at(9)))
        self.assertTrue(stale(at(0), at(11)), "past STALE_DEG")
        self.assertTrue(stale(at(0), at(3), degrees=ShadowProjection.FOLLOW_DEG))
        # The distance counts only where it is asked for.
        self.assertFalse(stale(at(0), at(0, 20.0)))
        self.assertTrue(stale(at(0), at(0, 11.5), distance=ShadowProjection.FOLLOW_DISTANCE))
        self.assertFalse(stale(at(0), at(0, 10.5), distance=ShadowProjection.FOLLOW_DISTANCE))
        self.assertFalse(stale(at(0, 0.0), at(0, 10.5), distance=0.1), "drawn from a direction")

    def test_a_silhouette_never_drawn_is_stale_and_an_unknowable_bearing_is_not(self):
        nowhere, down = ((0.0, 0.0, 0.0), 0.0), ((0.0, -1.0, 0.0), 1.0)
        self.assertTrue(ShadowProjection.silhouette_stale(nowhere, down))
        self.assertFalse(ShadowProjection.silhouette_stale(down, nowhere))


if __name__ == "__main__":
    unittest.main(verbosity=2)

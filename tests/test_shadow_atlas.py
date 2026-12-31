# !/usr/bin/python
# coding=utf-8
"""ShadowAtlas -- equal-cell grid packing of shadow tiles, rewritten in place."""

import unittest

import numpy as np

from pythontk import ImgUtils, ShadowAtlas, ShadowRecord


class TestShadowAtlas(unittest.TestCase):
    @staticmethod
    def _tile(size, alpha):
        t = np.zeros((size, size, 4), dtype=np.uint8)
        t[:, :, 3] = alpha
        return t

    def test_grid_is_as_square_as_the_count_allows(self):
        self.assertEqual(ShadowAtlas.grid(1, (8, 8)), (1, 1, (8, 8)))
        self.assertEqual(ShadowAtlas.grid(3, (8, 8)), (2, 2, (16, 16)))
        self.assertEqual(ShadowAtlas.grid(5, (4, 2)), (3, 2, (12, 4)))

    def test_pack_places_tiles_and_publishes_inset_rects(self):
        """Three 8 × 8 tiles pack into a 16 × 16 atlas in name order; every
        published rect is the tile's pixel rect inset by the gutter, exactly
        as the lightmap helpers inset it."""
        tiles = {"c": self._tile(8, 30), "a": self._tile(8, 10), "b": self._tile(8, 20)}
        atlas, rects, pixel_rects = ShadowAtlas.pack(tiles, gutter=2)
        self.assertEqual(atlas.shape, (16, 16, 4))
        self.assertEqual(list(rects), ["a", "b", "c"])
        self.assertEqual(pixel_rects["a"], (0, 8, 0, 8))
        self.assertEqual(pixel_rects["b"], (0, 8, 8, 16))
        self.assertEqual(pixel_rects["c"], (8, 16, 0, 8))
        for name, alpha in (("a", 10), ("b", 20), ("c", 30)):
            r0, r1, c0, c1 = pixel_rects[name]
            self.assertTrue((atlas[r0:r1, c0:c1, 3] == alpha).all())
            raw = ShadowAtlas.uv_rect(pixel_rects[name], (16, 16))
            self.assertEqual(
                rects[name], ImgUtils.inset_atlas_rects([raw], (16, 16), 2)[0]
            )
        self.assertEqual(
            ShadowAtlas.uv_rect(pixel_rects["a"], (16, 16)), (0.5, 0.5, 0.0, 0.5)
        )
        self.assertEqual(atlas[8:16, 8:16, 3].max(), 0)  # the empty cell

    def test_a_planes_stamps_state_the_size_of_its_atlas(self):
        """Whatever the gutter was and however the cells lie."""
        for kind in ShadowAtlas.KINDS.values():
            for size, count, gutter in ((8, 1, 2), (16, 3, 2), (64, 6, 0), (16, 5, 3)):
                tiles = {str(i): self._tile(size, 1 + i) for i in range(count)}
                atlas, rects, texels = kind.pack(tiles, gutter)
                for name in tiles:
                    stamps = kind.packed("a.png", "b.png", rects[name], texels[name])
                    size_of = kind.atlas_size(lambda n, d=None, s=stamps: s.get(n, d))
                    self.assertEqual(size_of, (atlas.shape[1], atlas.shape[0]))

    def test_a_blank_atlas_is_empty(self):
        self.assertEqual(ShadowAtlas.blank((16, 8)).shape, (8, 16, 4))
        self.assertFalse(ShadowAtlas.blank((16, 8)).any())

    def test_write_tile_rewrites_one_cell_only(self):
        tiles = {"a": self._tile(8, 10), "b": self._tile(8, 20)}
        atlas, _, pixel_rects = ShadowAtlas.pack(tiles)
        ShadowAtlas.write_tile(atlas, pixel_rects["b"], self._tile(8, 99))
        r0, r1, c0, c1 = pixel_rects["b"]
        self.assertTrue((atlas[r0:r1, c0:c1, 3] == 99).all())
        r0, r1, c0, c1 = pixel_rects["a"]
        self.assertTrue((atlas[r0:r1, c0:c1, 3] == 10).all())
        with self.assertRaises(ValueError):
            ShadowAtlas.write_tile(atlas, pixel_rects["b"], self._tile(4, 1))

    def test_mixed_sizes_take_the_largest_cell(self):
        atlas, rects, pixel_rects = ShadowAtlas.pack(
            {"big": self._tile(8, 1), "small": self._tile(4, 2)}
        )
        self.assertEqual(atlas.shape, (8, 16, 4))
        self.assertEqual(pixel_rects["small"], (0, 4, 8, 12))
        self.assertEqual(
            ShadowAtlas.uv_rect(pixel_rects["small"], (16, 8)), (0.25, 0.5, 0.5, 0.5)
        )

    def test_alpha_only_tiles_and_uv_corners(self):
        alpha = np.full((4, 4), 7, dtype=np.uint8)
        atlas, rects, _ = ShadowAtlas.pack({"x": alpha}, gutter=0)
        self.assertEqual(atlas.shape, (4, 4, 4))
        self.assertTrue((atlas[:, :, 3] == 7).all())
        self.assertEqual(rects["x"], (1.0, 1.0, 0.0, 0.0))
        self.assertEqual(
            ShadowAtlas.uv_corners((0.5, 0.5, 0.0, 0.5)),
            [(0.0, 0.5), (0.5, 0.5), (0.5, 1.0), (0.0, 1.0)],
        )

    def test_a_tile_larger_than_an_explicit_cell_is_refused(self):
        """``pack`` placed each tile at its CELL's origin but sized the rect
        from the TILE, with nothing checking tile <= cell.

        With an explicit undersized ``cell=`` the oversized tile wrote over
        its neighbors' cells and published a rect spanning them -- and
        ``write_tile``'s size guard could never catch it, because the rect it
        checks against had just been derived from ``tile.shape``. At the
        atlas edge it died instead with an opaque numpy broadcast error.
        """
        tiles = {
            "a": self._tile(32, 255),
            "b": self._tile(16, 128),
            "c": self._tile(16, 64),
            "d": self._tile(16, 32),
        }
        with self.assertRaises(ValueError) as caught:
            ShadowAtlas.pack(tiles, cell=(16, 16))
        self.assertIn("a", str(caught.exception))

    def test_zero_size_tile_is_the_documented_error(self):
        """``_rgba``'s contract is a clear ValueError for a bad tile, but the
        non-uint8 branch reduced with ``arr.max()`` first, so an empty tile
        surfaced numpy's "zero-size array to reduction operation" instead."""
        with self.assertRaises(ValueError) as caught:
            ShadowAtlas.pack({"a": np.zeros((0, 0, 4), dtype=np.float32)})
        self.assertIn("ShadowAtlas", str(caught.exception))

    def test_uint16_tile_is_rescaled_not_clipped_to_white(self):
        """A uint16 tile hit ``arr.max() <= 1.0`` as False, so it was scaled
        by 1.0 and clipped: every value above 255 collapsed to pure white.
        Range-reduce from the dtype instead, the way Ktx2Encoder does."""
        tile = np.zeros((4, 4, 4), dtype=np.uint16)
        tile[:, :, 3] = 65535  # full alpha
        tile[0, 0, 3] = 32768  # ~half
        atlas, _, prects = ShadowAtlas.pack({"a": tile})
        row0, _, col0, _ = prects["a"]
        self.assertEqual(int(atlas[row0 + 1, col0 + 1, 3]), 255)
        self.assertAlmostEqual(int(atlas[row0, col0, 3]), 128, delta=1)

    def test_wide_int_tile_already_in_8bit_range_is_not_darkened(self):
        """Range-reducing from the DTYPE fixes uint16, but must not touch a
        wide integer type that merely holds 0-255 values.

        ``np.zeros((h, w, 4), dtype=int)`` is int64, so a caller building a
        tile from plain Python ints lands here; scaling that by
        ``255 / iinfo(int64).max`` would take every texel to black.
        """
        tile = np.zeros((4, 4, 4), dtype=np.int64)
        tile[:, :, 3] = 200
        atlas, _, prects = ShadowAtlas.pack({"a": tile})
        row0, _, col0, _ = prects["a"]
        self.assertEqual(int(atlas[row0, col0, 3]), 200)

    def test_empty_input_is_an_error(self):
        with self.assertRaises(ValueError):
            ShadowAtlas.pack({})


class TestTileKinds(unittest.TestCase):
    """The tiles a shadow plane packs and the stamps it carries them under:
    saved data, so the names are pinned."""

    STAMPS = {
        "projected": (
            "shadow_atlas_projected.png",
            "silhouetteTexture",
            "atlasTexture",
            ("atlasScaleX", "atlasScaleY", "atlasOffsetX", "atlasOffsetY"),
            ("atlasRow0", "atlasRow1", "atlasCol0", "atlasCol1"),
        ),
        "horizon": (
            "shadow_atlas_horizon.png",
            "horizonTexture",
            "horizonAtlas",
            ("horizonScaleX", "horizonScaleY", "horizonOffsetX", "horizonOffsetY"),
            ("horizonRow0", "horizonRow1", "horizonCol0", "horizonCol1"),
        ),
    }

    @staticmethod
    def _read(stamps):
        return lambda name, default=None: stamps.get(name, default)

    def test_the_names_a_saved_scene_holds(self):
        kinds = {
            k: (t.file, t.texture, t.atlas, t.rect, t.pixels)
            for k, t in ShadowAtlas.KINDS.items()
        }
        self.assertEqual(kinds, self.STAMPS)
        self.assertEqual(tuple(kinds), ShadowRecord.RIG_TYPES)

    def test_what_a_pack_stamps_is_what_a_plane_reads_back(self):
        for kind, tile in ShadowAtlas.KINDS.items():
            with self.subTest(kind=kind):
                stamps = tile.packed(
                    "C:/tex/Box_x.png",
                    r"C:\tex\shadow_atlas_1.png",
                    np.array([0.5, 0.5, 0.0, 0.5]),
                    np.array([0, 32, 0, 64]),
                )
                self.assertEqual({type(v) for v in stamps.values()}, {str, float, int})
                read = self._read(stamps)
                self.assertEqual(stamps[tile.texture], "Box_x.png")
                self.assertEqual(tile.atlas_of(read), "shadow_atlas_1.png")
                self.assertEqual(tile.rect_of(read), [0.5, 0.5, 0.0, 0.5])
                self.assertEqual(tile.pixels_of(read), (0, 32, 0, 64))
                self.assertEqual(ShadowAtlas.sampled(read), {kind: "shadow_atlas_1.png"})

    def test_an_images_file_is_named_for_its_rig(self):
        shadow, horizon = ShadowAtlas.KINDS.values()
        self.assertEqual(shadow.file_name("Box"), "Box_shadow.png")
        self.assertEqual(horizon.file_name("Box1"), "Box1_horizon.png")
        self.assertEqual(shadow.file_name("ns:Box/1"), "ns_Box_1_shadow.png")

    def test_an_atlas_is_told_by_its_name(self):
        shadow = ShadowAtlas.KINDS["projected"]
        numbered = (r"C:\t\Shadow_Atlas_projected_12.PNG", "shadow_atlas_3_projected.png")
        for name in ("shadow_atlas_projected.png", *numbered):
            self.assertTrue(shadow.is_atlas(name), name)
        for name in ("shadow_atlas_horizon.png", "shadow_atlas_projected_shadow.png",
                     "shadow_atlas_projected_plane.png", "my_shadow_atlas_projected.png", "", None):
            self.assertFalse(shadow.is_atlas(name), name)

    def test_an_images_name_tells_the_stamp_it_is_read_by(self):
        for tile in ShadowAtlas.KINDS.values():
            own, atlas = tile.file_name("Box"), r"C:\t\%s" % tile.file
            named = {own: tile.texture, atlas: tile.atlas, own.replace("Box", "Box_2").upper(): tile.texture}
            self.assertEqual({name: ShadowAtlas.stamp_of(name) for name in named}, named)
        self.assertEqual([ShadowAtlas.stamp_of(name) for name in ("Box.png", "", None)], ["", "", ""])

    def test_a_packed_image_keeps_its_size(self):
        for kind, tile in ShadowAtlas.KINDS.items():
            with self.subTest(kind=kind):
                stamps = tile.packed("a.png", "b.png", (1, 1, 0, 0), (0, 32, 64, 96))
                self.assertEqual(tile.size_of(self._read(stamps)), 32)
                self.assertIsNone(tile.size_of(self._read({**stamps, **tile.cleared()})))
                self.assertIsNone(tile.size_of(self._read({tile.atlas: "b.png"})))

    def test_a_plane_out_of_the_atlas_reads_the_whole_tile(self):
        for kind, tile in ShadowAtlas.KINDS.items():
            with self.subTest(kind=kind):
                self.assertEqual(tile.rect_of(self._read({})), [1.0, 1.0, 0.0, 0.0])
                packed = tile.packed("a.png", "b.png", (0.5, 0.5, 0.5, 0.5), (0, 1, 0, 1))
                out = {**packed, **tile.cleared()}
                self.assertEqual(ShadowAtlas.sampled(self._read(out)), {})
                self.assertEqual(tile.rect_of(self._read(out)), [1.0, 1.0, 0.0, 0.0])
                self.assertEqual(out[tile.texture], "a.png", "it keeps its own image")

    def test_a_map_read_by_texel_is_never_inset(self):
        tiles = {"a": np.full((8, 8, 4), 9, np.uint8), "b": np.full((8, 8, 4), 7, np.uint8)}
        _, rects, _ = ShadowAtlas.KINDS["horizon"].pack(tiles)
        self.assertEqual(rects["a"], (0.5, 1.0, 0.0, 0.0))
        _, rects, _ = ShadowAtlas.KINDS["projected"].pack(tiles)
        self.assertLess(rects["a"][0], 0.5)
        _, rects, _ = ShadowAtlas.KINDS["projected"].pack(tiles, gutter=0)
        self.assertEqual(rects["a"], (0.5, 1.0, 0.0, 0.0))

    def test_a_uv_moves_from_one_rect_to_the_next(self):
        first, second = (0.5, 0.25, 0.5, 0.75), (0.1, 0.2, 0.3, 0.4)
        whole = (1.0, 1.0, 0.0, 0.0)
        for corner, unit in zip(ShadowAtlas.uv_corners(first), ShadowAtlas.uv_corners(whole)):
            self.assertEqual(ShadowAtlas.remap_uv(unit, whole, first), corner)
            np.testing.assert_allclose(ShadowAtlas.remap_uv(corner, first, whole), unit)
        np.testing.assert_allclose(
            ShadowAtlas.remap_uv((1.0, 1.0), first, second), (0.4, 0.6)
        )
        self.assertEqual(ShadowAtlas.remap_uv((3.0, 3.0), (0, 0, 0, 0), second), (0.3, 0.4))


if __name__ == "__main__":
    unittest.main(verbosity=2)

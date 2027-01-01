#!/usr/bin/python
# coding=utf-8
"""
Unit tests for pythontk ImgUtils.

Comprehensive edge case coverage for:
- Image creation and manipulation
- Resize, save, load operations
- Map type detection and filtering
- Channel operations (invert, etc.)
- Normal map conversions (DX <-> GL)
- Color operations (mask, fill, replace)
- Mode conversions

Run with:
    python -m pytest test_img.py -v
    python test_img.py
"""

import ast
import io
import os
import struct
import subprocess
import sys
import unittest
import shutil
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

from pythontk import (
    FileUtils,
    ImageCheck,
    ImageLimits,
    ImgUtils,
    MapFactory as TextureMapFactory,
    TempArtifacts,
    TestSandbox,
)
from pythontk.img_utils._img_utils import ImageFormat
from pythontk.core_utils.engines.textures.map_optimizer import MapOptimizer

from conftest import BaseTestCase, hard_edge_normal_map, unit_length_error

try:
    import cv2  # noqa: F401

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

REPO_ROOT = Path(__file__).resolve().parents[1]


class ImgTest(BaseTestCase):
    """Image utilities test class with comprehensive edge case coverage."""

    # Class-level test images
    im_h = ImgUtils.create_image("RGB", (1024, 1024), (0, 0, 0))
    im_n = ImgUtils.create_image("RGB", (1024, 1024), (127, 127, 255))

    @classmethod
    def setUpClass(cls):
        # Generated into a throwaway dir: this used to rmtree and regenerate the
        # TRACKED test_files/imgtk_test/ (rewriting im_h.png & co. every run, and
        # as im_H.png on a case-sensitive FS, which test_file then tripped on).
        fixtures = TempArtifacts("pythontk_imgtest", policy="scoped")
        cls.addClassCleanup(fixtures.cleanup)  # runs even if setup fails below
        cls.test_dir = fixtures.dir_path()

        # Create base images
        cls.im_h.save(os.path.join(cls.test_dir, "im_H.png"))
        cls.im_n.save(os.path.join(cls.test_dir, "im_N.png"))

        # Create other expected images
        ImgUtils.create_image("RGB", (1024, 1024), (255, 0, 0)).save(
            os.path.join(cls.test_dir, "im_Base_color.png")
        )
        # Create 16-bit height map
        ImgUtils.create_image("I;16", (1024, 1024), 32767).save(
            os.path.join(cls.test_dir, "im_Height_16.png")
        )
        # Create 8-bit height map
        ImgUtils.create_image("L", (1024, 1024), 128).save(
            os.path.join(cls.test_dir, "im_Height_8.png")
        )
        # Create grayscale AO map (L mode)
        ImgUtils.create_image("L", (1024, 1024), 128).save(
            os.path.join(cls.test_dir, "im_Mixed_AO_L.png")
        )
        ImgUtils.create_image("RGB", (1024, 1024), (128, 128, 255)).save(
            os.path.join(cls.test_dir, "im_Normal_DirectX.png")
        )
        ImgUtils.create_image("RGB", (1024, 1024), (128, 128, 255)).save(
            os.path.join(cls.test_dir, "im_Normal_OpenGL.png")
        )

    # -------------------------------------------------------------------------
    # Image Creation Tests
    # -------------------------------------------------------------------------

    def test_create_image_basic(self):
        """Test create_image creates images with correct properties."""
        img = ImgUtils.create_image("RGB", (1024, 1024), (0, 0, 0))
        self.assertEqual(img.tobytes(), self.im_h.tobytes())

    def test_get_image_size_header_parse(self):
        """get_image_size reads (width, height) from the JPEG/PNG header with the
        stdlib alone (no PIL) — the path Metashape's bundled Python relies on.
        Non-square sizes catch any width/height transpose."""
        # Use a private temp dir — must not pollute the shared imgtk fixture dir
        # (test_get_images_all globs "*" there and would choke on bad.bin).
        with tempfile.TemporaryDirectory() as tmp:
            png = os.path.join(tmp, "size_probe.png")
            jpg = os.path.join(tmp, "size_probe.jpg")
            ImgUtils.create_image("RGB", (800, 600), (10, 20, 30)).save(png, "PNG")
            ImgUtils.create_image("RGB", (640, 480), (10, 20, 30)).save(jpg, "JPEG")
            # stdlib-only header parse, right (width, height) order
            self.assertEqual(ImgUtils._image_size_from_header(png), (800, 600))
            self.assertEqual(ImgUtils._image_size_from_header(jpg), (640, 480))
            # public API agrees
            self.assertEqual(ImgUtils.get_image_size(png), (800, 600))
            self.assertEqual(ImgUtils.get_image_size(jpg), (640, 480))
            # garbage -> None, never raises
            bad = os.path.join(tmp, "bad.bin")
            with open(bad, "wb") as f:
                f.write(b"not an image")
            self.assertIsNone(ImgUtils._image_size_from_header(bad))
            self.assertIsNone(ImgUtils.get_image_size(bad))

    def test_the_header_parse_reads_tga_and_dds(self):
        """The common game formats too: an interpreter with no PIL (Blender's)
        otherwise sizes a TGA or DDS map by decoding the whole image."""
        import struct

        with tempfile.TemporaryDirectory() as tmp:
            tga = os.path.join(tmp, "size_probe.tga")
            ImgUtils.create_image("RGBA", (320, 200), (1, 2, 3, 4)).save(tga, "TGA")
            self.assertEqual(ImgUtils._image_size_from_header(tga), (320, 200))
            dds = os.path.join(tmp, "size_probe.dds")
            with open(dds, "wb") as f:  # "DDS ", size 124, flags, height, width
                f.write(b"DDS " + struct.pack("<IIII", 124, 0x1007, 256, 512))
                f.write(b"\0" * 108)
            self.assertEqual(ImgUtils._image_size_from_header(dds), (512, 256))
            # No signature to go on: a .tga that fails the header's own sanity
            # is refused, never read as a size.
            fake = os.path.join(tmp, "fake.tga")
            with open(fake, "wb") as f:
                f.write(b"not an image at all")
            self.assertIsNone(ImgUtils._image_size_from_header(fake))

    @staticmethod
    def _exr_header(data_window, *, before=()):
        """An OpenEXR header: magic, version, *before* attributes, then dataWindow."""
        import struct

        def attr(name, type_name, value):
            return (
                name + b"\0" + type_name + b"\0" + struct.pack("<i", len(value)) + value
            )

        blob = b"\x76\x2f\x31\x01" + struct.pack("<I", 2)
        for name, type_name, value in before:
            blob += attr(name, type_name, value)
        blob += attr(b"dataWindow", b"box2i", struct.pack("<iiii", *data_window))
        return blob + b"\0"

    def test_the_header_parse_reads_exr_and_radiance_hdr(self):
        """HDR formats too: PIL reads neither, so without this an EXR or .hdr
        environment map had no size at all -- the HDR manager needs its aspect
        to tell a 2:1 latlong from a square lightmap."""
        with tempfile.TemporaryDirectory() as tmp:
            exr = os.path.join(tmp, "env.exr")
            with open(exr, "wb") as f:
                # A window not at the origin, behind a large attribute the parse
                # must seek past rather than read (Arnold stamps render metadata).
                f.write(
                    self._exr_header(
                        (-10, 5, 2037, 1028),
                        before=[(b"comments", b"string", b"x" * 70000)],
                    )
                )
            self.assertEqual(ImgUtils._image_size_from_header(exr), (2048, 1024))
            self.assertEqual(ImgUtils.get_image_size(exr), (2048, 1024))

            no_window = os.path.join(tmp, "no_window.exr")
            with open(no_window, "wb") as f:
                f.write(b"\x76\x2f\x31\x01" + b"\x02\0\0\0" + b"\0")
            self.assertIsNone(ImgUtils._image_size_from_header(no_window))

            hdr = os.path.join(tmp, "env.hdr")
            with open(hdr, "wb") as f:
                f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 512 +X 1024\n")
            self.assertEqual(ImgUtils._image_size_from_header(hdr), (1024, 512))
            # Rotated storage lists X first; each value belongs to its axis.
            rotated = os.path.join(tmp, "rotated.hdr")
            with open(rotated, "wb") as f:
                f.write(b"#?RGBE\n\n+X 300 -Y 100\n")
            self.assertEqual(ImgUtils._image_size_from_header(rotated), (300, 100))
            unended = os.path.join(tmp, "unended.hdr")
            with open(unended, "wb") as f:
                f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n")
            self.assertIsNone(ImgUtils._image_size_from_header(unended))
            # CRLF is not a Radiance header per the format. Size and integrity
            # check read it through ONE parse, so they agree: the sizer used to
            # size it (8, 4) while the check refused it.
            crlf = os.path.join(tmp, "crlf.hdr")
            with open(crlf, "wb") as f:
                f.write(
                    b"#?RADIANCE\r\nFORMAT=32-bit_rle_rgbe\r\n\r\n-Y 4 +X 8\r\n"
                    + b"\x10" * 128
                )
            self.assertIsNone(ImgUtils._image_size_from_header(crlf))
            self.assertEqual(
                ImgUtils.validate_image_integrity(crlf), (False, "incomplete header")
            )

    @staticmethod
    def _exr_channels(*channels):
        """An EXR ``channels`` (chlist) attribute: ``(name, pixel type)`` pairs,
        pixel type 0 uint / 1 half / 2 float."""
        import struct

        value = b"".join(
            name + b"\0" + struct.pack("<iB3xii", kind, 0, 1, 1)
            for name, kind in channels
        )
        return (b"channels", b"chlist", value + b"\0")

    def test_get_image_mode_reads_the_layout_without_decoding(self):
        """The channel layout a texture table shows beside its size: PIL's
        mode name where PIL reads the file (a lazy open, header only), the
        EXR ``channels`` header and Radiance's fixed RGB float where it does
        not -- the lightmaps are EXR. Added: 2026-10-04
        """
        with tempfile.TemporaryDirectory() as tmp:
            for mode, ext in (("RGBA", "png"), ("RGB", "jpg"), ("L", "png")):
                path = os.path.join(tmp, f"{mode}.{ext}")
                ImgUtils.create_image(mode, (8, 4), 0).save(path)
                self.assertEqual(ImgUtils.get_image_mode(path), mode, path)

            def exr(name, *channels):
                path = os.path.join(tmp, name)
                with open(path, "wb") as f:
                    f.write(
                        self._exr_header(
                            (0, 0, 7, 3),
                            before=[
                                (b"comments", b"string", b"x" * 5000),
                                self._exr_channels(*channels),
                            ],
                        )
                    )
                return path

            # EXR lists channels alphabetically; the mode reads in RGBA order.
            half = exr("half.exr", (b"B", 1), (b"G", 1), (b"R", 1))
            self.assertEqual(ImgUtils.get_image_mode(half), "RGB;16F")
            full = exr("full.exr", (b"A", 2), (b"B", 2), (b"G", 2), (b"R", 2))
            self.assertEqual(ImgUtils.get_image_mode(full), "RGBA;32F")
            luma = exr("luma.exr", (b"Y", 1))
            self.assertEqual(ImgUtils.get_image_mode(luma), "L;16F")
            layered = exr("aov.exr", (b"diffuse.R", 1), (b"spec.R", 1))
            self.assertEqual(ImgUtils.get_image_mode(layered), "2ch;16F")
            no_list = os.path.join(tmp, "no_list.exr")
            with open(no_list, "wb") as f:
                f.write(self._exr_header((0, 0, 7, 3)))
            self.assertIsNone(ImgUtils.get_image_mode(no_list))

            hdr = os.path.join(tmp, "env.hdr")
            with open(hdr, "wb") as f:
                f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n")
            self.assertEqual(ImgUtils.get_image_mode(hdr), "RGB;32F")

            bad = os.path.join(tmp, "bad.bin")
            with open(bad, "wb") as f:
                f.write(b"not an image")
            self.assertIsNone(ImgUtils.get_image_mode(bad))
            self.assertIsNone(ImgUtils.get_image_mode(os.path.join(tmp, "gone.png")))

    def test_texture_facts_reads_only_what_is_asked(self):
        """A texture table's optional columns: each fact read only when its
        column shows, a tile set summed / sized by its first tile, and an
        online-only placeholder never opened. Added: 2026-10-04"""
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            for tile in (1001, 1002):
                ImgUtils.create_image("RGBA", (16, 8), 0).save(
                    os.path.join(tmp, f"rock.{tile}.png")
                )
            pattern = os.path.join(tmp, "rock.<UDIM>.png")
            tile_bytes = os.path.getsize(os.path.join(tmp, "rock.1001.png"))

            with mock.patch.object(ImgUtils, "get_image_mode") as mode:
                facts = ImgUtils.texture_facts(pattern, ("bytes",))
            mode.assert_not_called()
            self.assertEqual(facts["tiles"], 2)
            self.assertEqual(
                facts["bytes"],
                tile_bytes + os.path.getsize(os.path.join(tmp, "rock.1002.png")),
            )
            self.assertNotIn("mode", facts)

            facts = ImgUtils.texture_facts(pattern, ("dimensions", "mode"))
            self.assertEqual((facts["dimensions"], facts["mode"]), ((16, 8), "RGBA"))

            self.assertEqual(ImgUtils.texture_facts(os.path.join(tmp, "x.png")), {})

            single = os.path.join(tmp, "flat.png")
            ImgUtils.create_image("RGB", (4, 4), 0).save(single)
            with (
                mock.patch.object(FileUtils, "is_cloud_placeholder", return_value=True),
                mock.patch.object(ImgUtils, "get_image_size") as sizer,
            ):
                facts = ImgUtils.texture_facts(single)
            sizer.assert_not_called()
            self.assertTrue(facts["online_only"])
            self.assertIsNone(facts["dimensions"])
            self.assertGreater(facts["bytes"], 0, "a stat downloads nothing")

    def test_is_environment_map_by_shape_and_name(self):
        """An HDR picker's filter over a folder that also holds baked lightmaps
        (a production sourceimages held 72, every one square). Sandboxed: the
        name half reads the convention, which a developer may have edited."""
        with TestSandbox.user_config(), tempfile.TemporaryDirectory() as tmp:

            def exr(name, size):
                path = os.path.join(tmp, name)
                with open(path, "wb") as f:
                    f.write(self._exr_header((0, 0, size[0] - 1, size[1] - 1)))
                return path

            env = exr("workshop_8k.exr", (2048, 1024))
            pano = exr("skyDome.exr", (4096, 2004))  # 2.044: Maya's own
            lightmap = exr("ROOM_ENV_Lightmap_12.exr", (256, 256))
            texture = exr("crate.exr", (512, 512))
            wide_lightmap = exr("desk_LightMap.LIGHT_A.exr", (2048, 1024))

            self.assertTrue(ImgUtils.is_equirectangular(env))
            self.assertTrue(ImgUtils.is_equirectangular(pano))
            self.assertFalse(ImgUtils.is_equirectangular(texture))
            self.assertIsNone(ImgUtils.is_equirectangular(os.path.join(tmp, "x.hdr")))

            self.assertTrue(ImgUtils.is_environment_map(env))
            self.assertTrue(ImgUtils.is_environment_map(pano))
            for path in (lightmap, texture, wide_lightmap):
                with self.subTest(path=os.path.basename(path)):
                    self.assertFalse(ImgUtils.is_environment_map(path))
            # Each filter switches off on its own.
            self.assertTrue(ImgUtils.is_environment_map(texture, latlong_only=False))
            self.assertTrue(
                ImgUtils.is_environment_map(wide_lightmap, skip_lightmaps=False)
            )
            # Square AND lightmap-named: either filter alone still hides it.
            self.assertFalse(ImgUtils.is_environment_map(lightmap, latlong_only=False))
            self.assertFalse(
                ImgUtils.is_environment_map(lightmap, skip_lightmaps=False)
            )
            # Unknown size is never a false reject.
            self.assertTrue(ImgUtils.is_environment_map(os.path.join(tmp, "x.hdr")))

    def test_is_equirectangular_never_reads_an_online_only_file(self):
        """Even a header read makes the sync client download the whole image --
        100 MB per HDR on every dropdown open."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "crate.exr")
            with open(path, "wb") as f:
                f.write(self._exr_header((0, 0, 511, 511)))
            with (
                mock.patch.object(FileUtils, "is_cloud_placeholder", return_value=True),
                mock.patch.object(ImgUtils, "get_image_size") as sizer,
            ):
                self.assertIsNone(ImgUtils.is_equirectangular(path))
                self.assertTrue(ImgUtils.is_environment_map(path))
            sizer.assert_not_called()

    def test_is_equirectangular_rereads_a_rewritten_file(self):
        """Sizes are cached per file version, not per path."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "env.exr")
            with open(path, "wb") as f:
                f.write(self._exr_header((0, 0, 511, 511)))
            self.assertFalse(ImgUtils.is_equirectangular(path))
            with open(path, "wb") as f:  # a different byte size: a new version
                f.write(
                    self._exr_header(
                        (0, 0, 1023, 511), before=[(b"owner", b"string", b"me")]
                    )
                )
            self.assertTrue(ImgUtils.is_equirectangular(path))

    @unittest.skipUnless(HAS_CV2, "cv2 not installed")
    def test_the_header_parse_reads_an_exr_cv2_wrote(self):
        """The lightmap baker writes its EXRs through cv2 -- a real header."""
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        import cv2

        with tempfile.TemporaryDirectory() as tmp:
            exr = os.path.join(tmp, "desk_Lightmap.exr")
            img = np.zeros((96, 160, 3), np.float32)
            if not cv2.imwrite(
                exr, img, [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF]
            ):
                self.skipTest("cv2 built without OpenEXR write support")
            self.assertEqual(ImgUtils.get_image_size(exr), (160, 96))

    def test_create_image_rgb(self):
        """Test create_image with RGB mode."""
        img = ImgUtils.create_image("RGB", (100, 100), (255, 0, 0))
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(img.size, (100, 100))

    def test_create_image_rgba(self):
        """Test create_image with RGBA mode."""
        img = ImgUtils.create_image("RGBA", (100, 100), (255, 0, 0, 128))
        self.assertEqual(img.mode, "RGBA")
        self.assertEqual(img.size, (100, 100))

    def test_create_image_grayscale(self):
        """Test create_image with grayscale mode."""
        img = ImgUtils.create_image("L", (100, 100), 128)
        self.assertEqual(img.mode, "L")
        self.assertEqual(img.size, (100, 100))

    def test_create_image_1x1(self):
        """Test create_image with 1x1 pixel (smallest possible)."""
        img = ImgUtils.create_image("RGB", (1, 1), (128, 128, 128))
        self.assertEqual(img.size, (1, 1))

    def test_create_image_large(self):
        """Test create_image with large dimensions."""
        img = ImgUtils.create_image("RGB", (4096, 4096), (0, 0, 0))
        self.assertEqual(img.size, (4096, 4096))

    def test_create_image_non_square(self):
        """Test create_image with non-square dimensions."""
        img = ImgUtils.create_image("RGB", (100, 200), (0, 0, 0))
        self.assertEqual(img.size, (100, 200))

    # -------------------------------------------------------------------------
    # Resize Tests
    # -------------------------------------------------------------------------

    def test_resize_image_basic(self):
        """Test resize_image changes image dimensions."""
        resized = ImgUtils.resize_image(self.im_h, 32, 32)
        self.assertEqual(resized.size, (32, 32))

    def test_resize_image_upscale(self):
        """Test resize_image upscaling."""
        small = ImgUtils.create_image("RGB", (32, 32), (0, 0, 0))
        resized = ImgUtils.resize_image(small, 128, 128)
        self.assertEqual(resized.size, (128, 128))

    def test_resize_image_downscale(self):
        """Test resize_image downscaling."""
        large = ImgUtils.create_image("RGB", (512, 512), (0, 0, 0))
        resized = ImgUtils.resize_image(large, 64, 64)
        self.assertEqual(resized.size, (64, 64))

    def test_resize_image_non_square(self):
        """Test resize_image to non-square."""
        resized = ImgUtils.resize_image(self.im_h, 100, 50)
        self.assertEqual(resized.size, (100, 50))

    def test_resize_image_to_1x1(self):
        """Test resize_image to minimum size."""
        resized = ImgUtils.resize_image(self.im_h, 1, 1)
        self.assertEqual(resized.size, (1, 1))

    def test_resize_image_normal_map_keeps_unit_length(self):
        """A plain 8-bit Lanczos clips its overshoot at a hard crease and
        bends those normals; ``normal_map=True`` resamples in float and
        renormalizes, so every texel decodes to a unit vector."""
        source = hard_edge_normal_map((64, 64))
        self.assertGreater(
            unit_length_error(ImgUtils.resize_image(source, 27, 27)), 0.1
        )
        resized = ImgUtils.resize_image(source, 27, 27, normal_map=True)
        self.assertEqual(resized.size, (27, 27))
        self.assertEqual(resized.mode, "RGB")
        self.assertLess(unit_length_error(resized), 0.01)

    def test_pot_and_mips_renormalize_a_normal_map_when_told(self):
        """ensure_pot and generate_mipmaps take resize_image's normal_map.
        Bug: neither could be told, so a normal map's texels came back off
        unit length. Fixed: 2026-12-04"""
        source = hard_edge_normal_map((48, 48))  # rounds to 64
        self.assertGreater(unit_length_error(ImgUtils.ensure_pot(source)), 0.1)
        pot = ImgUtils.ensure_pot(source, normal_map=True)
        self.assertEqual(pot.size, (64, 64))
        self.assertLess(unit_length_error(pot), 0.01)
        for level in ImgUtils.generate_mipmaps(source, normal_map=True)[1:]:
            self.assertLess(unit_length_error(level), 0.01, level.size)

    def test_resize_image_normal_map_keeps_alpha(self):
        source = hard_edge_normal_map((64, 64), mode="RGBA")
        resized = ImgUtils.resize_image(source, 27, 27, normal_map=True)
        self.assertEqual(resized.mode, "RGBA")
        self.assertLess(unit_length_error(resized), 0.01)
        self.assertEqual(resized.getchannel("A").getextrema(), (200, 200))

    def test_resize_image_normal_map_leaves_non_normals_to_the_plain_resize(self):
        """A map whose texels are not outward unit vectors (a mislabelled
        colour map, a two-channel XY map) has no length to restore, so the
        flag changes nothing for it."""
        # Blue-biased noise: its MEDIAN length is ~1 and its Z points out, so
        # only a per-texel unit-length test tells it from a normal map.
        texels = np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        texels[..., 2] = np.random.default_rng(8).integers(160, 256, (64, 64))
        colour = Image.fromarray(texels)
        xy_only = hard_edge_normal_map((64, 64))
        xy_only = Image.merge("RGB", (*xy_only.split()[:2], Image.new("L", (64, 64))))
        for image in (colour, xy_only, colour.convert("L")):
            with self.subTest(mode=image.mode):
                self.assertEqual(
                    ImgUtils.resize_image(image, 27, 27, normal_map=True).tobytes(),
                    ImgUtils.resize_image(image, 27, 27).tobytes(),
                )

    # -------------------------------------------------------------------------
    # Save/Load Tests
    # -------------------------------------------------------------------------

    def test_save_image_file(self):
        """Test save_image writes image to disk."""
        path_h = os.path.join(self.test_dir, "im_h.png")
        path_n = os.path.join(self.test_dir, "im_n.png")
        result_h = ImgUtils.save_image(self.im_h, path_h)
        result_n = ImgUtils.save_image(self.im_n, path_n)
        self.assertIsNone(result_h)
        self.assertIsNone(result_n)

    def test_save_image_overwrites(self):
        """Test save_image can overwrite existing files."""
        path = os.path.join(self.test_dir, "im_h.png")
        img1 = ImgUtils.create_image("RGB", (100, 100), (255, 0, 0))
        ImgUtils.save_image(img1, path)
        img2 = ImgUtils.create_image("RGB", (100, 100), (0, 255, 0))
        result = ImgUtils.save_image(img2, path)
        self.assertIsNone(result)

    # -------------------------------------------------------------------------
    # get_images Tests
    # -------------------------------------------------------------------------

    def test_get_images_pattern(self):
        """Test get_images finds images by pattern."""
        images = ImgUtils.get_images(self.test_dir, "*Normal*")
        expected = [
            os.path.join(self.test_dir, "im_Normal_DirectX.png"),
            os.path.join(self.test_dir, "im_Normal_OpenGL.png"),
        ]
        # Normalize paths for comparison
        found = sorted([os.path.normpath(p) for p in images.keys()])
        expected = sorted([os.path.normpath(p) for p in expected])
        self.assertEqual(found, expected)

    def test_get_images_all(self):
        """Test get_images with wildcard to get all images."""
        images = ImgUtils.get_images(self.test_dir, "*")
        self.assertGreater(len(images), 0)

    def test_get_images_no_match(self):
        """Test get_images with pattern that matches nothing."""
        images = ImgUtils.get_images(self.test_dir, "*NonexistentPattern*")
        self.assertEqual(len(images), 0)

    # -------------------------------------------------------------------------
    # Map Type Resolution Tests
    # -------------------------------------------------------------------------

    def test_resolve_map_type_height(self):
        """Test resolve_map_type identifies height maps."""
        self.assertEqual(
            TextureMapFactory.resolve_map_type(os.path.join(self.test_dir, "im_H.png")),
            "Height",
        )
        self.assertEqual(
            TextureMapFactory.resolve_map_type(
                os.path.join(self.test_dir, "im_H.png"), key=False
            ),
            "H",
        )

    def test_resolve_map_type_normal(self):
        """Test resolve_map_type identifies normal maps."""
        self.assertEqual(
            TextureMapFactory.resolve_map_type(os.path.join(self.test_dir, "im_N.png")),
            "Normal",
        )
        self.assertEqual(
            TextureMapFactory.resolve_map_type(
                os.path.join(self.test_dir, "im_N.png"), key=False
            ),
            "N",
        )

    def test_resolve_map_type_unknown(self):
        """Test resolve_map_type with unknown map type."""
        result = TextureMapFactory.resolve_map_type("random_file.png")
        # Should return None or empty for unknown types
        self.assertTrue(result is None or result == "")

    def test_resolve_map_type_prefers_longest_alias(self):
        """resolve_map_type(key=False) must prefer the longest alias match.

        Regression: previously returned 'AO' for 'Cart_Mixed_AO.png' because
        'AO' iterated before 'Mixed_AO' in the aliases list. Output round-trip
        through resolve_texture_filename then dropped 'Mixed_'.
        """
        self.assertEqual(
            TextureMapFactory.resolve_map_type("Cart_Mixed_AO.png", key=False),
            "Mixed_AO",
        )
        self.assertEqual(
            TextureMapFactory.resolve_map_type("Cart_AmbientOcclusion.PNG", key=False),
            "AmbientOcclusion",
        )

    def test_resolve_map_type_requires_underscore_boundary(self):
        """resolve_map_type(key=False) must not match mid-word.

        Regression: 'diffuse_cube.dds' returned 'E' because filename ends in 'e'
        and 'E' is an Emissive alias. 'ibl_brdf_lut.dds' returned 'lut' via the
        fallback path. Both should return None now.
        """
        for fn in ("diffuse_cube.dds", "specular_cube.dds", "ibl_brdf_lut.dds"):
            self.assertIsNone(
                TextureMapFactory.resolve_map_type(fn, key=False),
                f"expected None for {fn}",
            )

    def test_resolve_map_type_preserves_filename_case(self):
        """The returned alias must match the case in the filename, not the
        canonical alias case in the registry, so re-saving doesn't rename."""
        self.assertEqual(
            TextureMapFactory.resolve_map_type("foo_Base_color.png", key=False),
            "Base_color",
        )

    def test_resolve_texture_filename_preserves_when_map_type_empty(self):
        """When the resolver can't identify a map type, resolve_texture_filename
        must NOT synthesize a renamed path — it should round-trip the original.
        """
        for fn in ("diffuse_cube.dds", "ibl_brdf_lut.dds", "random_file.png"):
            out = TextureMapFactory.resolve_texture_filename(fn, "")
            self.assertEqual(os.path.basename(out), fn)
            out_none = TextureMapFactory.resolve_texture_filename(fn, None or "")
            self.assertEqual(os.path.basename(out_none), fn)

    def test_resolve_map_type_validate_is_case_insensitive(self):
        """validate= must accept filename-cased results.

        Regression: after switching key=False to return filename-cased aliases,
        validate compared against canonical-case registry entries and raised
        ValueError on perfectly valid files with lowercase names.
        """
        # Lowercase filename — alias is "Normal_DirectX" canonically.
        result = TextureMapFactory.resolve_map_type(
            "asset_normal_directx.png", key=False, validate="Normal_DirectX"
        )
        self.assertEqual(result, "normal_directx")
        # Should not raise.
        TextureMapFactory.resolve_map_type(
            "asset_Normal.png", key=False, validate="Normal"
        )
        # Genuinely invalid type still raises.
        with self.assertRaises(ValueError):
            TextureMapFactory.resolve_map_type(
                "asset_Roughness.png", key=False, validate="Normal"
            )

    def test_resolve_texture_filename_round_trip_preserves_suffix_exact(self):
        """End-to-end: detect alias from filename, pass it back to
        resolve_texture_filename. Output filename must equal input.
        """
        cases = [
            "Cart_Mixed_AO.png",
            "Cart_AmbientOcclusion.PNG",
            "foo_Base_color.png",
            "asset_Roughness.png",
        ]
        for fn in cases:
            rt = TextureMapFactory.resolve_map_type(fn, key=False)
            self.assertIsNotNone(rt, f"resolver dropped suffix for {fn}")
            out = TextureMapFactory.resolve_texture_filename(fn, rt)
            self.assertEqual(
                os.path.basename(out),
                fn,
                f"round-trip changed filename: {fn} -> {os.path.basename(out)}",
            )

    # -------------------------------------------------------------------------
    # Filter Images By Type Tests
    # -------------------------------------------------------------------------

    def test_filter_images_by_type_height(self):
        """Test filter_images_by_type filters by texture type."""
        files = FileUtils.get_dir_contents(self.test_dir)
        filtered = TextureMapFactory.filter_images_by_type(files, "Height")
        expected = ["im_H.png"]
        # Sort for comparison
        self.assertEqual(sorted(filtered), sorted(expected))

    def test_filter_images_by_type_empty_list(self):
        """Test filter_images_by_type with empty list."""
        result = TextureMapFactory.filter_images_by_type([], "Height")
        self.assertEqual(result, [])

    def test_filter_images_by_type_no_match(self):
        """Test filter_images_by_type when no images match."""
        result = TextureMapFactory.filter_images_by_type(["random.txt"], "Height")
        self.assertEqual(result, [])

    # -------------------------------------------------------------------------
    # Sort Images By Type Tests
    # -------------------------------------------------------------------------

    def test_sort_images_by_type_list(self):
        """Test sort_images_by_type groups images by texture type."""
        self.assertEqual(
            TextureMapFactory.sort_images_by_type(
                [("im_H.png", "<im_h>"), ("im_N.png", "<im_n>")]
            ),
            {
                "Height": [("im_H.png", "<im_h>")],
                "Normal": [("im_N.png", "<im_n>")],
            },
        )

    def test_sort_images_by_type_dict(self):
        """Test sort_images_by_type with dict input."""
        self.assertEqual(
            TextureMapFactory.sort_images_by_type(
                {"im_H.png": "<im_h>", "im_N.png": "<im_n>"}
            ),
            {
                "Height": [("im_H.png", "<im_h>")],
                "Normal": [("im_N.png", "<im_n>")],
            },
        )

    def test_sort_images_by_type_empty(self):
        """Test sort_images_by_type with empty input."""
        result = TextureMapFactory.sort_images_by_type([])
        self.assertEqual(result, {})

    # -------------------------------------------------------------------------
    # Contains Map Types Tests
    # -------------------------------------------------------------------------

    def test_contains_map_types_list(self):
        """Test contains_map_types with list input."""
        self.assertTrue(
            TextureMapFactory.contains_map_types([("im_H.png", "<im_h>")], "Height")
        )

    def test_contains_map_types_dict(self):
        """Test contains_map_types with dict input."""
        self.assertTrue(
            TextureMapFactory.contains_map_types(
                {"im_H.png": "<im_h>", "im_N.png": "<im_n>"}, "Height"
            )
        )

    def test_contains_map_types_sorted_dict(self):
        """Test contains_map_types with pre-sorted dict."""
        self.assertTrue(
            TextureMapFactory.contains_map_types(
                {"Height": [("im_H.png", "<im_h>")]}, "Height"
            )
        )

    def test_contains_map_types_multiple(self):
        """Test contains_map_types with multiple types."""
        self.assertTrue(
            TextureMapFactory.contains_map_types(
                {"Height": [("im_H.png", "<im_h>")]}, ["Height", "Normal"]
            )
        )

    def test_contains_map_types_not_found(self):
        """Test contains_map_types when type not present."""
        self.assertFalse(
            TextureMapFactory.contains_map_types([("im_H.png", "<im_h>")], "Roughness")
        )

    # -------------------------------------------------------------------------
    # Is Normal Map Tests
    # -------------------------------------------------------------------------

    def test_is_normal_map_false(self):
        """Test is_normal_map returns False for non-normal maps."""
        self.assertFalse(TextureMapFactory.is_normal_map("im_H.png"))

    def test_is_normal_map_true(self):
        """Test is_normal_map returns True for normal maps."""
        self.assertTrue(TextureMapFactory.is_normal_map("im_N.png"))

    def test_is_normal_map_explicit_name(self):
        """Test is_normal_map with explicit normal map name."""
        self.assertTrue(TextureMapFactory.is_normal_map("texture_Normal.png"))

    def test_is_normal_map_directx(self):
        """Test is_normal_map with DirectX normal map."""
        self.assertTrue(TextureMapFactory.is_normal_map("im_Normal_DirectX.png"))

    def test_is_normal_map_opengl(self):
        """Test is_normal_map with OpenGL normal map."""
        self.assertTrue(TextureMapFactory.is_normal_map("im_Normal_OpenGL.png"))

    # -------------------------------------------------------------------------
    # Channel Operations Tests
    # -------------------------------------------------------------------------

    def test_invert_channels_green(self):
        """Test invert_channels inverts green channel."""
        result = ImgUtils.invert_channels(self.im_n, "g")
        channel = result.getchannel("G")
        self.assertEqual(channel.mode, "L")

    def test_invert_channels_red(self):
        """Test invert_channels inverts red channel."""
        result = ImgUtils.invert_channels(self.im_n, "r")
        channel = result.getchannel("R")
        self.assertEqual(channel.mode, "L")

    def test_invert_channels_multiple(self):
        """Test invert_channels with multiple channels - preserves original mode."""
        result = ImgUtils.invert_channels(self.im_n, "rg")
        # The function preserves the original image mode (RGBA for PNG with alpha)
        self.assertIn(result.mode, ["RGB", "RGBA"])

    def test_invert_channels_la_targets_real_alpha(self):
        """Regression: invert_channels on an LA (grayscale+alpha) image must not
        raise KeyError 'A', and channels='A' must invert the true alpha band
        while leaving the luminance band untouched."""
        im = Image.new("LA", (4, 4), (100, 200))  # L=100, A=200
        result = ImgUtils.invert_channels(im, "A")
        self.assertEqual(result.mode, "LA")
        lum, alpha = result.split()
        self.assertEqual(lum.getpixel((0, 0)), 100)  # luminance untouched
        self.assertEqual(alpha.getpixel((0, 0)), 55)  # 255 - 200 inverted

    def test_srgb_to_linear_preserves_rgba_alpha(self):
        """Regression: sRGB->linear on an RGBA image must preserve the alpha
        channel instead of blowing it out to 255."""
        im = Image.new("RGBA", (4, 4), (128, 128, 128, 64))
        result = ImgUtils.srgb_to_linear(im)
        self.assertEqual(result.mode, "RGBA")
        self.assertEqual(result.getpixel((0, 0))[3], 64)

    def test_srgb_to_linear_reads_the_scale_by_type_not_by_value(self):
        """Integers are read at their full scale, floats as 0-1, alpha with
        them. Bug: the scale was guessed from the data's maximum, so an 8-bit
        map whose brightest value is 1 read as white, and a float one that
        overshoots 1 (a resample's ringing, a highlight) as 0-255 data: near
        black. Fixed: 2026-12-03"""
        dark = ImgUtils.srgb_to_linear(np.array([[0, 1]], np.uint8))
        self.assertLess(float(dark.max()), 0.001)
        over = ImgUtils.srgb_to_linear(np.array([0.5, 1.02], np.float32))
        self.assertAlmostEqual(float(over[0]), 0.21404, places=4)
        self.assertEqual(float(over[1]), 1.0)
        deep = ImgUtils.srgb_to_linear(np.array([65535], np.uint16))
        self.assertAlmostEqual(float(deep[0]), 1.0, places=5)
        rgba = ImgUtils.srgb_to_linear(np.array([[[255, 255, 255, 51]]], np.uint8))
        self.assertAlmostEqual(float(rgba[0, 0, 3]), 0.2, places=5)
        plain = ImgUtils.srgb_to_linear([255, 0, 0])
        self.assertAlmostEqual(float(plain[0]), 1.0, places=5)

    def test_gaussian_blur_preserves_float_array(self):
        """Regression: blurring a float numpy array in [0,1] must preserve its
        magnitude rather than truncating it to uint8 (all-zero) via the PIL path."""
        arr = np.full((16, 16), 0.7, np.float32)
        out = ImgUtils.gaussian_blur(arr, radius=2.0)
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(float(out.max()), 0.7, places=5)

    # -------------------------------------------------------------------------
    # Channel Swizzle Tests
    # -------------------------------------------------------------------------

    def test_swizzle_channels_dict_swaps(self):
        """A dict mapping swaps the named channels and preserves channel count."""
        im = ImgUtils.create_image("RGB", (4, 4), (10, 20, 30))
        result = ImgUtils.swizzle_channels(im, {"R": "B", "B": "R"})
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.getpixel((0, 0)), (30, 20, 10))

    def test_swizzle_channels_string_sets_output_count(self):
        """A string mapping's length drives the output mode; chars name sources."""
        im = ImgUtils.create_image("RGBA", (4, 4), (10, 20, 30, 40))
        # 'BGR' -> 3-channel output with red/blue swapped, alpha dropped.
        result = ImgUtils.swizzle_channels(im, "BGR")
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.getpixel((0, 0)), (30, 20, 10))

    def test_swizzle_channels_constant_fill(self):
        """Constants '0'/'1' fill a destination with black/white."""
        im = ImgUtils.create_image("RGBA", (4, 4), (10, 20, 30, 40))
        result = ImgUtils.swizzle_channels(im, {"A": "1"})
        self.assertEqual(result.mode, "RGBA")
        self.assertEqual(result.getpixel((0, 0)), (10, 20, 30, 255))

    def test_swizzle_channels_missing_source_resolves_white(self):
        """Pulling alpha from an RGB input (no alpha) resolves to white."""
        im = ImgUtils.create_image("RGB", (4, 4), (10, 20, 30))
        result = ImgUtils.swizzle_channels(im, "RGBA")
        self.assertEqual(result.mode, "RGBA")
        self.assertEqual(result.getpixel((0, 0)), (10, 20, 30, 255))

    def test_swizzle_channels_dict_adds_alpha_to_rgb(self):
        """A dict naming an 'A' destination promotes an RGB input to RGBA."""
        im = ImgUtils.create_image("RGB", (4, 4), (10, 20, 30))
        result = ImgUtils.swizzle_channels(im, {"A": "R"})
        self.assertEqual(result.mode, "RGBA")
        self.assertEqual(result.getpixel((0, 0)), (10, 20, 30, 10))

    def test_swizzle_channels_dict_rgb_untouched_alpha_stays_rgb(self):
        """A dict that doesn't name 'A' leaves an RGB input as RGB."""
        im = ImgUtils.create_image("RGB", (4, 4), (10, 20, 30))
        result = ImgUtils.swizzle_channels(im, {"R": "G"})
        self.assertEqual(result.mode, "RGB")

    def test_swizzle_channels_invalid_source_raises(self):
        """An unknown source token is rejected."""
        im = ImgUtils.create_image("RGB", (4, 4), (10, 20, 30))
        with self.assertRaises(ValueError):
            ImgUtils.swizzle_channels(im, {"R": "Z"})

    # -------------------------------------------------------------------------
    # Normal Map Conversion Tests
    # -------------------------------------------------------------------------

    def test_convert_normal_map_format_gl_to_dx(self):
        """Test convert_normal_map_format converts OpenGL to DirectX normal maps."""
        input_path = os.path.join(self.test_dir, "im_Normal_OpenGL.png")
        dx_path = TextureMapFactory.convert_normal_map_format(
            input_path, target_format="directx"
        )
        expected = os.path.join(self.test_dir, "im_Normal_DirectX.png")
        self.assertEqual(os.path.normpath(dx_path), os.path.normpath(expected))

    def test_convert_normal_map_format_dx_to_gl(self):
        """Test convert_normal_map_format converts DirectX to OpenGL normal maps."""
        input_path = os.path.join(self.test_dir, "im_Normal_DirectX.png")
        gl_path = TextureMapFactory.convert_normal_map_format(
            input_path, target_format="opengl"
        )
        expected = os.path.join(self.test_dir, "im_Normal_OpenGL.png")
        self.assertEqual(os.path.normpath(gl_path), os.path.normpath(expected))

    def test_convert_normal_map_format_keeps_the_source_spelling(self):
        """A non-canonical suffix must convert to its paired spelling.

        The two tests above use canonical names only, which sit at index 0 of
        both alias tuples — so they passed while the suffix was being paired by
        INDEX across two lists of different lengths. Any other spelling mapped to
        an unrelated alias (``im_NDX`` -> ``im_NRMGL``).
        """
        # Its own scratch dir, not the class fixture dir: the conversion writes a
        # sibling file per case, and `test_get_images_pattern` globs `*Normal*`
        # over the shared dir expecting exactly the two fixtures.
        artifacts = TempArtifacts(prefix="test_normal_spelling", policy="scoped")
        scratch = artifacts.dir_path()
        try:
            for src_suffix, target, expected_suffix in (
                ("NormalDX", "opengl", "NormalGL"),
                ("NDX", "opengl", "NGL"),
                ("Normal_DX", "opengl", "Normal_GL"),
                ("NormalGL", "directx", "NormalDX"),
                ("NGL", "directx", "NDX"),
            ):
                input_path = os.path.join(scratch, f"im_{src_suffix}.png")
                ImgUtils.save_image(
                    ImgUtils.create_image("RGB", (8, 8), (127, 127, 255)), input_path
                )
                out = TextureMapFactory.convert_normal_map_format(
                    input_path, target_format=target
                )
                expected = os.path.join(scratch, f"im_{expected_suffix}.png")
                self.assertEqual(
                    os.path.normpath(out),
                    os.path.normpath(expected),
                    f"{src_suffix} -> {target}",
                )
        finally:
            artifacts.cleanup()

    # -------------------------------------------------------------------------
    # Mask Tests
    # -------------------------------------------------------------------------

    def test_create_mask_from_background(self):
        """Test create_mask generates image masks from background color."""
        input_path = os.path.join(self.test_dir, "im_Base_color.png")
        bg = ImgUtils.get_background(input_path, "RGB")
        mask = ImgUtils.create_mask(input_path, bg)
        self.assertEqual(mask.mode, "L")

    def test_create_mask_from_image(self):
        """Test create_mask generates mask from another image."""
        input_path = os.path.join(self.test_dir, "im_Base_color.png")
        mask = ImgUtils.create_mask(
            input_path,
            input_path,
        )
        self.assertEqual(mask.mode, "L")

    def test_create_mask_non_square(self):
        """create_mask must handle non-square images (regression: corner
        indexing transposed numpy's row/column axes and raised IndexError)."""
        im = Image.new("RGB", (32, 8), (10, 20, 30))
        mask = ImgUtils.create_mask(im, (10, 20, 30))
        self.assertEqual(mask.mode, "L")
        self.assertEqual(mask.size, (32, 8))

    def test_create_mask_foreground_background(self):
        """Matched (mask-color) pixels go to background; the rest to foreground."""
        im = Image.new("RGB", (4, 4), (10, 20, 30))
        im.putpixel((2, 2), (200, 200, 200))
        mask = ImgUtils.create_mask(im, (10, 20, 30))
        self.assertEqual(mask.getpixel((1, 1)), 0)  # matched -> background (black)
        self.assertEqual(mask.getpixel((2, 2)), 255)  # unmatched -> foreground

    def test_create_mask_reads_the_corners_like_any_pixel(self):
        """A shape reaching a corner keeps it: each corner is read as it is,
        never forced to the background."""
        im = Image.new("RGB", (4, 4), (200, 200, 200))
        im.putpixel((1, 1), (10, 20, 30))
        mask = ImgUtils.create_mask(im, (10, 20, 30))
        corners = [(0, 0), (3, 0), (0, 3), (3, 3)]
        self.assertEqual([mask.getpixel(c) for c in corners], [255] * 4)
        self.assertEqual(mask.getpixel((1, 1)), 0)

    def test_create_mask_takes_rgb_colors(self):
        """Background and foreground may be RGB, as the docstring says (they
        raised a broadcast error against the RGBA data)."""
        im = Image.new("RGB", (4, 4), (200, 200, 200))
        im.putpixel((1, 1), (10, 20, 30))
        mask = ImgUtils.create_mask(
            im, (10, 20, 30), background=(40, 40, 40), foreground=(220, 220, 220)
        )
        self.assertEqual((mask.getpixel((1, 1)), mask.getpixel((0, 0))), (40, 220))

    # -------------------------------------------------------------------------
    # Fill Tests
    # -------------------------------------------------------------------------

    def test_fill_masked_area(self):
        """Test fill_masked_area fills masked regions with color."""
        input_path = os.path.join(self.test_dir, "im_Base_color.png")
        bg = ImgUtils.get_background(input_path, "RGB")
        mask = ImgUtils.create_mask(input_path, bg)
        result = ImgUtils.fill_masked_area(input_path, (0, 255, 0), mask)
        self.assertEqual(result.mode, "RGB")

    # -------------------------------------------------------------------------
    # Background Detection Tests
    # -------------------------------------------------------------------------

    def test_get_background_i_mode(self):
        """Test get_background with I mode."""
        self.assertEqual(
            ImgUtils.get_background(
                os.path.join(self.test_dir, "im_Height_16.png"), "I"
            ),
            32767,
        )

    def test_get_background_l_mode(self):
        """Test get_background with L mode."""
        self.assertEqual(
            ImgUtils.get_background(
                os.path.join(self.test_dir, "im_Height_8.png"), "L"
            ),
            128,
        )

    def test_get_background_rgb_mode(self):
        """Test get_background with RGB mode."""
        self.assertEqual(
            ImgUtils.get_background(os.path.join(self.test_dir, "im_N.png"), "RGB"),
            (127, 127, 255),
        )

    # -------------------------------------------------------------------------
    # Color Replacement Tests
    # -------------------------------------------------------------------------

    def test_replace_color(self):
        """Test replace_color substitutes colors in image."""
        input_path = os.path.join(self.test_dir, "im_Base_color.png")
        bg = ImgUtils.get_background(input_path, "RGB")
        result = ImgUtils.replace_color(input_path, bg, (255, 0, 0), mode="RGBA")
        self.assertEqual(result.mode, "RGBA")

    def test_replace_color_black_to_white(self):
        """Test replace_color black to white."""
        black_img = ImgUtils.create_image("RGB", (100, 100), (0, 0, 0))
        result = ImgUtils.replace_color(
            black_img, (0, 0, 0), (255, 255, 255), mode="RGBA"
        )
        self.assertEqual(result.mode, "RGBA")

    def test_swap_hues_moves_a_band_and_keeps_each_pixels_texture(self):
        """A dark green handle turned orange keeps its light and dark texels apart; red turns green without the
        green it becomes being swapped again; a grey and a white are left as they are; alpha is kept."""
        im = Image.new("RGBA", (5, 1))
        pixels = [(46, 84, 47, 255), (31, 60, 32, 255), (206, 18, 18, 200), (128, 128, 128, 255), (250, 250, 250, 255)]
        im.putdata(pixels)
        swaps = [{"hue": 124, "to": 26, "width": 25, "saturation": 1.9, "value": 2.5},
                 {"hue": 0, "to": 118, "width": 15}]
        out = [tuple(int(c) for c in px) for px in np.asarray(ImgUtils.swap_hues(im, swaps))[0]]

        def hsv(px):
            import colorsys

            h, s, v = colorsys.rgb_to_hsv(*[c / 255.0 for c in px[:3]])
            return h * 360.0, s, v

        light, dark = hsv(out[0]), hsv(out[1])
        self.assertAlmostEqual(light[0], 26.0, delta=2.0)  # orange
        self.assertGreater(light[2], dark[2])  # its texture: the lighter texel stays the lighter
        tag = hsv(out[2])
        self.assertAlmostEqual(tag[0], 118.0, delta=2.0)  # red to green, and that green not then turned orange
        self.assertEqual(out[2][3], 200)
        self.assertEqual(out[3], pixels[3])  # grey: no hue to swap
        self.assertEqual(out[4], pixels[4])  # white: a label's paper
        self.assertEqual(ImgUtils.swap_hues(im.convert("RGB"), swaps).mode, "RGB")

    def test_swap_colors_lands_a_bands_average_on_the_chosen_colour(self):
        """Picked by colour: the dark greens' average becomes the orange asked for, their spread kept."""
        import colorsys

        im = Image.new("RGB", (3, 1))
        greens, grey = [(46, 84, 47), (31, 60, 32)], (128, 128, 128)
        im.putdata(greens + [grey])
        out, bands = ImgUtils.swap_colors(im, [{"from": "#2F5430", "to": (224, 112, 30), "width": 25}])
        px = [tuple(int(c) for c in p) for p in np.asarray(out)[0]]
        hsv = [colorsys.rgb_to_hsv(*[c / 255.0 for c in p]) for p in px[:2]]
        want = colorsys.rgb_to_hsv(224 / 255.0, 112 / 255.0, 30 / 255.0)
        self.assertAlmostEqual(sum(h[2] for h in hsv) / 2, want[2], delta=0.03)  # the average's value is the orange's
        self.assertAlmostEqual(hsv[0][0] * 360.0, want[0] * 360.0, delta=2.0)
        self.assertGreater(hsv[0][2], hsv[1][2])  # the lighter texel stays the lighter
        self.assertEqual(px[2], grey)
        self.assertEqual(len(bands), 1)

    def test_swap_colors_from_a_gray_moves_nothing(self):
        """Bug: a From with no hue of its own (a gray, a white, a black) read as hue 0, so picking a white label
        recolored every red on the map. Fixed: 2026-11-29 -- a From below the saturation floor has no band."""
        im = Image.new("RGB", (4, 1))
        pixels = [(200, 40, 40), (40, 160, 60), (128, 128, 128), (250, 250, 250)]
        im.putdata(pixels)
        for gray in ("#FAFAFA", "#808080", (0, 0, 0)):
            out, bands = ImgUtils.swap_colors(im, [{"from": gray, "to": "#D9701E", "width": 25}])
            self.assertEqual([tuple(int(c) for c in p) for p in np.asarray(out)[0]], pixels, str(gray))
            self.assertEqual(bands, [None], "one entry a pair: none for a pair that moves nothing")
        out, bands = ImgUtils.swap_colors(
            im, [{"from": "#FAFAFA", "to": "#D9701E"}, {"from": (40, 160, 60), "to": (30, 60, 200)}]
        )
        px = [tuple(int(c) for c in p) for p in np.asarray(out)[0]]
        self.assertEqual((px[0], px[2], px[3]), (pixels[0], pixels[2], pixels[3]), "the red, gray and white stay")
        self.assertGreater(px[1][2], px[1][1], "the green beside it still moves, to blue")
        self.assertEqual([b is None for b in bands], [True, False])

    def test_swap_hues_leaves_an_image_with_no_color_as_it_is(self):
        """Bug: a 16-bit gray map came back crushed to 8 bits (through RGBA and back to its mode). An image with
        no color channels has no hue to swap. Fixed: 2026-11-29."""
        deep = Image.new("I;16", (4, 1))
        deep.putdata([0, 4000, 30000, 65535])
        out = ImgUtils.swap_hues(deep, [{"hue": 0, "to": 120}])
        pixels = np.asarray(out).ravel().tolist()
        self.assertEqual((out.mode, pixels), ("I;16", [0, 4000, 30000, 65535]))
        gray = Image.new("L", (2, 1))
        gray.putdata([10, 200])
        swapped = ImgUtils.swap_hues(gray, [{"hue": 0, "to": 120}])
        self.assertEqual(np.asarray(swapped).ravel().tolist(), [10, 200])

    def test_swap_hues_of_a_palette_image_is_rgb_not_quantized_again(self):
        """Bug: a palette image went back through Pillow's web palette, so every color shifted, swapped or not.
        Fixed: 2026-11-29 -- its recolored pixels need no palette: it comes back RGB."""
        rgb = Image.new("RGB", (3, 1))
        rgb.putdata([(46, 84, 47), (200, 40, 40), (128, 128, 128)])
        out = ImgUtils.swap_hues(rgb.convert("P", palette=Image.ADAPTIVE, colors=8), [{"hue": 0, "to": 240, "width": 15}])
        px = [tuple(int(c) for c in p) for p in np.asarray(out.convert("RGB"))[0]]
        self.assertEqual(out.mode, "RGB")
        self.assertEqual((px[0], px[2]), ((46, 84, 47), (128, 128, 128)), "what no band reaches is exactly as it was")
        self.assertGreater(px[1][2], px[1][0], "the red moved to blue")

    def test_swap_hues_in_stripes_is_the_one_pass_result(self):
        """A large map is swapped a stripe of rows at a time, so its working memory is a stripe's, not the map's
        (a 4K map took 3.9 GB in one pass). Added: 2026-11-29 -- the result is the same to the bit."""
        from unittest import mock

        rng = np.random.default_rng(7)
        im = Image.fromarray(rng.integers(0, 256, (37, 23, 4), dtype=np.uint8), "RGBA")
        swaps = [{"hue": 124, "to": 26, "width": 40, "saturation": 1.3, "value": 0.8}, {"hue": 0, "to": 200}]
        whole = np.asarray(ImgUtils.swap_hues(im, swaps))
        seen = []
        with mock.patch.object(ImgUtils, "SWAP_STRIPE_PIXELS", 23 * 5):
            striped = np.asarray(ImgUtils.swap_hues(im, swaps, progress=lambda done, total: seen.append((done, total))))
        self.assertTrue(np.array_equal(whole, striped))
        self.assertEqual(seen[-1], (37, 37), "progress ends at the last row")
        self.assertGreater(len(seen), 3, "one call a stripe")
        from pythontk.core_utils.cancel_scope import CancelScope, OperationCancelled

        with mock.patch.object(ImgUtils, "SWAP_STRIPE_PIXELS", 23 * 5):
            with self.assertRaises(OperationCancelled, msg="a progress that answers False stops it"):
                ImgUtils.swap_hues(im, swaps, progress=lambda done, total: False)
            scope = CancelScope("test")
            scope.cancel()
            with scope.activate(), self.assertRaises(OperationCancelled, msg="so does the ambient scope"):
                ImgUtils.swap_colors(im, [{"from": (40, 160, 60), "to": (30, 60, 200)}])

    @staticmethod
    def _two_greens():
        """A map of two green parts, a dark worn one (the left half) and a bright one, and the left half's mask."""
        import colorsys

        def rgb(h, s, v):
            return tuple(int(round(c * 255)) for c in colorsys.hsv_to_rgb(h / 360.0, s, v))

        data = np.zeros((8, 8, 3), np.uint8)
        data[:, :4], data[:, 4:] = rgb(120, 0.5, 0.3), rgb(120, 0.9, 0.9)
        mask = np.zeros((8, 8), bool)
        mask[:, :4] = True
        return data, mask, "#%02X%02X%02X" % rgb(120, 0.5, 0.3)

    def test_a_region_limits_what_a_swap_measures_and_what_it_moves(self):
        """Added: 2026-12-13 -- a swap limited to part of the map (a mesh's footprint). Measured on the whole map
        and applied to the dark part alone, an orange asked for came out brown (#7A4F23 for #F57C00): the region
        limits the measure as well, so its own pixels' average lands on the color asked for."""
        data, mask, dark = self._two_greens()
        swaps = [{"from": dark, "to": "#F57C00", "width": 25}]
        out, bands = ImgUtils.swap_colors(Image.fromarray(data), swaps, mask=mask)
        px = np.asarray(out)
        self.assertTrue(np.array_equal(px[:, 4:], data[:, 4:]), "outside the region every pixel is as it was")
        left = px[:, :4].reshape(-1, 3).mean(axis=0)
        for got, want in zip(left, (0xF5, 0x7C, 0x00)):
            self.assertAlmostEqual(got, want, delta=3.0)
        self.assertEqual(bands, ImgUtils.swap_bands(Image.fromarray(data), swaps, mask=mask), "one measure")
        self.assertNotEqual(bands, ImgUtils.swap_bands(Image.fromarray(data), swaps), "not the whole map's")
        half = np.asarray(ImgUtils.swap_hues(Image.fromarray(data), bands, mask=mask * 0.5))
        self.assertTrue(np.array_equal(half[:, 4:], data[:, 4:]))
        between = half[0, 0].astype(int)
        self.assertTrue(data[0, 0, 0] < between[0] < px[0, 0, 0], "a weight of a half moves a pixel half way")
        with self.assertRaises(ValueError, msg="a mask of another size is refused"):
            ImgUtils.swap_hues(Image.fromarray(data), bands, mask=np.ones((4, 4), bool))
        with self.assertRaises(ValueError):
            ImgUtils.swap_bands(Image.fromarray(data), swaps, mask=np.ones((4, 4), bool))

    def test_a_mask_of_the_wrong_size_is_refused_on_a_map_with_no_color_too(self):
        """A gray map moves no pixel, and still says a mask does not fit it: the caller's mistake is the same."""
        gray = Image.new("L", (4, 2), 128)
        wrong = np.ones((3, 3), dtype=bool)
        band = [{"hue": 120.0, "width": 30.0}]
        for call in (
            lambda: ImgUtils.swap_hues(gray, band, mask=wrong),
            lambda: ImgUtils.swap_weights(gray, band, mask=wrong),
            lambda: ImgUtils.swap_bands(gray, [{"from": "#2E7D32", "to": "#F57C00"}], mask=wrong),
        ):
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(ImgUtils.swap_hues(gray, band, mask=np.ones((2, 4), dtype=bool)).mode, "L")

    def test_swap_weights_is_the_selection_swap_hues_moves(self):
        """Added: 2026-12-13 -- which pixels a band takes, and how much, as its own call (another map of the set
        can be changed by the same selection): full inside the band and the region, none outside either."""
        data, mask, dark = self._two_greens()
        data[0, 0] = (128, 128, 128)  # a gray inside the region: below the floor, never taken
        image = Image.fromarray(data)
        bands = ImgUtils.swap_bands(image, [{"from": dark, "to": "#F57C00"}, {"from": "#808080", "to": "#F57C00"}])
        weights = ImgUtils.swap_weights(image, bands)
        self.assertEqual((weights.shape, weights.dtype), ((2, 8, 8), np.float32))
        self.assertEqual(float(weights[0, 0, 0]), 0.0, "a gray has no hue")
        self.assertTrue((weights[0].ravel()[1:] == 1.0).all(), "every green, with no region")
        self.assertFalse(weights[1].any(), "a band that moves nothing (None) takes no pixel")
        limited = ImgUtils.swap_weights(image, bands, mask=mask)
        self.assertTrue((limited[0][:, 4:] == 0.0).all() and (limited[0][1:, :4] == 1.0).all())
        moved = np.asarray(ImgUtils.swap_hues(image, bands, mask=mask)) != data
        self.assertTrue(np.array_equal(moved.any(axis=-1), limited[0] > 0), "what moves is what it weighs")
        self.assertEqual(ImgUtils.swap_weights(Image.new("L", (3, 2)), bands).shape, (2, 2, 3), "a gray map: zeros")

    # -------------------------------------------------------------------------
    # Color Space Conversion Tests
    # -------------------------------------------------------------------------

    def test_convert_i_to_l(self):
        """Test convert_i_to_l converts I mode to L mode."""
        im_i = ImgUtils.create_image("I", (32, 32))
        result = ImgUtils.convert_i_to_l(im_i)
        self.assertEqual(result.mode, "L")

    def test_convert_i_to_l_scales_16bit(self):
        """16-bit values must be scaled to 8-bit, not truncated modulo 256."""
        arr = np.full((4, 4), 65535, dtype=np.uint16)  # pure white in 16-bit
        result = ImgUtils.convert_i_to_l(Image.fromarray(arr))
        self.assertEqual(result.mode, "L")
        self.assertEqual(result.getpixel((0, 0)), 255)

    def test_convert_f_to_l_rescales_the_unit_range(self):
        """A float map carries 0..1, so Pillow's ``F`` -> ``L`` (a straight
        truncation) collapses it to two values -- everything below 1.0 to 0.
        The unit range is the float convention's full scale, exactly as
        0..65535 is the 16-bit one, so it must map onto the whole 0..255."""
        ramp = np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16)
        result = ImgUtils.convert_f_to_l(Image.fromarray(ramp, mode="F"))
        self.assertEqual(result.mode, "L")
        data = np.asarray(result)
        self.assertEqual(np.unique(data).size, 256)
        self.assertEqual((int(data.min()), int(data.max())), (0, 255))

    def test_convert_f_to_l_clamps_out_of_range_hdr(self):
        """Above-unit data is genuine HDR. Clamping it is the honest 8-bit
        answer (and what an LDR delivery map wants); normalizing by the actual
        max instead would be a silent tonemap, and letting it through would
        wrap. Below-zero is clamped for the same reason."""
        hdr = np.linspace(-2.0, 8.0, 256, dtype=np.float32).reshape(16, 16)
        result = ImgUtils.convert_f_to_l(Image.fromarray(hdr, mode="F"))
        self.assertEqual(result.getextrema(), (0, 255))

    def test_the_reduction_twins_dispatch_on_dtype(self):
        """Each twin destroys the other's input if it takes the name
        literally: ``convert_f_to_l`` on 8-bit data clamps every value >= 1 to
        white, and ``convert_i_to_l`` on 0..1 floats truncates them to 0/1 --
        both collapsing to two values. They pick the rule from the actual
        dtype, so either entry point is safe."""
        integer = Image.fromarray(
            np.linspace(0, 255, 256, dtype=np.uint8).reshape(16, 16), mode="L"
        )
        floating = Image.fromarray(
            np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16), mode="F"
        )
        for name in ("convert_f_to_l", "convert_i_to_l"):
            for label, source in (("integer", integer), ("float", floating)):
                with self.subTest(entry_point=name, source=label):
                    result = getattr(ImgUtils, name)(source)
                    self.assertEqual(result.mode, "L")
                    self.assertEqual(np.unique(np.asarray(result)).size, 256)
                    self.assertEqual(result.getextrema(), (0, 255))

    def test_generate_mipmaps_returns_chain(self):
        """generate_mipmaps returns the full chain down to 1px (regression:
        it used to discard the chain and return only the base level)."""
        chain = ImgUtils.generate_mipmaps(Image.new("RGB", (16, 4)))
        self.assertEqual([im.size for im in chain], [(16, 4), (8, 2), (4, 1)])

    def test_pack_channels_grayscale_to_rgb(self):
        """grayscale_to_rgb replicates a lone R input into G and B (regression:
        the replication branch was unreachable behind the empty-fill branches)."""
        r = Image.new("L", (8, 8), 200)
        out = ImgUtils.pack_channels({"R": r}, grayscale_to_rgb=True)
        self.assertEqual(out.getpixel((0, 0)), (200, 200, 200))

    def test_pack_channels_inverts_an_image_never_a_fill(self):
        """A fill is the value the channel stores: an absent smoothness stays
        matte whichever way its missing map would have been read (before
        2026-10-20 an inverted channel's fill came out inverted too, so a
        Mask Map's absent smoothness packed a mirror or not by an unrelated
        flag)."""
        r = Image.new("L", (4, 4), 10)
        out = ImgUtils.pack_channels(
            {"R": r},
            out_mode="RGB",
            fill_values={"R": 0, "G": 200, "B": 0},
            invert_channels=["R", "G"],
        )
        self.assertEqual(out.getpixel((0, 0)), (245, 200, 0))

    def test_pack_channels_scales_high_bit_sources_to_8_bits(self):
        """A 16-bit, a 32-bit integer and a float grayscale map pack at their
        value, scaled to 8 bits: Pillow's own ``convert("L")`` CLIPS an
        ``I;16`` or ``I`` image at 255 (a 16-bit 30000 packed as 255, a
        roughness map fully rough) and truncates an ``F`` one. Constant and
        varying maps alike (the packer takes a constant map's value apart)."""
        flat16 = Image.fromarray(np.full((4, 4), 30000, dtype=np.uint16))
        ramp16 = np.tile(np.array([0, 30000, 65535, 65535], dtype=np.uint16), (4, 1))
        wide = Image.fromarray(np.full((4, 4), 2**31 - 1, dtype=np.int32), mode="I")
        half = Image.fromarray(np.full((4, 4), 0.5, dtype=np.float32), mode="F")
        out = ImgUtils.pack_channels(
            {"R": flat16, "G": Image.fromarray(ramp16), "B": wide}, out_mode="RGB"
        )
        self.assertEqual(out.getpixel((0, 0)), (117, 0, 255))
        self.assertEqual(out.getpixel((1, 0))[1], 117)
        out = ImgUtils.pack_channels({"R": half}, out_mode="RGB")
        self.assertEqual(out.getpixel((0, 0))[0], 128)

    def test_ensure_image_scales_a_high_bit_source_to_an_8_bit_mode(self):
        """The one place a source is normalized to a mode: an 8-bit target
        takes a 16-bit or float image at its value, never clipped."""
        flat16 = Image.fromarray(np.full((2, 2), 30000, dtype=np.uint16))
        self.assertEqual(ImgUtils.ensure_image(flat16, mode="L").getpixel((0, 0)), 117)
        self.assertEqual(
            ImgUtils.ensure_image(flat16, mode="RGB").getpixel((0, 0)), (117, 117, 117)
        )
        self.assertEqual(ImgUtils.ensure_image(flat16, mode="I;16").mode, "I;16")

    def test_convert_i_to_l_reads_a_16_bit_image_by_its_mode(self):
        """A dark 16-bit map (every value below 256 of 65535) is near black,
        not its values read as 8-bit: the mode says the scale."""
        dark = Image.fromarray(np.full((2, 2), 200, dtype=np.uint16))
        self.assertEqual(ImgUtils.convert_i_to_l(dark).getpixel((0, 0)), 1)


class ReadValuesTest(unittest.TestCase):
    """A picture as numbers: every depth at its own full scale, nothing dropped."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="img_values_")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        rng = np.random.default_rng(0)
        self.deep = rng.integers(0, 65536, (5, 7, 4), dtype=np.uint16)
        self.shallow = (self.deep >> 8).astype(np.uint8)

    def _file(self, name, array):
        path = os.path.join(self.dir, name)
        order = [2, 1, 0, 3][: array.shape[2]] if array.ndim == 3 else ...
        self.assertTrue(ImgUtils.cv2_write(path, array[..., order] if array.ndim == 3 else array))
        return path

    def test_an_array_reads_at_its_types_full_scale(self):
        for array, full in ((self.shallow, 255), (self.deep, 65535), (np.full((2, 2), True), 1)):
            with self.subTest(array.dtype.name):
                values = ImgUtils.read_values(array)
                self.assertEqual(values.dtype, np.float32)
                np.testing.assert_allclose(
                    values.reshape(array.shape), array / full, atol=1e-6
                )

    def test_a_dark_16_bit_array_is_read_by_its_type_not_its_values(self):
        dark = np.full((2, 2), 200, np.uint16)
        self.assertAlmostEqual(float(ImgUtils.read_values(dark).max()), 200 / 65535, places=6)

    def test_a_signed_or_wider_integer_is_what_maths_left_of_one_of_those(self):
        """The same picture as int16 read 257 times darker."""
        for kind in (np.int16, np.int32, np.int64, np.uint32):
            with self.subTest(kind.__name__):
                same = ImgUtils.read_values(self.shallow.astype(kind))
                np.testing.assert_array_equal(same, ImgUtils.read_values(self.shallow))
        for kind in (np.int32, np.int64):
            np.testing.assert_array_equal(
                ImgUtils.read_values(self.deep.astype(kind)), ImgUtils.read_values(self.deep)
            )
        signed = np.asarray([[-32767, 16384, 32767]], np.int16)  # none of 16 bits without a sign fits in it
        np.testing.assert_allclose(ImgUtils.read_values(signed)[0, :, 0], (-1, 0.5, 1), atol=1e-4)
        below = np.asarray([[-3000, 0, 200]], np.int32)  # as far below 0 as no 8 bits go
        self.assertAlmostEqual(float(ImgUtils.read_values(below).max()), 200 / 65535, places=6)

    def test_a_dark_16_bit_file_is_read_by_what_it_says_of_itself(self):
        """An older Pillow opens it as 32 bits, whose depth is read by its values."""
        from unittest import mock

        path = os.path.join(self.dir, "dark.png")
        Image.fromarray(np.full((2, 2), 200, np.uint16)).save(path)
        real = Image.open

        def older(*args):
            image = real(*args)
            stored = list(image.tile)
            wide = image.convert("I")
            wide.tile = stored
            return wide

        with mock.patch.object(Image, "open", older):
            values = ImgUtils.read_values(path)
        self.assertAlmostEqual(float(values.max()), 200 / 65535, places=6)

    def test_a_bitmap_of_5_and_6_bits_a_color_is_no_16_bit_one(self):
        from unittest import mock

        row = struct.pack("<H", (10 << 11) | (20 << 5) | 5) * 4
        size = 4 * len(row)
        head = struct.pack("<2sIHHI", b"BM", 66 + size, 0, 0, 66)
        head += struct.pack("<IiiHHIIiiII", 40, 4, 4, 1, 16, 3, size, 0, 0, 0, 0)
        path = os.path.join(self.dir, "565.bmp")
        with open(path, "wb") as f:
            f.write(head + struct.pack("<III", 0xF800, 0x07E0, 0x001F) + row * 4)
        with mock.patch.object(ImgUtils, "cv2_read", side_effect=AssertionError("read by OpenCV")):
            values = ImgUtils.read_values(path)
        with Image.open(path) as image:
            np.testing.assert_allclose(values, np.asarray(image.convert("RGB")) / 255, atol=1e-6)

    def test_a_float_array_is_read_as_it_is(self):
        light = np.asarray([[[7.5, -1.0, np.nan]]], np.float64)
        np.testing.assert_array_equal(ImgUtils.read_values(light), light.astype(np.float32))

    def test_gray_has_one_channel_and_alpha_stays(self):
        for mode, channels in (("L", 1), ("LA", 2), ("RGB", 3), ("RGBA", 4), ("I;16", 1), ("CMYK", 3)):
            with self.subTest(mode):
                self.assertEqual(
                    ImgUtils.read_values(Image.new(mode, (3, 2))).shape, (2, 3, channels)
                )

    def test_a_palette_reads_as_the_colors_it_shows(self):
        image = Image.fromarray(self.shallow[..., :3]).quantize(8)
        np.testing.assert_allclose(
            ImgUtils.read_values(image), np.asarray(image.convert("RGB")) / 255, atol=1e-6
        )
        image.info["transparency"] = 0
        self.assertEqual(ImgUtils.read_values(image).shape[2], 4)

    @unittest.skipUnless(HAS_CV2, "cv2 not installed")
    def test_a_16_bit_color_file_keeps_its_low_byte(self):
        """Pillow opens it as 8 bits without a word, and a map changed in its
        low byte alone read as the same."""
        for name, channels in (("a.png", 3), ("a.png", 4), ("a.tif", 3), ("a.tif", 4)):
            with self.subTest(name, channels=channels):
                array = self.deep[..., :channels]
                values = ImgUtils.read_values(self._file(name, array))
                np.testing.assert_allclose(values, array / 65535, atol=1e-6)

    @unittest.skipUnless(HAS_CV2, "cv2 not installed")
    def test_light_past_white_is_kept(self):
        light = self.deep[..., :3].astype(np.float32) / 6553.5
        for name, atol in (("a.exr", 0), ("a.tif", 0), ("a.hdr", 0.08)):
            with self.subTest(name):
                np.testing.assert_allclose(
                    ImgUtils.read_values(self._file(name, light)), light, atol=atol
                )

    def test_two_sizes_are_of_one_shape_however_large(self):
        for size, other, same in (
            ((1920, 1080), (820, 461), True),  # 461.25, rounded
            ((101, 75), (51, 38), True),
            ((101, 100), (100, 101), True),  # a pixel lost at each edge, or 50 rounded both ways
            ((1920, 1080), (1920, 1200), False),
            ((1920, 1080), (1080, 1920), False),
            ((100, 100), (103, 100), False),
        ):
            with self.subTest(size=size, other=other):
                self.assertIs(ImgUtils.same_shape(size, other), same)
                self.assertIs(ImgUtils.same_shape(other, size), same)
        self.assertTrue(ImgUtils.same_shape((100, 100), (103, 100), tolerance=0.05))

    def test_only_a_format_of_light_holds_light(self):
        for name, light in (("a.exr", True), ("B.HDR", True), ("a.png", False), ("a.tif", False)):
            self.assertIs(ImgUtils.holds_light(name), light, name)

    def test_whether_values_are_light_is_settled_in_one_place(self):
        """An EXR's are; integers and floats from 0 to 1 are a screen's; past that somebody has to say."""
        shown, past, below = (np.full((2, 2, 3), v, np.float32) for v in (1.0, 8.0, -0.5))
        torn = shown.copy()
        torn[0, 0] = (np.nan, np.inf, -np.inf)
        for source in ("a.tif", past):
            self.assertIs(ImgUtils.holds_light(source, shown), False)
            self.assertIs(ImgUtils.holds_light(source, torn), False)  # no number: neither
            for values, says in ((past, "goes past 1 .8."), (below, "goes below 0 .-0.5.")):
                with self.assertRaisesRegex(ValueError, f"^The frame {says}.*linear=True.*linear=False"):
                    ImgUtils.holds_light(source, values, who="The frame")
                for said in (True, False):
                    self.assertIs(ImgUtils.holds_light(source, values, linear=said), said)
        self.assertIs(ImgUtils.holds_light("a.exr", shown), True)
        self.assertIs(ImgUtils.holds_light("a.exr", shown, linear=False), False)
        seen = np.full((2, 2, 4), (0.5, 0.5, 0.5, 3.0), np.float32)
        self.assertIs(ImgUtils.holds_light(seen, seen), False)  # an alpha is no light

    def test_what_is_no_picture_is_said(self):
        text = os.path.join(self.dir, "a.png")
        with open(text, "w") as f:
            f.write("no picture")
        with self.assertRaises(OSError):
            ImgUtils.read_values(text)
        for ext in ("png", "exr"):
            with self.assertRaises(FileNotFoundError):
                ImgUtils.read_values(os.path.join(self.dir, f"missing.{ext}"))
        for shape in ((4,), (2, 2, 5), (0, 4, 3), (2, 2, 3, 1)):
            with self.subTest(shape), self.assertRaises(ValueError):
                ImgUtils.read_values(np.zeros(shape))


class PixelLimitAcrossThreadsTest(unittest.TestCase):
    """Pillow's ``MAX_IMAGE_PIXELS`` is one process-wide value, and the map
    builders load images on threads. Each load saved it, raised it and put back
    what it saved: a load that started inside another's saved the raised value,
    so when the first finished first, the second opened under the restored cap
    and was refused, then left the raised cap behind for good."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.path = os.path.join(self.dir, "twenty.png")
        Image.new("L", (20, 20), 0).save(self.path)  # 400 pixels
        self.addCleanup(setattr, Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS)
        Image.MAX_IMAGE_PIXELS = 100  # the process's own cap refuses 400 (over 2x)

    def test_overlapping_loads_keep_their_cap_and_restore_the_process_cap(self):
        import threading
        from unittest import mock

        real_open = Image.open
        inside = {"a": threading.Event(), "b": threading.Event()}
        go = {"a": threading.Event(), "b": threading.Event()}
        errors = {}

        def held_open(fp, *args, **kwargs):
            name = threading.current_thread().name
            inside[name].set()
            go[name].wait(10)
            return real_open(fp, *args, **kwargs)

        def load():
            try:
                ImgUtils.ensure_image(self.path, max_pixels=1000)
            except Exception as error:  # noqa: BLE001 -- asserted below
                errors[threading.current_thread().name] = repr(error)

        with mock.patch.object(Image, "open", held_open):
            a = threading.Thread(target=load, name="a")
            a.start()
            self.assertTrue(inside["a"].wait(10))
            b = threading.Thread(target=load, name="b")
            b.start()
            self.assertTrue(inside["b"].wait(10))
            go["a"].set()
            a.join(10)
            go["b"].set()
            b.join(10)

        self.assertEqual(errors, {})
        self.assertEqual(Image.MAX_IMAGE_PIXELS, 100)

    def test_a_load_over_its_cap_is_refused(self):
        with self.assertRaises(Image.DecompressionBombError):
            ImgUtils.ensure_image(self.path, max_pixels=150)  # 400 > 2 x 150

    def test_other_loads_keep_a_bound_while_one_holds_the_lift(self):
        """The lift set Pillow's guard to None while any load held it, so every
        other ``Image.open`` in the process (a default ``ensure_image``, another
        library's) went unguarded meanwhile. It holds twice the loosest cap a
        holder asked for, and lifts only for ``allow_large_images``.
        Fixed: 2026-12-03"""
        from unittest import mock

        real_open = Image.open
        seen = []

        def watched_open(fp, *args, **kwargs):
            seen.append(Image.MAX_IMAGE_PIXELS)
            return real_open(fp, *args, **kwargs)

        with mock.patch.object(Image, "open", watched_open):
            ImgUtils.ensure_image(self.path, max_pixels=1000)
            with ImgUtils.allow_large_images():
                ImgUtils.ensure_image(self.path, max_pixels=1000)
        self.assertEqual(seen, [2000, None])
        self.assertEqual(Image.MAX_IMAGE_PIXELS, 100)

    def test_a_negative_cap_is_pillows_own_guard(self):
        """A cap below zero was ignored, as 0 is; read as a cap, it refused
        every image (over twice a negative). Fixed: 2026-12-03"""
        Image.MAX_IMAGE_PIXELS = 1000  # the process's own cap takes 400
        image = ImgUtils.ensure_image(self.path, max_pixels=-1)
        self.assertEqual(image.size, (20, 20))


class TestImgUtilsMemory(unittest.TestCase):
    """Test ImgUtils methods with save=False (in-memory processing)."""

    @classmethod
    def setUpClass(cls):
        cls.test_dir = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_dir)

    def setUp(self):
        # Create simple test images
        self.size = (64, 64)
        self.rgb_img = Image.new("RGB", self.size, (100, 150, 200))
        self.rgba_img = Image.new("RGBA", self.size, (100, 150, 200, 128))
        self.gray_img = Image.new("L", self.size, 128)

        # Save some to disk for methods that require paths (though most should accept images now)
        self.rgb_path = os.path.join(self.test_dir, "test_rgb.png")
        self.rgb_img.save(self.rgb_path)

        self.rgba_path = os.path.join(self.test_dir, "test_rgba.png")
        self.rgba_img.save(self.rgba_path)

    def test_convert_normal_map_format_dx_to_gl_memory(self):
        """Test convert_normal_map_format returns Image when save=False (DX -> GL)."""
        # Create a mock normal map (OpenGL style)
        # R=128, G=128, B=255 (Flat normal)
        gl_normal = Image.new("RGB", self.size, (128, 128, 255))
        gl_path = os.path.join(self.test_dir, "normal_gl.png")
        gl_normal.save(gl_path)

        result = TextureMapFactory.convert_normal_map_format(
            gl_path, target_format="directx", save=False
        )
        self.assertIsInstance(result, Image.Image)

    def test_convert_normal_map_format_gl_to_dx_memory(self):
        """Test convert_normal_map_format returns Image when save=False (GL -> DX)."""
        dx_normal = Image.new("RGB", self.size, (128, 128, 255))
        dx_path = os.path.join(self.test_dir, "normal_dx.png")
        dx_normal.save(dx_path)

        result = TextureMapFactory.convert_normal_map_format(
            dx_path, target_format="opengl", save=False
        )
        self.assertIsInstance(result, Image.Image)

    def test_convert_bump_to_normal_memory(self):
        """Test convert_bump_to_normal returns Image when save=False."""
        result = TextureMapFactory.convert_bump_to_normal(self.gray_img, save=False)
        self.assertIsInstance(result, Image.Image)
        self.assertEqual(result.mode, "RGB")

    def test_convert_smoothness_to_roughness_memory(self):
        """Test convert_smoothness_to_roughness returns Image when save=False."""
        # Now accepts Image object directly
        result = TextureMapFactory.convert_smoothness_to_roughness(
            self.gray_img, save=False
        )
        self.assertIsInstance(result, Image.Image)
        self.assertEqual(result.mode, "L")
        # 128 inverted is 127
        self.assertEqual(result.getpixel((0, 0)), 127)

    def test_convert_roughness_to_smoothness_memory(self):
        """Test convert_roughness_to_smoothness returns Image when save=False."""
        # Now accepts Image object directly
        result = TextureMapFactory.convert_roughness_to_smoothness(
            self.gray_img, save=False
        )
        self.assertIsInstance(result, Image.Image)
        self.assertEqual(result.mode, "L")

    def test_unpack_specular_gloss_memory(self):
        """Test unpack_specular_gloss returns tuple of Images when save=False."""
        # Specular map usually has gloss in alpha
        spec_gloss = Image.new("RGBA", self.size, (100, 100, 100, 200))
        spec_path = os.path.join(self.test_dir, "spec_gloss.png")
        spec_gloss.save(spec_path)

        spec, gloss = TextureMapFactory.unpack_specular_gloss(spec_path, save=False)
        self.assertIsInstance(spec, Image.Image)
        self.assertIsInstance(gloss, Image.Image)
        self.assertEqual(spec.mode, "RGB")
        self.assertEqual(gloss.mode, "L")

    def test_unpack_orm_texture_memory(self):
        """Test unpack_orm_texture returns tuple of Images when save=False."""
        # ORM: R=AO, G=Roughness, B=Metallic
        orm = Image.new("RGB", self.size, (50, 100, 150))
        orm_path = os.path.join(self.test_dir, "orm.png")
        orm.save(orm_path)

        ao, rough, metal = TextureMapFactory.unpack_orm_texture(orm_path, save=False)
        self.assertIsInstance(ao, Image.Image)
        self.assertIsInstance(rough, Image.Image)
        self.assertIsInstance(metal, Image.Image)

        self.assertEqual(ao.getpixel((0, 0)), 50)
        self.assertEqual(rough.getpixel((0, 0)), 100)
        self.assertEqual(metal.getpixel((0, 0)), 150)

    def test_pack_orm_texture_round_trips_through_unpack(self):
        """pack_orm_texture is the channel-layout SSoT the ORM workflow handler
        delegates to — pin that its output unpacks back to the same channels."""
        ao = Image.new("L", self.size, 50)
        rough = Image.new("L", self.size, 100)
        metal = Image.new("L", self.size, 150)

        orm = TextureMapFactory.pack_orm_texture(ao, rough, metal, save=False)
        self.assertIsInstance(orm, Image.Image)
        self.assertEqual(orm.mode, "RGB")
        self.assertEqual(orm.getpixel((0, 0)), (50, 100, 150))

        ao2, rough2, metal2 = TextureMapFactory.unpack_orm_texture(orm, save=False)
        self.assertEqual(ao2.getpixel((0, 0)), 50)
        self.assertEqual(rough2.getpixel((0, 0)), 100)
        self.assertEqual(metal2.getpixel((0, 0)), 150)

    def test_pack_orm_texture_neutral_fills(self):
        """Absent inputs fill to neutral: white AO (full ambient), black
        roughness/metallic — the same fills the workflow handler warns about."""
        rough = Image.new("L", self.size, 100)

        orm = TextureMapFactory.pack_orm_texture(None, rough, None, save=False)
        self.assertEqual(orm.getpixel((0, 0)), (255, 100, 0))

    def _msao_source(self, name="probe_MSAO.png"):
        """A canonical HDRP mask map: R=Metallic, G=AO, B=Detail, A=Smoothness."""
        path = os.path.join(self.test_dir, name)
        Image.new("RGBA", self.size, (200, 60, 0, 100)).save(path)
        return path

    def test_pack_orm_texture_decomposes_a_packed_source(self):
        """A packed map in ANY slot supplies every channel it carries.

        Regression: the WebXR preview's scene sidecar describes a material whose
        only mask is an MSAO map as ``{"metallic": <MSAO>}`` — the one slot it
        fits. Measured on a production room that produced roughness **0**
        (mirror-smooth) and metallic 0.43 against a true 0.016, because the
        packed RGBA was flattened to luminance for the metallic channel and the
        other two took their fill values. Worse than no repair at all: it
        overwrote a roughly-correct converted ORM with a confidently wrong one.
        """
        orm = TextureMapFactory.pack_orm_texture(
            None, None, self._msao_source(), save=False
        )
        occlusion, roughness, metallic = orm.getpixel((0, 0))
        self.assertEqual(occlusion, 60)  # MSAO's G, not the 255 fill
        self.assertEqual(roughness, 155)  # 255 - smoothness(100), not the 0 fill
        self.assertEqual(metallic, 200)  # MSAO's R, not its luminance

    def test_pack_orm_texture_same_packed_map_in_every_slot_as_distinct_strings(self):
        """The SAME packed map named in all three slots must fill all three.

        Regression: a StingrayPBS material wiring one ORM file node into its
        AO, roughness AND metallic inputs reaches the exporter's sidecar as
        three EQUAL path strings that are three DISTINCT objects (the sidecar
        is a JSON round trip). The resolver matched slots to the packed source
        by identity, so only the first slot was recognized: the other two
        stayed a packed path, were cleared as "carries no channel", and took
        their black fills. Measured on a production delivery: AO intact,
        roughness 0 and metallic 0 at every sampled texel.
        """
        path = os.path.join(self.test_dir, "probe_ORM.png")
        Image.new("RGB", self.size, (50, 100, 150)).save(path)
        # Three equal strings that are NOT the same object, as after JSON.
        ao, rough, metal = (str(path[:1]) + path[1:] for _ in range(3))
        self.assertFalse(ao is rough or ao is metal)

        orm = TextureMapFactory.pack_orm_texture(ao, rough, metal, save=False)
        self.assertEqual(orm.getpixel((0, 0)), (50, 100, 150))

    def test_pack_orm_texture_prefers_a_loose_map_over_the_packed_one(self):
        """Naming both means "use the packed map for what the loose ones don't"."""
        rough = Image.new("L", self.size, 111)

        orm = TextureMapFactory.pack_orm_texture(
            None, rough, self._msao_source(), save=False
        )
        occlusion, roughness, metallic = orm.getpixel((0, 0))
        self.assertEqual(roughness, 111)  # the explicit loose map wins
        self.assertEqual(occlusion, 60)  # still recovered from the MSAO
        self.assertEqual(metallic, 200)

    def test_pack_orm_texture_leaves_loose_sources_untouched(self):
        """The expansion is a no-op for the loose-map case (guards a regression
        in the far more common path)."""
        ao = Image.new("L", self.size, 50)
        rough = Image.new("L", self.size, 100)
        metal = Image.new("L", self.size, 150)

        orm = TextureMapFactory.pack_orm_texture(ao, rough, metal, save=False)
        self.assertEqual(orm.getpixel((0, 0)), (50, 100, 150))

    def test_pack_orm_texture_names_its_output_from_the_packed_path(self):
        """``save=True`` derives the filename from the ORIGINAL argument.

        The expansion replaces a packed path with in-memory channels, so a
        naming pass reading the expanded values would raise "cannot derive
        output directory from Image object" for every packed input.
        """
        out = TextureMapFactory.pack_orm_texture(
            None, None, self._msao_source("named_MSAO.png"), save=True
        )
        self.assertTrue(os.path.isfile(out))
        self.assertIn("named", os.path.basename(out))

    def test_pack_orm_texture_names_a_packed_map_that_carries_no_orm_channel(self):
        """An Albedo+Transparency map fills no ORM slot — say so, don't flatten it.

        Its path is cleared rather than luminance-flattened into a channel it
        has nothing to do with, so when it was the only source the pack fails
        with ``No input images provided`` — which names nothing useful. The
        warning is the only thing that points at the real cause.
        """
        path = os.path.join(self.test_dir, "x_Albedo_Transparency.png")
        Image.new("RGBA", self.size, (10, 20, 30, 40)).save(path)

        # The logger OBJECT, not its name: LoggingMixin builds its logger
        # outside the standard registry, so `getLogger(name)` hands back a
        # different instance and the assertion never sees the record.
        with self.assertLogs(TextureMapFactory.logger, level="WARNING") as captured:
            with self.assertRaises(ValueError):
                TextureMapFactory.pack_orm_texture(None, None, path, save=False)
        self.assertIn("Albedo_Transparency", "\n".join(captured.output))

        # With a loose map alongside it, the pack still succeeds on that map.
        rough = Image.new("L", self.size, 111)
        orm = TextureMapFactory.pack_orm_texture(None, rough, path, save=False)
        self.assertEqual(orm.getpixel((0, 0)), (255, 111, 0))

    def test_pack_orm_texture_passes_an_orm_source_through_unchanged(self):
        """ORM is already the glTF layout, so decomposing and repacking it must
        round-trip exactly — the cheapest path for a caller that has one."""
        path = os.path.join(self.test_dir, "y_ORM.png")
        Image.new("RGB", self.size, (40, 80, 120)).save(path)

        orm = TextureMapFactory.pack_orm_texture(None, None, path, save=False)
        self.assertEqual(orm.getpixel((0, 0)), (40, 80, 120))

    def test_unpack_to_channels_reports_what_a_map_carries(self):
        """The generic front door: canonical map type -> image, and ``{}`` for a
        loose map with nothing to decompose. Reports ``Smoothness`` rather than
        ``Roughness`` — converting is the consumer's call."""
        carried = TextureMapFactory.unpack_to_channels(self._msao_source())
        self.assertEqual(
            sorted(carried), ["Ambient_Occlusion", "Metallic", "Smoothness"]
        )
        self.assertEqual(carried["Metallic"].getpixel((0, 0)), 200)
        self.assertEqual(carried["Ambient_Occlusion"].getpixel((0, 0)), 60)
        self.assertEqual(carried["Smoothness"].getpixel((0, 0)), 100)

        loose = os.path.join(self.test_dir, "probe_Roughness.png")
        Image.new("L", self.size, 100).save(loose)
        self.assertEqual(TextureMapFactory.unpack_to_channels(loose), {})

    def test_unpack_albedo_transparency_memory(self):
        """Test unpack_albedo_transparency returns tuple of Images when save=False."""
        albedo = Image.new("RGBA", self.size, (200, 100, 50, 128))
        albedo_path = os.path.join(self.test_dir, "albedo.png")
        albedo.save(albedo_path)

        base, opacity = TextureMapFactory.unpack_albedo_transparency(
            albedo_path, save=False
        )
        self.assertIsInstance(base, Image.Image)
        self.assertIsInstance(opacity, Image.Image)
        self.assertEqual(base.mode, "RGB")
        self.assertEqual(opacity.mode, "L")
        self.assertEqual(opacity.getpixel((0, 0)), 128)

    def test_unpack_msao_texture_memory(self):
        """Test unpack_msao_texture returns tuple of Images when save=False."""
        # MSAO: R=Metallic, G=AO, B=Detail, A=Smoothness
        msao = Image.new("RGBA", self.size, (200, 50, 0, 100))
        msao_path = os.path.join(self.test_dir, "msao.png")
        msao.save(msao_path)

        metal, ao, smooth = TextureMapFactory.unpack_msao_texture(msao_path, save=False)
        self.assertIsInstance(metal, Image.Image)
        self.assertIsInstance(ao, Image.Image)
        self.assertIsInstance(smooth, Image.Image)

        self.assertEqual(metal.getpixel((0, 0)), 200)
        self.assertEqual(ao.getpixel((0, 0)), 50)
        self.assertEqual(smooth.getpixel((0, 0)), 100)

    def test_unpack_metallic_smoothness_memory(self):
        """Test unpack_metallic_smoothness returns tuple of Images when save=False."""
        # Metallic Smoothness: RGB=Metallic (usually), A=Smoothness
        met_smooth = Image.new("RGBA", self.size, (200, 200, 200, 150))
        path = os.path.join(self.test_dir, "met_smooth.png")
        met_smooth.save(path)

        metal, smooth = TextureMapFactory.unpack_metallic_smoothness(path, save=False)
        self.assertIsInstance(metal, Image.Image)
        self.assertIsInstance(smooth, Image.Image)
        self.assertEqual(smooth.getpixel((0, 0)), 150)


class OpenExrFlagTest(unittest.TestCase):
    """OpenCV reads ``OPENCV_IO_ENABLE_OPENEXR`` once, when cv2 loads: a cv2
    imported before it is set leaves OpenEXR off for the whole process
    (measured, opencv-python 4.13), and every later EXR read or write in the
    session fails -- a DCC that loaded a photogrammetry panel before a lightmap
    bake could no longer encode its maps. Fixed: 2026-10-04.

    The package root sets it, before any module here or in a consumer can load
    cv2. Every module that imported cv2 set it again, and the copy at the top of
    ``img_utils/_img_utils.py`` made the resolver load ImgUtils, PIL and numpy
    at every ``import pythontk``. Moved: 2026-10-25."""

    @staticmethod
    def _flag_after_importing_pythontk(preset=None):
        """The flag once a fresh interpreter imports pythontk, from *preset*."""
        env = {k: v for k, v in os.environ.items() if k != "OPENCV_IO_ENABLE_OPENEXR"}
        if preset is not None:
            env["OPENCV_IO_ENABLE_OPENEXR"] = preset
        env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
        code = "import os, pythontk; print(os.environ.get('OPENCV_IO_ENABLE_OPENEXR'))"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
        )
        if proc.returncode:
            raise AssertionError(proc.stderr[-2000:])
        return proc.stdout.strip().splitlines()[-1]

    def test_importing_pythontk_enables_openexr(self):
        self.assertEqual(self._flag_after_importing_pythontk(), "1")

    def test_an_explicit_opt_out_is_kept(self):
        self.assertEqual(self._flag_after_importing_pythontk("0"), "0")

    def test_the_package_root_is_the_one_place_that_sets_it(self):
        import pythontk

        root = Path(pythontk.__file__).parent
        setters = [
            path.relative_to(root).as_posix()
            for path in sorted(root.rglob("*.py"))
            if any(
                isinstance(node, ast.Constant)
                and node.value == "OPENCV_IO_ENABLE_OPENEXR"
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig")))
            )
        ]
        self.assertEqual(setters, ["__init__.py"])


class ImageFormatSurfaceTest(unittest.TestCase):
    """``ptk.ImageFormat`` was published only because ImgUtils loaded at every
    import: the resolver's lazy scan reads class statements, and a
    ``namedtuple(...)`` assignment is not one. Fixed: 2026-10-25."""

    def test_image_format_stays_on_the_package_surface(self):
        import pythontk

        self.assertIn("ImageFormat", pythontk.__all__)
        self.assertIs(pythontk.ImageFormat, ImageFormat)
        fmt = ImageFormat(True, False, "cv2")
        self.assertEqual(fmt, (True, False, "cv2"))
        self.assertEqual((fmt.read, fmt.write, fmt.backend), (True, False, "cv2"))


class ExtractChannelsCwdTest(unittest.TestCase):
    """An in-memory image has no folder: saving its channels with no
    ``output_dir`` wrote them into the process's current directory."""

    def test_an_image_with_no_output_dir_is_refused_and_nothing_lands_in_the_cwd(self):
        store = TempArtifacts.scoped("extract_cwd")
        self.addCleanup(store.cleanup)
        cwd = store.dir_path()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(cwd)
        image = Image.new("RGBA", (4, 4), (10, 20, 30, 40))
        with self.assertRaises(ValueError):
            ImgUtils.extract_channels(image, {"R": {"suffix": "_R"}}, save=True)
        self.assertEqual(os.listdir(cwd), [])
        # Unsaved, or with a folder named, it works as before.
        self.assertIn("R", ImgUtils.extract_channels(image, {"R": {}}, save=False))
        out = os.path.join(cwd, "out")
        got = ImgUtils.extract_channels(
            image, {"R": {"suffix": "_R"}}, output_dir=out, save=True
        )
        self.assertTrue(os.path.isfile(got["R"]))


@unittest.skipUnless(HAS_CV2, "cv2 not available")
class Cv2PathIoTest(unittest.TestCase):
    """OpenCV file IO under a path OpenCV cannot open by itself.

    On Windows ``cv2.imread`` / ``cv2.imwrite`` open a file by a narrow (ANSI)
    path: any character outside ASCII -- even one the code page holds, as in
    ``résumé`` -- read as ``None`` and wrote nothing. OpenCV's EXR and HDR
    codecs also stage through the temp folder by such a path, so under a
    non-ASCII temp folder every in-memory EXR encode and decode failed. A
    lightmap in a folder named ``résumé ★`` failed the GLB embed as
    "Unreadable image" (2026-10-04 release review). Every cv2 path read and
    write in the package now goes through ``ImgUtils.cv2_read`` /
    ``cv2_write``, and both stage under ``cv2_temp``. Fixed: 2026-10-05.
    """

    #: An accent the ANSI code page holds, and a star it cannot.
    FOLDER = "résumé ★"

    def setUp(self):
        artifacts = TempArtifacts("cv2_path_io", policy="scoped")
        self.addCleanup(artifacts.cleanup)
        self.root = artifacts.dir_path()
        self.dir = self._folder(self.FOLDER)

    def _folder(self, *parts):
        folder = os.path.join(self.root, *parts)
        os.makedirs(folder, exist_ok=True)
        return folder

    def _exr(self, folder, name="map.exr", value=0.25):
        """A float EXR in *folder*, put there by Python's own file IO."""
        ok, data = cv2.imencode(".exr", np.full((4, 4, 3), value, np.float32))
        self.assertTrue(ok)
        path = os.path.join(folder, name)
        with open(path, "wb") as fh:
            fh.write(data.tobytes())
        return path

    def _temp_named_like_the_folder(self):
        """Point TMP and TEMP at a folder named :attr:`FOLDER` for the test."""
        if os.name != "nt":
            self.skipTest("the narrow-path temp folder is a Windows matter")
        import ctypes
        from unittest import mock

        temp = self._folder("temp", self.FOLDER)
        buffer = ctypes.create_unicode_buffer(32768)
        ctypes.windll.kernel32.GetShortPathNameW(temp, buffer, len(buffer))
        if not buffer.value.isascii():
            self.skipTest("no short (8.3) names on this volume")
        patcher = mock.patch.dict(os.environ, {"TEMP": temp, "TMP": temp})
        patcher.start()
        self.addCleanup(patcher.stop)
        return temp

    def test_a_png_round_trips_through_the_folder(self):
        img = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        path = os.path.join(self.dir, "a.png")
        self.assertTrue(ImgUtils.cv2_write(path, img))
        self.assertEqual(os.listdir(self.dir), ["a.png"])
        np.testing.assert_array_equal(ImgUtils.cv2_read(path), img)

    def test_an_exr_round_trips_its_float_data(self):
        img = np.full((4, 4, 4), 0.25, np.float32)
        img[0, 0] = 3.5  # past 1.0: what an 8-bit read would clip
        path = os.path.join(self.dir, "a.exr")
        params = [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF]
        self.assertTrue(ImgUtils.cv2_write(path, img, params))
        back = ImgUtils.cv2_read(path, cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
        self.assertEqual(back.dtype, np.float32)
        np.testing.assert_allclose(back, img, atol=1e-3)

    def test_flags_mean_what_they_mean_to_imread(self):
        path = os.path.join(self.dir, "a.png")
        self.assertTrue(ImgUtils.cv2_write(path, np.full((4, 4, 4), 200, np.uint8)))
        self.assertEqual(ImgUtils.cv2_read(path).shape, (4, 4, 3))
        self.assertEqual(ImgUtils.cv2_read(path, cv2.IMREAD_UNCHANGED).shape, (4, 4, 4))
        self.assertEqual(ImgUtils.cv2_read(path, cv2.IMREAD_GRAYSCALE).shape, (4, 4))

    def test_what_does_not_decode_reads_as_none(self):
        empty = os.path.join(self.dir, "empty.png")
        open(empty, "wb").close()
        garbage = os.path.join(self.dir, "garbage.png")
        with open(garbage, "wb") as fh:
            fh.write(b"not an image")
        for label, path in (
            ("missing", os.path.join(self.dir, "missing.png")),
            ("empty", empty),
            ("garbage", garbage),
            ("a folder", self.dir),
        ):
            with self.subTest(label):
                self.assertIsNone(ImgUtils.cv2_read(path))

    def test_a_write_that_fails_returns_false_as_imwrite_does(self):
        img = np.zeros((2, 2, 3), np.uint8)
        missing = os.path.join(self.dir, "missing", "a.png")
        self.assertFalse(ImgUtils.cv2_write(missing, img))
        with self.assertRaises(cv2.error):  # no writer for the extension
            ImgUtils.cv2_write(os.path.join(self.dir, "a.unknown"), img)

    def test_a_temp_folder_cv2_cannot_open_still_encodes_and_decodes(self):
        temp = self._temp_named_like_the_folder()
        path = os.path.join(self._folder("maps"), "a.exr")
        img = np.full((4, 4, 3), 0.25, np.float32)
        self.assertTrue(ImgUtils.cv2_write(path, img))
        back = ImgUtils.cv2_read(path, cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
        self.assertIsNotNone(back)
        np.testing.assert_allclose(back, img, atol=1e-3)
        self.assertEqual((os.environ["TEMP"], os.environ["TMP"]), (temp, temp))

    def test_the_hdr_encoders_work_under_a_temp_folder_cv2_cannot_open(self):
        path = self._exr(self._folder("maps"))  # staged while TEMP is ASCII
        self._temp_named_like_the_folder()
        self.assertTrue(ImgUtils.encode_hdr_radiance(path).startswith(b"#?"))
        self.assertTrue(ImgUtils.encode_hdr_exr(path).startswith(self.EXR_MAGIC))
        png, scalar = ImgUtils.encode_hdr_for_web(path)
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertAlmostEqual(scalar, 0.25, places=3)

    #: The four bytes every OpenEXR file starts with (its magic number).
    EXR_MAGIC = bytes((0x76, 0x2F, 0x31, 0x01))

    @staticmethod
    def _exr_attributes(raw):
        """An OpenEXR file's header attributes, ``{name: (type, value bytes)}``
        (the file layout: magic, version, then name\\0 type\\0 size value until
        an empty name)."""
        import struct

        found, at = {}, 8
        while raw[at]:
            end = raw.index(b"\0", at)
            name = raw[at:end].decode("ascii")
            at = end + 1
            end = raw.index(b"\0", at)
            kind = raw[at:end].decode("ascii")
            (size,) = struct.unpack_from("<i", raw, end + 1)
            at = end + 5
            found[name] = (kind, raw[at : at + size])
            at += size
        return found

    def test_exr_pixels_keep_their_channels_and_range(self):
        """The delivery's one HDR flavor (2026-12-05): RGB, half float,
        scanlines, ZIP -- what every OpenEXR reader takes, a ``.usdz`` package
        included. The in-memory encoder takes RGB (cv2 writes BGR): a red
        highlight of 40 decodes red at 40, exactly (a half holds it), and the
        path form, which reads BGR, agrees."""
        rgb = np.zeros((4, 8, 3), np.float32)
        rgb[..., 0] = 40.0
        rgb[..., 2] = 0.5
        raw = ImgUtils.encode_hdr_exr_pixels(rgb)
        self.assertTrue(raw.startswith(self.EXR_MAGIC))
        with ImgUtils.cv2_temp():
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
        self.assertEqual(bgr.shape, (4, 8, 3))
        np.testing.assert_array_equal(bgr[..., 2], 40.0)  # red
        np.testing.assert_array_equal(bgr[..., 0], 0.5)  # blue
        header = self._exr_attributes(raw)
        kind, channels = header["channels"]
        self.assertEqual(kind, "chlist")
        # Each channel: its name, then pixel type 1 (HALF) as a 32-bit int.
        names, at = [], 0
        while channels[at]:
            end = channels.index(b"\0", at)
            names.append(channels[at:end].decode("ascii"))
            self.assertEqual(channels[end + 1 : end + 5], b"\x01\0\0\0", "half float")
            at = end + 17
        self.assertEqual(names, ["B", "G", "R"], "RGB, no alpha")
        staged = os.path.join(self._folder("maps"), "staged.exr")
        with open(staged, "wb") as fh:
            fh.write(raw)
        self.assertEqual(ImgUtils.get_image_mode(staged), "RGB;16F")
        self.assertEqual(header["compression"], ("compression", b"\x03"), "ZIP")
        self.assertNotIn("tiles", header, "scanlines")
        path = os.path.join(self._folder("maps"), "red.exr")
        self.assertTrue(ImgUtils.cv2_write(path, rgb[..., ::-1]))
        self.assertEqual(ImgUtils.encode_hdr_exr(path), raw)

    def test_exr_pixels_hold_a_value_within_a_half_floats_step(self):
        """A half float's 10-bit mantissa: a value comes back within half a
        step, 2^-11 of itself (RGBE held it within 2^-8 of the texel's
        brightest channel) -- and a dim channel beside a bright one keeps its
        own precision, which RGBE's shared exponent never did."""
        rng = np.random.default_rng(7)
        rgb = (rng.random((16, 32, 3), np.float32) * 30.0 + 0.01).astype(np.float32)
        rgb[0, 0] = (25.0, 0.001, 0.0005)
        raw = ImgUtils.encode_hdr_exr_pixels(rgb)
        with ImgUtils.cv2_temp():
            back = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
        back, want = np.asarray(back, np.float64)[..., ::-1], rgb.astype(np.float64)
        self.assertLessEqual(float((np.abs(back - want) / want).max()), 2.0**-11)

    def test_exr_pixels_drop_what_is_no_radiance_and_hold_what_a_half_cannot(self):
        """Alpha is dropped; inf, NaN and a negative -- no radiance -- come
        back 0; a value past the largest half float (65504), which OpenEXR
        would write as infinity, is held there; a gray image is its value in
        every channel."""
        img = np.full((4, 8, 4), 0.5, np.float32)
        img[1, 0, :3] = np.inf
        img[1, 1, :3] = np.nan
        img[1, 2, :3] = -3.0
        img[2, 0, :3] = 1.0e6
        raw = ImgUtils.encode_hdr_exr_pixels(img[..., :3])
        with ImgUtils.cv2_temp():
            out = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
        self.assertEqual(out.shape, (4, 8, 3))
        self.assertEqual(out[1, :3].tolist(), [[0.0, 0.0, 0.0]] * 3)
        self.assertEqual(out[2, 0].tolist(), [ImgUtils.HALF_FLOAT_MAX] * 3)
        self.assertTrue(np.isfinite(out).all())
        path = os.path.join(self._folder("maps"), "rgba.exr")
        self.assertTrue(ImgUtils.cv2_write(path, img))
        with ImgUtils.cv2_temp():
            from_file = cv2.imdecode(
                np.frombuffer(ImgUtils.encode_hdr_exr(path), np.uint8),
                cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH,
            )
        self.assertEqual(from_file.shape, (4, 8, 3), "alpha is dropped")
        gray = ImgUtils.encode_hdr_exr_pixels(np.full((4, 8), 0.25, np.float32))
        with ImgUtils.cv2_temp():
            out = cv2.imdecode(np.frombuffer(gray, np.uint8), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
        np.testing.assert_array_equal(out, np.full((4, 8, 3), 0.25, np.float32))

    def test_radiance_pixels_keep_their_channels_and_range(self):
        """The in-memory encoder takes RGB (cv2 writes BGR): a red highlight of
        40 decodes red at 40, and the path form, which reads BGR, agrees."""
        rgb = np.zeros((4, 8, 3), np.float32)
        rgb[..., 0] = 40.0
        rgb[..., 2] = 0.5
        raw = ImgUtils.encode_hdr_radiance_pixels(rgb)
        self.assertTrue(raw.startswith(b"#?"))
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH)
        np.testing.assert_allclose(bgr[..., 2], 40.0, rtol=0.01)  # red
        np.testing.assert_allclose(bgr[..., 0], 0.5, rtol=0.01)  # blue
        path = os.path.join(self._folder("maps"), "red.exr")
        self.assertTrue(ImgUtils.cv2_write(path, rgb[..., ::-1]))
        self.assertEqual(ImgUtils.encode_hdr_radiance(path), raw)

    def test_overlapping_blocks_share_one_swap(self):
        """MapFactory reads maps on a thread pool: with a save/restore per
        block, the block that ended first put TEMP back under one still
        encoding, and the last to end left the short spelling in for good."""
        temp = self._temp_named_like_the_folder()
        first, second = ImgUtils.cv2_temp(), ImgUtils.cv2_temp()
        first.__enter__()
        short = os.environ["TEMP"]
        self.assertTrue(short.isascii(), "TEMP spelled in ASCII")
        # A folder of the ecosystem temp root, where a stale sweep reclaims
        # what a crashed codec leaves -- not the system temp dir itself.
        self.assertTrue(
            FileUtils.is_under(short, TempArtifacts.root(), inclusive=False), short
        )
        self.assertEqual(os.environ["TMP"], short)
        second.__enter__()
        first.__exit__(None, None, None)
        self.assertEqual(os.environ["TEMP"], short, "the open block lost its swap")
        second.__exit__(None, None, None)
        self.assertEqual((os.environ["TEMP"], os.environ["TMP"]), (temp, temp))

    def test_an_ascii_temp_folder_is_left_alone(self):
        from unittest import mock

        if not self.root.isascii():
            self.skipTest("the test temp root is not ASCII")
        with mock.patch.dict(os.environ, {"TEMP": self.root, "TMP": self.root}):
            before = dict(os.environ)
            with ImgUtils.cv2_temp():
                self.assertEqual(dict(os.environ), before)

    def test_load_and_save_image_read_and_write_float_maps_in_the_folder(self):
        im = ImgUtils.load_image(self._exr(self.dir, value=0.5))
        self.assertEqual(im.getpixel((0, 0)), (128, 128, 128))
        hdr = os.path.join(self.dir, "a.hdr")
        ImgUtils.save_image(Image.new("RGB", (4, 4), (255, 0, 0)), hdr)
        self.assertTrue(os.path.isfile(hdr), "the HDR was never written")

    def test_a_16_bit_tiff_is_written_to_the_folder(self):
        path = os.path.join(self.dir, "a.tif")
        ImgUtils.save_image(Image.new("RGB", (4, 4), (255, 0, 0)), path, bit_depth=16)
        self.assertTrue(os.path.isfile(path), "saved, yet no file")
        back = ImgUtils.cv2_read(path, cv2.IMREAD_UNCHANGED)
        self.assertEqual(back.dtype, np.uint16)
        self.assertEqual(tuple(back[0, 0]), (0, 0, 65535))  # BGR

    def test_a_16_bit_tiff_that_is_not_written_raises(self):
        """cv2 reports a failed write by returning False, and the 16-bit TIFF
        write never checked it: a file that was never written read as saved."""
        from unittest import mock

        path = os.path.join(self.dir, "a.tif")
        with mock.patch.object(ImgUtils, "cv2_write", return_value=False):
            with self.assertRaises(OSError):
                ImgUtils.save_image(Image.new("RGB", (4, 4)), path, bit_depth=16)

    def test_the_hdr_encoders_read_a_map_in_the_folder(self):
        path = self._exr(self.dir)
        png, scalar = ImgUtils.encode_hdr_for_web(path)
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertAlmostEqual(scalar, 0.25, places=3)
        self.assertTrue(ImgUtils.encode_hdr_radiance(path).startswith(b"#?"))
        self.assertTrue(ImgUtils.encode_hdr_exr(path).startswith(self.EXR_MAGIC))

    def test_the_photogrammetry_tools_read_and_write_the_folder(self):
        from pythontk import ExposureEqualizer, ImageCurator

        src = self._folder(self.FOLDER, "frames")
        names = [f"f_{i}.png" for i in range(3)]
        for i, name in enumerate(names):
            Image.new("RGB", (32, 32), (60 + 40 * i, 90, 120)).save(
                os.path.join(src, name)
            )
        out = self._folder(self.FOLDER, "out")
        equalized = ExposureEqualizer().equalize_directories(
            [src], out, reference_dir=src
        )
        self.assertEqual(equalized, [os.path.join(out, "frames_eq")])
        self.assertEqual(sorted(os.listdir(equalized[0])), names)
        curated = ImageCurator().curate([src], out)
        self.assertEqual(curated, [os.path.join(out, "frames_curated")])
        self.assertEqual(sorted(os.listdir(curated[0])), names)

    def test_no_module_opens_an_image_path_through_cv2_itself(self):
        """Every cv2 read or write by path goes through ``cv2_read`` /
        ``cv2_write``: a new ``cv2.imread`` would bring the narrow path back."""
        import pythontk

        root = Path(pythontk.__file__).parent
        by_path = {"imread", "imreadmulti", "imwrite", "imwritemulti"}
        offenders = []
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                func = getattr(node, "func", None)
                if (
                    isinstance(node, ast.Call)
                    and isinstance(func, ast.Attribute)
                    and func.attr in by_path
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "cv2"
                ):
                    offenders.append(
                        f"{path.relative_to(root).as_posix()}:{node.lineno}"
                    )
        self.assertEqual(offenders, [], "cv2 opens these paths itself")


class DilateImageTest(unittest.TestCase):
    """ImgUtils.dilate_image -- texture edge-padding / gutter fill."""

    def test_fills_all_background_from_single_pixel(self):
        img = np.zeros((5, 5, 3), dtype=np.float32)
        img[2, 2] = (1.0, 0.5, 0.25)
        mask = np.zeros((5, 5), dtype=bool)
        mask[2, 2] = True
        out = ImgUtils.dilate_image(img, mask)
        # Every pixel is filled with the single source color.
        self.assertTrue(np.allclose(out, (1.0, 0.5, 0.25)))

    def test_explicit_mask_keeps_dark_valid_pixel_as_source(self):
        # Row: [bright-valid, dark-valid, background]. The dark pixel is a
        # legitimate baked texel (e.g. shadow contact) -- it must spread, not
        # be treated as empty. With the default luminance mask it would be
        # background; the explicit coverage mask is the whole point.
        img = np.array(
            [[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=np.float32
        )
        mask = np.array([[True, True, False]])
        out = ImgUtils.dilate_image(img, mask)
        np.testing.assert_allclose(out[0, 0], (1, 1, 1))  # untouched
        np.testing.assert_allclose(out[0, 1], (0, 0, 0))  # dark valid preserved
        np.testing.assert_allclose(out[0, 2], (0, 0, 0))  # filled from dark valid

        # Default (luminance) mask instead treats the dark pixel as empty and
        # fills it from the bright neighbor -- demonstrating why callers must
        # pass coverage for baked maps.
        out_default = ImgUtils.dilate_image(img)
        np.testing.assert_allclose(out_default[0, 1], (1, 1, 1))

    def test_iterations_limit_bounds_growth(self):
        img = np.zeros((1, 5, 1), dtype=np.float32)
        img[0, 0, 0] = 1.0
        mask = np.zeros((1, 5), dtype=bool)
        mask[0, 0] = True
        out = ImgUtils.dilate_image(img, mask, iterations=1)
        # One pass fills only the immediate neighbor; the rest stay empty.
        self.assertAlmostEqual(float(out[0, 1, 0]), 1.0)
        self.assertAlmostEqual(float(out[0, 2, 0]), 0.0)

    def test_preserves_shape_dtype_and_2d_input(self):
        img = np.zeros((4, 4), dtype=np.float32)
        img[0, 0] = 0.7
        mask = np.zeros((4, 4), dtype=bool)
        mask[0, 0] = True
        out = ImgUtils.dilate_image(img, mask)
        self.assertEqual(out.shape, (4, 4))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.allclose(out, 0.7))

    def test_all_background_is_noop_not_infinite_loop(self):
        img = np.zeros((3, 3, 3), dtype=np.float32)
        mask = np.zeros((3, 3), dtype=bool)
        out = ImgUtils.dilate_image(img, mask)  # must terminate
        self.assertTrue(np.all(out == 0))

    def test_mask_shape_mismatch_raises(self):
        img = np.zeros((3, 3, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            ImgUtils.dilate_image(img, np.zeros((2, 2), dtype=bool))

    def test_return_mask_reports_where_the_ring_stopped(self):
        """``return_mask`` hands back the input mask grown by the passes run."""
        img = np.zeros((8, 8, 3), dtype=np.float32)
        img[3:5, 3:5] = 1.0
        mask = img.any(axis=2)
        out, filled = ImgUtils.dilate_image(img, mask, iterations=1, return_mask=True)
        self.assertEqual(out.shape, img.shape)
        # A 2x2 block grown by one 8-connected ring is the 4x4 around it.
        expected = np.zeros((8, 8), dtype=bool)
        expected[2:6, 2:6] = True
        np.testing.assert_array_equal(filled, expected)
        self.assertTrue((out[filled] == 1.0).all() and (out[~filled] == 0.0).all())
        # Default return shape is unchanged: the image alone.
        self.assertIsInstance(
            ImgUtils.dilate_image(img, mask, iterations=1), np.ndarray
        )


class DenoiseImageTest(unittest.TestCase):
    """ImgUtils.denoise_image -- edge-preserving denoise of a baked (HDR) map.

    Arnold's bake path has no denoiser (RTT ignores imagers), so a lightmap's
    sampling noise shipped as-is: measured on a production floor, 9% per texel
    in the cell after the atlas's own supersample, which read as splotches in
    the WebXR preview. This is the pass that removes it. Added: 2026-09-21
    """

    @staticmethod
    def _noisy(signal, sigma=0.08, seed=7):
        """*signal* (linear, HxWx3) under RELATIVE noise, as a path tracer's."""
        rng = np.random.default_rng(seed)
        return signal * np.exp(rng.normal(0.0, sigma, signal.shape[:2]))[..., None]

    @staticmethod
    def _log_rms(a, b, where=None):
        d = np.log(a.mean(axis=2)) - np.log(b.mean(axis=2))
        return float(
            np.sqrt((d[where] ** 2).mean() if where is not None else (d**2).mean())
        )

    def _ramp_with_a_shadow(self):
        """A light falloff (a ramp in log) with a hard shadow across it."""
        h, w = 64, 64
        ramp = np.exp(np.linspace(0.0, 1.0, w))[None, :].repeat(h, axis=0)
        shadow = np.ones((h, w))
        shadow[:, 40:] = 0.35
        return np.stack([ramp * shadow] * 3, axis=2)

    def test_grain_goes_and_a_falloff_and_a_shadow_edge_stay(self):
        clean = self._ramp_with_a_shadow()
        noisy = self._noisy(clean)
        out = ImgUtils.denoise_image(noisy)
        # Away from the edge, the grain is mostly gone and the falloff is kept
        # (an error against the CLEAN ramp, so a flattened ramp would fail).
        away = np.ones(clean.shape[:2], dtype=bool)
        away[:, 36:44] = False
        self.assertLess(
            self._log_rms(out, clean, away), 0.3 * self._log_rms(noisy, clean, away)
        )

        # The shadow edge. Clear of the windows' reach the step is exact; right
        # at it, a razor-sharp synthetic step keeps most of its height (the
        # guided filter's known softening within a radius of a step -- a
        # baked shadow is soft to begin with).
        def step(left, right):
            return float(np.log(out[:, right].mean() / out[:, left].mean()))

        def truth(left, right):
            return float(np.log(0.35) + (right - left) / 63)

        self.assertLess(abs(step(34, 46) - truth(34, 46)), 0.05)
        self.assertGreater(step(38, 41) / truth(38, 41), 0.8)

    def test_only_the_mask_is_read_or_written(self):
        clean = self._ramp_with_a_shadow()
        noisy = self._noisy(clean)
        mask = np.zeros(noisy.shape[:2], dtype=bool)
        mask[8:56, 8:56] = True
        poisoned = noisy.copy()
        poisoned[~mask] = 1e4  # a gutter the filter must never average in
        out = ImgUtils.denoise_image(poisoned, mask=mask)
        np.testing.assert_array_equal(out[~mask], poisoned[~mask])
        self.assertLess(out[mask].max(), 10.0)

    def test_a_lone_spike_is_clamped_to_its_neighbourhood(self):
        clean = np.ones((32, 32, 3))
        noisy = self._noisy(clean, sigma=0.03)
        noisy[16, 16] *= 50.0  # a firefly
        out = ImgUtils.denoise_image(noisy)
        self.assertLess(out[16, 16].mean(), 1.3)

    def test_scale_and_channel_order_change_nothing(self):
        """Relative noise is filtered in log space: an HDR map 100x brighter
        denoises the same, and BGR (cv2) the same as RGB."""
        clean = self._ramp_with_a_shadow() * np.array([1.0, 0.8, 0.6])
        noisy = self._noisy(clean)
        out = ImgUtils.denoise_image(noisy)
        np.testing.assert_allclose(
            ImgUtils.denoise_image(noisy * 100.0), out * 100.0, rtol=1e-5
        )
        np.testing.assert_allclose(
            ImgUtils.denoise_image(noisy[..., ::-1])[..., ::-1], out, rtol=1e-5
        )

    def test_dtype_and_shape_come_back(self):
        noisy = self._noisy(self._ramp_with_a_shadow()).astype(np.float32)
        out = ImgUtils.denoise_image(noisy)
        self.assertEqual((out.dtype, out.shape), (noisy.dtype, noisy.shape))
        single = ImgUtils.denoise_image(noisy[..., 0])
        self.assertEqual(single.shape, noisy.shape[:2])

    def test_an_8bit_image_rounds_instead_of_truncating(self):
        """Cast straight back to an integer dtype, every denoised texel was
        truncated toward dark: half an LSB low on average, everywhere."""
        noisy = self._noisy(self._ramp_with_a_shadow()) * 90.0
        u8 = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
        out = ImgUtils.denoise_image(u8)
        smooth = ImgUtils.denoise_image(u8.astype(np.float32))
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(
            out, np.clip(np.rint(smooth), 0, 255).astype(np.uint8)
        )

    def test_the_cv2_path_and_the_numpy_path_agree(self):
        """cv2 is the fast path (float32 filters), numpy the fallback for a
        Python without it (float64 integral images) -- the same filter, so the
        same answer to float32 precision."""
        from unittest import mock

        clean = self._ramp_with_a_shadow()
        noisy = self._noisy(clean)
        noisy[20, 20] *= 40.0  # a spike, so the median path runs too
        mask = np.ones(noisy.shape[:2], dtype=bool)
        mask[:, 56:] = False
        if ImgUtils._cv2() is None:
            self.skipTest("cv2 unavailable: nothing to compare the fallback with")
        fast = ImgUtils.denoise_image(noisy, mask=mask)
        with mock.patch.object(ImgUtils, "_cv2", staticmethod(lambda: None)):
            slow = ImgUtils.denoise_image(noisy, mask=mask)
        np.testing.assert_allclose(fast, slow, rtol=1e-4)

    def test_a_bad_sample_is_healed_and_poisons_nothing(self):
        """One NaN or inf texel -- a renderer's rare bad sample -- turned the
        WHOLE map NaN: every statistic it touched went with it, 0 * NaN
        included. It now reads as absent and is written from its neighbors."""
        clean = self._ramp_with_a_shadow()
        noisy = self._noisy(clean)
        for bad in (np.nan, np.inf):
            with self.subTest(bad=bad):
                image = noisy.copy()
                image[30, 20] = bad
                out = ImgUtils.denoise_image(image)
                self.assertTrue(np.isfinite(out).all())
                self.assertLess(
                    abs(float(np.log(out[30, 20].mean() / clean[30, 20].mean()))), 0.2
                )

    def test_a_bad_sample_outside_the_mask_stays_outside_it(self):
        """ "Only mask texels are read or written" held for finite gutters
        only: a NaN two texels off an island poisoned the island through the
        zero-weighted window sums."""
        clean = self._ramp_with_a_shadow()
        image = self._noisy(clean)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[8:56, 8:56] = True
        image[6, 30], image[30, 6] = np.nan, np.inf
        out = ImgUtils.denoise_image(image, mask=mask)
        self.assertTrue(np.isfinite(out[mask]).all())
        self.assertTrue(np.isnan(out[6, 30]).all(), "left for the caller, untouched")
        self.assertTrue(np.isinf(out[30, 6]).all())

    def test_the_two_paths_agree_on_a_bad_sample(self):
        from unittest import mock

        if ImgUtils._cv2() is None:
            self.skipTest("cv2 unavailable: nothing to compare the fallback with")
        image = self._noisy(self._ramp_with_a_shadow())
        image[20, 20], image[40, 10] = np.inf, np.nan
        fast = ImgUtils.denoise_image(image)
        with mock.patch.object(ImgUtils, "_cv2", staticmethod(lambda: None)):
            slow = ImgUtils.denoise_image(image)
        np.testing.assert_allclose(fast, slow, rtol=1e-4)

    def test_a_zero_channel_barely_tints_its_neighbours(self):
        """A channel at exactly zero sat ~14 log units under its lit
        neighbors (floored against the MAP's level) and dragged that
        channel's window means: the texel two over lost 42% of its blue.
        Floored against its own texel's level it drags half as far."""
        image = self._noisy(np.stack([self._ramp_with_a_shadow()[..., 0]] * 3, 2))
        reference = ImgUtils.denoise_image(image)
        image[30, 20, 2] = 0.0
        out = ImgUtils.denoise_image(image)
        ratios = out[30, 21:24, 2] / reference[30, 21:24, 2]
        self.assertGreater(float(ratios.min()), 0.7, ratios)


class ImageFormatCapabilityTest(unittest.TestCase):
    """The per-format capability table is the SSoT for IO routing (read/write/backend)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.img = ImgUtils.create_image("RGB", (8, 8), (128, 64, 32))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    # --- table integrity -------------------------------------------------
    def test_derived_sets_match_table(self):
        """A format's other spellings (``.tif``) are found and read as it, and
        never offered as an output choice of their own: output combos persist
        their choice by index. Fixed: 2026-12-03 (``.tif`` was found by no
        scan or dialog)."""
        fmts, aliases = ImgUtils.image_formats, ImgUtils._FORMAT_ALIASES
        self.assertIn("tif", aliases)
        self.assertEqual(ImgUtils.recognized, tuple(fmts) + tuple(aliases))
        self.assertEqual(
            ImgUtils.readable,
            tuple(e for e, f in fmts.items() if f.read) + tuple(aliases),
        )
        self.assertTrue(all(fmts[target].read for target in aliases.values()))
        self.assertEqual(
            ImgUtils.writable, tuple(e for e, f in fmts.items() if f.write)
        )

    def test_texture_file_types_alias_preserved(self):
        # Public back-compat name still exists and mirrors the recognized set.
        self.assertIsInstance(ImgUtils.texture_file_types, list)
        self.assertEqual(ImgUtils.texture_file_types, list(ImgUtils.recognized))

    def test_dds_recognized_and_writable_via_pil(self):
        self.assertIn("dds", ImgUtils.recognized)
        self.assertIn("dds", ImgUtils.writable)
        self.assertEqual(ImgUtils.image_formats["dds"].backend, "pil")

    def test_exr_hdr_use_cv2_backend(self):
        self.assertEqual(ImgUtils.image_formats["exr"].backend, "cv2")
        self.assertEqual(ImgUtils.image_formats["hdr"].backend, "cv2")

    # --- write guard -----------------------------------------------------
    def test_save_image_rejects_readonly_format(self):
        """A write=False format must raise a clear ValueError, not a cryptic KeyError."""
        import unittest.mock as mock

        patched = dict(ImgUtils.image_formats)
        patched["rok"] = ImageFormat(True, False, "pil")
        with mock.patch.object(ImgUtils, "image_formats", patched):
            with self.assertRaises(ValueError):
                ImgUtils.save_image(self.img, os.path.join(self.tmp, "x.rok"))

    # --- round trips -----------------------------------------------------
    def test_pil_roundtrip_png(self):
        p = os.path.join(self.tmp, "t.png")
        ImgUtils.save_image(self.img, p)
        self.assertEqual(ImgUtils.load_image(p).size, (8, 8))

    def test_dds_roundtrip(self):
        p = os.path.join(self.tmp, "t.dds")
        ImgUtils.save_image(self.img, p)
        self.assertEqual(ImgUtils.load_image(p).size, (8, 8))

    def test_dds_save_accepts_optimize_kwarg(self):
        # optimize_map forwards optimize=True through save_image; DDS must tolerate it.
        p = os.path.join(self.tmp, "opt.dds")
        ImgUtils.save_image(self.img, p, optimize=True)
        self.assertTrue(os.path.isfile(p))

    @unittest.skipUnless(HAS_CV2, "cv2 required for EXR")
    def test_exr_roundtrip_via_cv2(self):
        p = os.path.join(self.tmp, "t.exr")
        ImgUtils.save_image(self.img, p)
        back = ImgUtils.load_image(p)
        self.assertEqual((back.size, back.mode), ((8, 8), "RGB"))

    @unittest.skipUnless(HAS_CV2, "cv2 required for HDR")
    def test_hdr_roundtrip_via_cv2(self):
        p = os.path.join(self.tmp, "t.hdr")
        ImgUtils.save_image(self.img, p)
        self.assertEqual(ImgUtils.load_image(p).size, (8, 8))

    @unittest.skipUnless(HAS_CV2, "cv2 required for EXR")
    def test_get_images_handles_cv2_format_without_crashing(self):
        """Regression: get_images scans `readable` and an EXR in the dir must
        load via cv2 (pre-fix, load_image used pure PIL and crashed)."""
        ImgUtils.save_image(self.img, os.path.join(self.tmp, "a.png"))
        ImgUtils.save_image(self.img, os.path.join(self.tmp, "b.exr"))
        images = ImgUtils.get_images(self.tmp)
        self.assertEqual(len(images), 2)
        self.assertTrue(all(im.size == (8, 8) for im in images.values()))

    # --- unified save path (optimize_map → save_image) -------------------
    def test_optimize_map_routes_to_dds(self):
        """optimize_map must reach DDS through the unified save_image path."""
        src = os.path.join(self.tmp, "wood_Base_color.png")
        ImgUtils.save_image(self.img, src)
        out = MapOptimizer.optimize_map(src, output_type="dds")
        self.assertTrue(out.lower().endswith(".dds"))
        self.assertEqual(ImgUtils.load_image(out).size, (8, 8))

    @unittest.skipUnless(HAS_CV2, "cv2 required for EXR")
    def test_optimize_map_routes_to_exr_via_cv2(self):
        """optimize_map → EXR previously failed (direct PIL save); now backend-routed."""
        src = os.path.join(self.tmp, "wood_Base_color.png")
        ImgUtils.save_image(self.img, src)
        out = MapOptimizer.optimize_map(src, output_type="exr")
        self.assertTrue(out.lower().endswith(".exr"))
        self.assertTrue(os.path.isfile(out))

    # --- bit depth ------------------------------------------------------
    def test_save_16bit_grayscale_png(self):
        gray = ImgUtils.create_image("L", (8, 8), 128)
        p = os.path.join(self.tmp, "h16.png")
        ImgUtils.save_image(gray, p, bit_depth=16)
        back = Image.open(p)
        self.assertEqual(back.mode, "I;16")
        self.assertEqual(back.getpixel((0, 0)), 128 * 257)  # promoted 8→16

    def test_save_16bit_rgb_png_needs_no_cv2(self):
        """A 16-bit colour PNG comes from the standard library (a data map a
        GPU must not sRGB-decode needs 16 bits on any machine): filter type 0
        on every row, the 8-bit samples promoted, decoded here without OpenCV."""
        import struct
        import zlib

        import numpy as np

        p = os.path.join(self.tmp, "c16.png")
        ImgUtils.save_image(self.img, p, bit_depth=16)
        with open(p, "rb") as fh:
            data = fh.read()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        width, height, depth, colour = struct.unpack(">IIBB", data[16:26])
        self.assertEqual((depth, colour), (16, 2), "16-bit RGB")
        idat, pos = b"", 8
        while pos < len(data):
            length, kind = struct.unpack(">I4s", data[pos : pos + 8])
            if kind == b"IDAT":
                idat += data[pos + 8 : pos + 8 + length]
            pos += 12 + length
        rows = np.frombuffer(zlib.decompress(idat), np.uint8)
        rows = rows.reshape(height, 1 + width * 6)
        self.assertTrue((rows[:, 0] == 0).all(), "filter type 0 on every row")
        samples = rows[:, 1:].copy().view(">u2").reshape(height, width, 3)
        expected = np.asarray(self.img.convert("RGB"), dtype=np.uint16) * 257
        np.testing.assert_array_equal(samples.astype(np.uint16), expected)

        rgba = os.path.join(self.tmp, "c16a.png")
        ImgUtils.save_image(self.img.convert("RGBA"), rgba, bit_depth=16)
        with open(rgba, "rb") as fh:
            head = fh.read(26)
        self.assertEqual(struct.unpack(">IIBB", head[16:26])[2:], (16, 6), "RGBA")

    def test_encode_png_makes_a_file_other_decoders_read(self):
        """Each channel count and bit depth, from plain bytes, rows from the top."""
        width, height = 3, 2
        for channels, mode in ((1, "L"), (2, "LA"), (3, "RGB"), (4, "RGBA")):
            with self.subTest(channels=channels):
                pixels = bytes(range(width * height * channels))
                back = Image.open(io.BytesIO(ImgUtils.encode_png(pixels, width, height, channels)))
                self.assertEqual((back.mode, back.size), (mode, (width, height)))
                self.assertEqual(back.tobytes(), pixels)
        deep = b"".join(value.to_bytes(2, "big") for value in (0, 257, 40000, 65535))
        back = Image.open(io.BytesIO(ImgUtils.encode_png(deep, 2, 2, 1, bit_depth=16)))
        self.assertEqual([back.getpixel((x, y)) for y in (0, 1) for x in (0, 1)], [0, 257, 40000, 65535])

    def test_encode_png_takes_an_array_as_it_takes_its_bytes(self):
        deep = np.arange(48, dtype=">u2").reshape(4, 4, 3)
        for pixels, depth in ((deep, 16), (deep.astype(np.uint8), 8), (np.asfortranarray(deep), 16)):
            told = ImgUtils.encode_png(pixels, 4, 4, 3, bit_depth=depth)
            self.assertEqual(told, ImgUtils.encode_png(pixels.tobytes(), 4, 4, 3, bit_depth=depth))

    def test_encode_png_refuses_pixels_that_do_not_fill_the_image(self):
        for pixels, how in (
            (bytes(11), (2, 2, 3)),
            (bytes(13), (2, 2, 3)),
            (bytes(20), (2, 2, 5)),
            (bytes(2), (2, 2, 1, 4)),
            (b"", (0, 4)),  # no decoder reads an empty image
            (bytes(16), (-2, -2)),
        ):
            with self.subTest(how=how), self.assertRaises(ValueError):
                ImgUtils.encode_png(pixels, *how)

    def test_a_png_holds_a_text_and_the_pixels_it_had(self):
        """Added: 2026-12-25"""
        pixels, file = os.urandom(5 * 3 * 4), io.BytesIO()
        Image.frombytes("RGBA", (5, 3), pixels).save(file, "PNG", dpi=(72, 72))
        one = ImgUtils.png_with_text(file.getvalue(), "Scene", "one")
        two = ImgUtils.png_with_text(ImgUtils.png_with_text(one, "Other", "kept"), "Scene", "two")
        with Image.open(io.BytesIO(two)) as image:
            image.load()
            self.assertEqual(image.text, {"Scene": "two", "Other": "kept"})
            self.assertEqual(image.tobytes(), pixels)
            self.assertIn("dpi", image.info, "every other chunk")
        self.assertNotEqual(one, file.getvalue())
        self.assertEqual(ImgUtils.png_with_text(two, "Scene", "two"), two)
        jpeg = io.BytesIO()
        Image.new("RGB", (4, 4)).save(jpeg, "JPEG")
        for other in (jpeg.getvalue(), b"", b"\x89PNG\r\n\x1a\n"):
            self.assertEqual(ImgUtils.png_with_text(other, "Scene", "one"), other)

    def test_encode_png_needs_neither_pillow_nor_numpy(self):
        """A host's own Python need not carry them (``MaterialCorpus`` writes in one)."""
        code = (
            "import sys\n"
            "sys.modules.update(dict.fromkeys(('PIL', 'numpy', 'cv2')))\n"
            "import pythontk as ptk\n"
            "sys.stdout.write(ptk.ImgUtils.encode_png(bytes(4), 1, 1)[:4].hex())"
        )
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        )
        self.assertEqual((done.stdout, done.returncode), ("89504e47", 0), done.stderr)

    @unittest.skipUnless(HAS_CV2, "cv2 reads the file back")
    def test_save_16bit_rgb_png_reads_back_through_cv2(self):
        """The standard-library file is a PNG another decoder accepts."""
        import cv2
        import numpy as np

        p = os.path.join(self.tmp, "c16.png")
        ImgUtils.save_image(self.img, p, bit_depth=16)
        arr = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        self.assertEqual(arr.dtype.name, "uint16")
        self.assertEqual(arr.shape[2], 3)
        expected = np.asarray(self.img.convert("RGB"), dtype=np.uint16) * 257
        np.testing.assert_array_equal(arr[..., ::-1], expected)

    def test_16bit_unsupported_container_falls_back_to_8bit(self):
        """A 16-bit request on a container that can't hold it must not raise —
        it degrades to 8-bit (with a warning)."""
        gray = ImgUtils.create_image("L", (8, 8), 100)
        p = os.path.join(self.tmp, "x.tga")
        ImgUtils.save_image(gray, p, bit_depth=16)
        self.assertTrue(os.path.isfile(p))
        self.assertEqual(Image.open(p).mode, "L")

    # --- compression ----------------------------------------------------
    def test_dds_dxt5_compression(self):
        p = os.path.join(self.tmp, "c.dds")
        ImgUtils.save_image(self.img, p, compression="DXT5")
        self.assertEqual(ImgUtils.load_image(p).size, (8, 8))

    def test_dds_bc7_without_codec_raises_clearly(self):
        with self.assertRaises(ValueError) as ctx:
            ImgUtils.save_image(
                self.img, os.path.join(self.tmp, "x.dds"), compression="BC7"
            )
        self.assertIn("codec", str(ctx.exception).lower())

    def test_register_dds_codec_is_used_for_block_formats(self):
        calls = {}

        def fake_codec(im, name, compression):
            calls["args"] = (im.size, os.path.basename(name), compression)
            open(name, "wb").close()  # stand in for a real encoder

        original = ImgUtils._dds_codec
        try:
            ImgUtils.register_dds_codec(fake_codec)
            ImgUtils.save_image(
                self.img, os.path.join(self.tmp, "bc7.dds"), compression="BC7"
            )
            self.assertEqual(calls["args"], ((8, 8), "bc7.dds", "BC7"))
        finally:
            ImgUtils._dds_codec = original


class AtlasLayoutTest(unittest.TestCase):
    """ImgUtils.compute_atlas_layout — pure-geometry rect packer for atlasing."""

    @staticmethod
    def _area(rect):
        sx, sy, _, _ = rect
        return sx * sy

    @staticmethod
    def _overlap(a, b):
        ax, ay, aox, aoy = a
        bx, by, box, boy = b
        # rects: [ox, ox+sx) x [oy, oy+sy); overlap iff they intersect on both axes
        eps = 1e-9
        sep_x = aox + ax <= box + eps or box + bx <= aox + eps
        sep_y = aoy + ay <= boy + eps or boy + by <= aoy + eps
        return not (sep_x or sep_y)

    def _assert_tiles_unit_square(self, rects):
        # areas sum to 1 (full coverage) and no two rects overlap
        self.assertAlmostEqual(sum(self._area(r) for r in rects), 1.0, places=6)
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                self.assertFalse(
                    self._overlap(rects[i], rects[j]),
                    f"rects {i} {rects[i]} and {j} {rects[j]} overlap",
                )
        # every rect stays inside [0, 1]^2
        for sx, sy, ox, oy in rects:
            self.assertGreaterEqual(ox, -1e-9)
            self.assertGreaterEqual(oy, -1e-9)
            self.assertLessEqual(ox + sx, 1.0 + 1e-9)
            self.assertLessEqual(oy + sy, 1.0 + 1e-9)

    def test_empty(self):
        self.assertEqual(ImgUtils.compute_atlas_layout([]), [])

    def test_single_is_identity(self):
        self.assertEqual(ImgUtils.compute_atlas_layout([5.0]), [(1.0, 1.0, 0.0, 0.0)])

    def test_equal_weights_tile_and_are_equal_area(self):
        rects = ImgUtils.compute_atlas_layout([1.0] * 4)
        self._assert_tiles_unit_square(rects)
        for r in rects:
            self.assertAlmostEqual(self._area(r), 0.25, places=6)

    def test_area_is_proportional_to_weight(self):
        weights = [4.0, 2.0, 1.0, 1.0]
        rects = ImgUtils.compute_atlas_layout(weights)
        self._assert_tiles_unit_square(rects)
        total = sum(weights)
        for w, r in zip(weights, rects):
            self.assertAlmostEqual(self._area(r), w / total, places=6)

    def test_all_zero_falls_back_to_equal(self):
        rects = ImgUtils.compute_atlas_layout([0.0, 0.0, 0.0])
        self._assert_tiles_unit_square(rects)
        for r in rects:
            self.assertAlmostEqual(self._area(r), 1.0 / 3.0, places=6)

    def test_negative_weights_clamped(self):
        # a negative weight contributes 0 area but still gets a (degenerate) rect
        rects = ImgUtils.compute_atlas_layout([-5.0, 1.0, 1.0])
        self._assert_tiles_unit_square(rects)
        self.assertAlmostEqual(self._area(rects[0]), 0.0, places=6)

    def test_output_order_matches_input(self):
        # ordering is preserved even though packing sorts internally by weight
        rects = ImgUtils.compute_atlas_layout([1.0, 9.0])
        total = 10.0
        self.assertAlmostEqual(self._area(rects[0]), 1.0 / total, places=6)
        self.assertAlmostEqual(self._area(rects[1]), 9.0 / total, places=6)

    def test_zero_weight_shelf_still_tiles(self):
        # fewer positive weights than shelves -> a non-empty shelf with total
        # weight 0 (exercises the divide-by-zero guard). rows=2 forces it.
        rects = ImgUtils.compute_atlas_layout([10.0, 0.0, 0.0], rows=2)
        self._assert_tiles_unit_square(rects)
        self.assertAlmostEqual(self._area(rects[0]), 1.0, places=6)
        self.assertAlmostEqual(self._area(rects[1]), 0.0, places=6)
        self.assertAlmostEqual(self._area(rects[2]), 0.0, places=6)

    def test_single_row_override_tiles(self):
        rects = ImgUtils.compute_atlas_layout([1.0, 2.0, 3.0], rows=1)
        self._assert_tiles_unit_square(rects)
        # one shelf -> every rect is full height
        for sx, sy, ox, oy in rects:
            self.assertAlmostEqual(sy, 1.0, places=6)
            self.assertAlmostEqual(oy, 0.0, places=6)

    def test_many_items_tile_cleanly(self):
        for n in (2, 3, 5, 7, 16, 37):
            with self.subTest(n=n):
                rects = ImgUtils.compute_atlas_layout(list(range(1, n + 1)))
                self.assertEqual(len(rects), n)
                self._assert_tiles_unit_square(rects)

    @staticmethod
    def _worst_aspect(rects):
        return max(
            max(sx, sy) / min(sx, sy)
            for sx, sy, _ox, _oy in rects
            if sx > 1e-9 and sy > 1e-9
        )

    #: The ROOM_ENV production room's own weight spread, recovered from the
    #: cell areas of a delivered atlas (46 objects, ~50:1 range). A synthetic
    #: "one dominant item + N small ones" does NOT stand in for it: the packers
    #: separate by only 2.09 vs 1.91 there, so a test built on one would have
    #: passed under the algorithm it was written to replace.
    ROOM_WEIGHTS = (
        [59.5, 59.3, 59.3, 59.3, 59.3, 59.0, 59.0, 58.9]
        + [18.8, 18.8, 18.7, 18.7, 18.7]
        + [18.6] * 14
        + [18.5, 18.5, 18.5, 18.4, 18.2, 18.2, 18.2]
        + [12.5, 12.5, 12.4, 12.4, 9.8, 9.7]
        + [1.5] * 6
        + [1.4, 1.2]
    )

    def test_a_real_room_spread_keeps_every_cell_near_square(self):
        """A cell's two axes are two independent resolutions, and ``bake_atlas``
        renders each object AT its cell -- so a 2.6:1 cell spends 2.6x of one
        axis' resolution for nothing, whatever the cell's area.

        Measured on this spread: weight-balanced bisection (the predecessor)
        reaches **2.62:1** and squarification **2.02:1**, so the bound below
        fails under bisection rather than passing vacuously.
        """
        rects = ImgUtils.compute_atlas_layout(self.ROOM_WEIGHTS)
        self._assert_tiles_unit_square(rects)
        self.assertLess(self._worst_aspect(rects), 2.25, f"{self._worst_aspect(rects)}")

    def test_the_smallest_cell_keeps_a_usable_short_axis(self):
        """The short axis IS the cell's resolution. On this spread the smallest
        cell goes 27 px -> 32 px in a 1024 atlas -- before the gutter, which
        takes a fixed pixel border and so costs a small cell proportionally
        most."""
        rects = ImgUtils.compute_atlas_layout(self.ROOM_WEIGHTS)
        shortest = min(min(sx, sy) for sx, sy, _ox, _oy in rects) * 1024
        self.assertGreaterEqual(shortest, 30.0, f"{shortest:.1f}px")

    def test_area_stays_exactly_proportional_to_weight(self):
        """The squarification changes each cell's SHAPE, never its share."""
        weights = [7.0, 3.0, 3.0, 1.0, 0.5, 0.25]
        total = sum(weights)
        rects = ImgUtils.compute_atlas_layout(weights)
        for weight, (sx, sy, _ox, _oy) in zip(weights, rects):
            self.assertAlmostEqual(sx * sy, weight / total, places=9)


class AtlasPixelRectsTest(unittest.TestCase):
    """ImgUtils.atlas_pixel_rects — SSoT UV-rect → pixel-rect mapping (with flip)."""

    def test_full_rect_covers_whole_canvas(self):
        ((r0, r1, c0, c1),) = ImgUtils.atlas_pixel_rects([(1.0, 1.0, 0.0, 0.0)], 8)
        self.assertEqual((r0, r1, c0, c1), (0, 8, 0, 8))

    def test_uv_bottom_rect_lands_in_bottom_rows(self):
        # UV oy=0 (bottom half) -> image rows 4..8 (bottom) after the flip.
        ((r0, r1, c0, c1),) = ImgUtils.atlas_pixel_rects([(1.0, 0.5, 0.0, 0.0)], 8)
        self.assertEqual((r0, r1), (4, 8))

    def test_size_tuple_is_width_height(self):
        ((r0, r1, c0, c1),) = ImgUtils.atlas_pixel_rects([(1.0, 1.0, 0.0, 0.0)], (6, 4))
        self.assertEqual((r0, r1, c0, c1), (0, 4, 0, 6))

    def test_shared_edges_have_no_gap_or_overlap(self):
        rects = ImgUtils.compute_atlas_layout([1.0, 2.0, 3.0], rows=1)
        px = ImgUtils.atlas_pixel_rects(rects, 64)
        cols = sorted((c0, c1) for _r0, _r1, c0, c1 in px)
        self.assertEqual(cols[0][1], cols[1][0])  # neighbor boundaries meet
        self.assertEqual(cols[1][1], cols[2][0])  # exactly (same rounding)


class InsetAtlasRectsTest(unittest.TestCase):
    """ImgUtils.inset_atlas_rects — pixel gutter around each atlas rect."""

    def test_inset_frees_gutter_on_all_sides(self):
        ((sx, sy, ox, oy),) = ImgUtils.inset_atlas_rects([(1.0, 1.0, 0.0, 0.0)], 64, 4)
        self.assertAlmostEqual(ox, 4 / 64)
        self.assertAlmostEqual(oy, 4 / 64)
        self.assertAlmostEqual(sx, 1.0 - 8 / 64)
        self.assertAlmostEqual(sy, 1.0 - 8 / 64)

    def test_tiny_rect_is_protected(self):
        # A 4px-wide rect can't afford an 8px gutter: per-axis inset is capped
        # at a quarter of the extent, so content keeps at least half the rect.
        ((sx, _sy, ox, _oy),) = ImgUtils.inset_atlas_rects(
            [(4 / 64, 1.0, 0.0, 0.0)], 64, 8
        )
        self.assertGreaterEqual(sx, (4 / 64) / 2)
        self.assertLess(ox, 4 / 64)  # inset stayed inside the original rect

    def test_inset_rects_remain_inside_originals(self):
        rects = ImgUtils.compute_atlas_layout([1.0, 5.0, 2.0])
        inset = ImgUtils.inset_atlas_rects(rects, 128, 4)
        for (sx, sy, ox, oy), (isx, isy, iox, ioy) in zip(rects, inset):
            self.assertGreaterEqual(iox, ox)
            self.assertGreaterEqual(ioy, oy)
            self.assertLessEqual(iox + isx, ox + sx + 1e-9)
            self.assertLessEqual(ioy + isy, oy + sy + 1e-9)


class SnapAtlasRectsTest(unittest.TestCase):
    """ImgUtils.snap_atlas_rects — published rects agree with written texels."""

    def test_snapped_rect_edges_land_on_texel_grid(self):
        rects = ImgUtils.inset_atlas_rects(
            ImgUtils.compute_atlas_layout([3.0, 1.0, 2.0, 5.0]), 256, 4
        )
        for sx, sy, ox, oy in ImgUtils.snap_atlas_rects(rects, 256):
            for edge in (ox * 256, oy * 256, (ox + sx) * 256, (oy + sy) * 256):
                self.assertAlmostEqual(edge, round(edge), places=6)

    def test_snap_is_idempotent_and_matches_pixel_rects(self):
        # The defect this exists for: assemble_atlas writes at rounded pixel
        # edges while the un-snapped float rect is what got published -- up to
        # half a texel of gutter sampled along every rect edge. Snapping must
        # make atlas_pixel_rects(snapped) == atlas_pixel_rects(original) and
        # a second snap a no-op.
        rects = ImgUtils.inset_atlas_rects(
            ImgUtils.compute_atlas_layout([1.0, 1.0, 1.0, 1.0, 7.0]), 128, 2
        )
        snapped = ImgUtils.snap_atlas_rects(rects, 128)
        self.assertEqual(
            ImgUtils.atlas_pixel_rects(rects, 128),
            ImgUtils.atlas_pixel_rects(snapped, 128),
        )
        self.assertEqual(snapped, ImgUtils.snap_atlas_rects(snapped, 128))

    def test_degenerate_rect_passes_through(self):
        (rect,) = ImgUtils.snap_atlas_rects([(0.0, 0.5, 0.25, 0.25)], 64)
        self.assertEqual(rect, (0.0, 0.5, 0.25, 0.25))


class PackAtlasRectsTest(unittest.TestCase):
    """ImgUtils.pack_atlas_rects -- uniform-density, aspect-true, gutter-safe cells."""

    @staticmethod
    def _skewed(count=60, seed=7):
        import random

        rng = random.Random(seed)
        # A room's spread: a few large surfaces, many small props.
        return [
            (rng.uniform(0.05, 1.0) ** 2 * 6.0, rng.uniform(0.05, 1.0) ** 2 * 6.0)
            for _ in range(count)
        ]

    @staticmethod
    def _gap(a, b):
        ar0, ar1, ac0, ac1 = a
        br0, br1, bc0, bc1 = b
        return max(bc0 - ac1, ac0 - bc1, br0 - ar1, ar0 - br1)

    def test_every_cell_keeps_its_gutter_at_a_low_resolution(self):
        """The production report: at a low resolution neighboring cells met
        with no gutter (the tiled layout's inset shrinks with its cell) and a
        cell under a texel vanished while its object still sampled there. Every
        cell must stay 2 x gutter from every other at every resolution."""
        extents = self._skewed()
        for size in (256, 512, 1024):
            rects = ImgUtils.pack_atlas_rects(extents, size, gutter=2, min_texels=4)
            px = ImgUtils.atlas_pixel_rects(rects, size)
            for i, (r0, r1, c0, c1) in enumerate(px):
                self.assertGreaterEqual(min(r1 - r0, c1 - c0), 4, (size, i))
                self.assertGreaterEqual(min(r0, c0), 2)
                self.assertLessEqual(max(r1, c1), size - 2)
                for j in range(i):
                    self.assertGreaterEqual(self._gap(px[i], px[j]), 4, (size, i, j))

    def test_the_tiled_layout_this_replaces_loses_the_gutter_there(self):
        """Pins why the packer exists: the same set through compute_atlas_layout
        + inset + snap at 256 leaves cells touching (or under a texel)."""
        extents = self._skewed()
        tiled = ImgUtils.snap_atlas_rects(
            ImgUtils.inset_atlas_rects(
                ImgUtils.compute_atlas_layout([w * h for w, h in extents]), 256, 2
            ),
            256,
        )
        px = ImgUtils.atlas_pixel_rects(tiled, 256)
        worst = min(self._gap(px[i], px[j]) for i in range(len(px)) for j in range(i))
        self.assertLess(worst, 4)

    def test_rects_are_texel_exact_and_round_trip_through_pixel_rects(self):
        rects = ImgUtils.pack_atlas_rects(self._skewed(20), 512)
        for sx, sy, ox, oy in rects:
            for edge in (ox * 512, oy * 512, (ox + sx) * 512, (oy + sy) * 512):
                self.assertAlmostEqual(edge, round(edge), places=9)
        self.assertEqual(
            ImgUtils.atlas_pixel_rects(rects, 512),
            ImgUtils.atlas_pixel_rects(ImgUtils.snap_atlas_rects(rects, 512), 512),
        )

    def test_one_density_for_every_item(self):
        extents = [(4.0, 1.0), (1.0, 1.0), (2.0, 2.0), (1.0, 3.0)]
        rects = ImgUtils.pack_atlas_rects(extents, 1024, gutter=4, min_texels=4)
        densities = [
            (sx * 1024 / w, sy * 1024 / h)
            for (sx, sy, _ox, _oy), (w, h) in zip(rects, extents)
        ]
        flat = [d for pair in densities for d in pair]
        self.assertLess(max(flat) / min(flat), 1.05)

    def test_items_free_to_take_any_shape_take_the_densest(self):
        """A production cabinet's four cells filled 54% of their atlas: fixed
        shapes leave a square partly empty. An item whose layout can be re-laid
        (``None`` extent, its surface area given) takes the whole-number shape
        that packs the group densest, sized for *fill* coverage; fixed items
        keep theirs."""
        areas = [256.0, 45.0, 17.0, 0.6]  # the cabinet's body and doors
        fixed = [ImgUtils.atlas_extent(a, None, fill=0.8) for a in areas]  # all square
        square = ImgUtils.pack_atlas_rects(fixed, 1024, gutter=4)
        free = ImgUtils.pack_atlas_shapes(
            [None] * 4, areas, 1024, gutter=4, fill=0.8
        )
        # At one density a cell's area is that density squared times its
        # item's area over its fill, so the cells' total is the density's.
        self.assertGreater(
            sum(r[0] * r[1] for r in free), sum(r[0] * r[1] for r in square) * 1.1
        )
        # A fixed item keeps its own shape.
        mixed = ImgUtils.pack_atlas_shapes([(4.0, 1.0), None], [4.0, 9.0], 512, gutter=2)
        self.assertAlmostEqual(mixed[0][0] / mixed[0][1], 4.0, delta=0.2)

    def test_items_of_no_size_pack_at_the_least_cell(self):
        """Every item of zero width (a free item of no surface): no density to
        search, so each takes the least cell, as pack_atlas_rects packs them."""
        self.assertEqual(
            ImgUtils.pack_atlas_shapes([None], [0.0], 512),
            ImgUtils.pack_atlas_rects([(0.0, 0.0)], 512),
        )
        self.assertEqual(len(ImgUtils.pack_atlas_shapes([None, None], [0.0, 0.0], 512)), 2)

    def test_one_long_item_does_not_starve_the_rest(self):
        """A cell in its surface's shape can be longer than the atlas at the
        group's density (a 30 m corridor wall laid out in a square): it folds
        toward square at its own area, and every other item keeps the density
        it has beside an item of that area in a square."""
        rest = [(1.0, 1.0)] * 20
        long_px = ImgUtils.atlas_pixel_rects(
            ImgUtils.pack_atlas_rects([(100.0, 1.0)] + rest, 256), 256
        )
        square_px = ImgUtils.atlas_pixel_rects(
            ImgUtils.pack_atlas_rects([(10.0, 10.0)] + rest, 256), 256
        )
        side = min(c1 - c0 for _r0, _r1, c0, c1 in long_px[1:])
        self.assertGreaterEqual(
            side, 0.8 * min(c1 - c0 for *_r, c0, c1 in square_px[1:])
        )

    def test_none_when_nothing_could_fit_and_empty_for_no_items(self):
        self.assertEqual(ImgUtils.pack_atlas_rects([], 64), [])
        self.assertIsNone(
            ImgUtils.pack_atlas_rects([(1.0, 1.0)] * 400, 64, gutter=2, min_texels=4)
        )

    def test_extent_scales_a_layout_to_its_surface(self):
        # A layout covering a quarter of its box carries twice the side of one
        # covering all of it, for the same surface: its islands keep density.
        full = ImgUtils.atlas_extent(4.0, uv_area=1.0)
        sparse = ImgUtils.atlas_extent(4.0, uv_area=0.25)
        self.assertAlmostEqual(full[0], 2.0)
        self.assertAlmostEqual(sparse[0], 4.0)
        # A cropped box keeps the crop's aspect.
        w, h = ImgUtils.atlas_extent(1.0, uv_area=0.1, extent=(0.5, 0.2))
        self.assertAlmostEqual(w / h, 2.5)
        # Unknown coverage assumes the fill.
        self.assertAlmostEqual(
            ImgUtils.atlas_extent(3.0, None, fill=0.75)[0], (3.0 / 0.75) ** 0.5
        )

    @staticmethod
    def _rectangle(width, height, uv_width=1.0, uv_height=1.0):
        """A width x height quad (two triangles) laid onto a uv_width x uv_height box."""
        import numpy as np

        corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
        points = np.array([(x * width, y * height, 0.0) for x, y in corners])
        uvs = np.array([(x * uv_width, y * uv_height) for x, y in corners])
        tris = [(0, 1, 2), (0, 2, 3)]
        return points[tris], uvs[tris]

    def test_axis_scale_reads_the_surface_each_uv_axis_spans(self):
        # A 4 x 1 panel whose layout fills the square (a production room's
        # walls and baseboards are laid out so): 4 units per u, 1 per v.
        su, sv = ImgUtils.uv_axis_scale(*self._rectangle(4.0, 1.0))
        self.assertAlmostEqual(su, 4.0)
        self.assertAlmostEqual(sv, 1.0)
        # The same panel laid out in its own shape: one scale on both axes.
        su, sv = ImgUtils.uv_axis_scale(*self._rectangle(4.0, 1.0, 1.0, 0.25))
        self.assertAlmostEqual(su / sv, 1.0)
        # Mirrored or rotated in the layout: the lengths do not change.
        points, uvs = self._rectangle(4.0, 1.0)
        su, sv = ImgUtils.uv_axis_scale(points, uvs[..., ::-1] * [1.0, -1.0])
        self.assertAlmostEqual(su, 1.0)
        self.assertAlmostEqual(sv, 4.0)

    def test_axis_scale_shrugs_off_a_sliver(self):
        """A triangle with almost no uv area has an almost infinite derivative
        (a concave n-gon's fan, a pole's collapsed uvs): it owns no texels and
        must not swing the layout's reading. A root mean square read this
        panel as 0.001 instead of 4."""
        import numpy as np

        points, uvs = self._rectangle(4.0, 1.0)
        sliver_points = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        sliver_uvs = np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1e-7]]])
        su, sv = ImgUtils.uv_axis_scale(
            np.concatenate([points, sliver_points]), np.concatenate([uvs, sliver_uvs])
        )
        self.assertAlmostEqual(su / sv, 4.0, delta=0.04)

    def test_axis_scale_is_none_without_a_layout(self):
        import numpy as np

        points, uvs = self._rectangle(4.0, 1.0)
        self.assertIsNone(ImgUtils.uv_axis_scale(points, np.zeros_like(uvs)))
        self.assertIsNone(
            ImgUtils.uv_axis_scale(np.zeros((0, 3, 3)), np.zeros((0, 3, 2)))
        )

    def test_extent_turns_a_stretched_layout_to_its_surfaces_shape(self):
        """A layout that fills its square whatever the surface's shape ships
        stretched texels in a square cell (a production baseboard: 13 x 395 cm in a
        square, 6 texels/cm up its height and 0.2 along it). Its extent takes
        the surface's shape, at the same density."""
        w, h = ImgUtils.atlas_extent(4.0, uv_area=1.0, stretch=4.0)
        self.assertAlmostEqual(w, 4.0)
        self.assertAlmostEqual(h, 1.0)
        self.assertAlmostEqual(w * h, 4.0)  # the density is the area's, unchanged
        # A crop box first, then the stretch: the box measured on the surface.
        w, h = ImgUtils.atlas_extent(1.0, uv_area=0.1, extent=(0.5, 0.2), stretch=0.25)
        self.assertAlmostEqual(w / h, 2.5 * 0.25)

    def test_layout_extent_reads_the_box_the_coverage_and_the_stretch(self):
        """The bakers' one reading of a layout: its triangles give the box the
        pack places (cropped to the islands when they leave real dead space),
        the coverage the density is measured over, and the stretch is undone."""
        import numpy as np

        _points, full = self._rectangle(4.0, 1.0)
        self.assertEqual(
            ImgUtils.atlas_layout_extent(4.0, full), ImgUtils.atlas_extent(4.0, 1.0)
        )
        # Islands in a quarter of the square's width: the crop's box, and its area.
        strip = full * [0.25, 1.0]
        w, h = ImgUtils.atlas_layout_extent(1.0, strip, max_coverage=0.85)
        self.assertAlmostEqual(w / h, 0.25)
        self.assertAlmostEqual(w * h, 1.0)  # covered all of its box: area 1
        # The stretch passes through.
        self.assertEqual(
            ImgUtils.atlas_layout_extent(4.0, full, stretch=4.0),
            ImgUtils.atlas_extent(4.0, 1.0, stretch=4.0),
        )
        # No layout yet: an unwrap covering *fill* of a square, stretch ignored.
        for none in (None, np.zeros((0, 3, 2))):
            self.assertEqual(
                ImgUtils.atlas_layout_extent(3.0, none, stretch=9.0, fill=0.75),
                ImgUtils.atlas_extent(3.0, None, (1.0, 1.0), 0.75),
            )


class CropToUvBboxTest(unittest.TestCase):
    """ImgUtils.crop_to_uv_bbox / uv_crop_extent -- a partial island fills its cell."""

    def test_crop_admits_no_edge_extension_texel(self):
        # The production seam: a crop padded a whole texel past the island's
        # high edge, and an edge-extension texel is not this object's lighting
        # (a point just past a wall panel's edge bakes dark). A source whose
        # island region is uniform must crop to island texels ONLY.
        import numpy as np

        img = np.full((24, 24, 3), 9.0, np.float32)  # outside: an extreme value
        img[6:18, 6:18] = 1.0  # island u/v [0.25, 0.75] -> texels 6..18
        cropped, rect, bounds = ImgUtils.crop_to_uv_bbox(
            img, (0.25, 0.25, 0.75, 0.75), [0.5, 0.5, 0.0, 0.0]
        )
        self.assertEqual(float(cropped.max()), 1.0, "an extension texel leaked in")
        self.assertEqual(bounds, (0.25, 0.25, 0.75, 0.75))
        sx, sy, ox, oy = rect  # the cropped region still maps onto the whole cell
        self.assertAlmostEqual(ox + sx * 0.25, 0.0, places=6)
        self.assertAlmostEqual(ox + sx * 0.75, 0.5, places=6)

    def test_a_near_full_or_missing_island_is_not_cropped(self):
        import numpy as np

        img = np.ones((16, 16, 3), np.float32)
        cell = [0.5, 0.5, 0.25, 0.0]
        for bbox in (None, (0.02, 0.03, 0.97, 0.98), (0.4, 0.4, 0.4, 0.9)):
            out, rect, bounds = ImgUtils.crop_to_uv_bbox(img, bbox, cell)
            self.assertIs(out, img, bbox)
            self.assertEqual((rect, bounds), (cell, (0.0, 0.0, 1.0, 1.0)), bbox)

    def test_extent_is_what_the_crop_keeps(self):
        self.assertEqual(ImgUtils.uv_crop_extent(None), (1.0, 1.0))
        self.assertEqual(ImgUtils.uv_crop_extent((0.0, 0.0, 0.9, 0.95)), (1.0, 1.0))
        eu, ev = ImgUtils.uv_crop_extent((0.0, 0.004, 0.332, 0.996))
        self.assertAlmostEqual(eu, 0.332)
        self.assertAlmostEqual(ev, 0.992)


class InsetRectsToTexelCentersTest(unittest.TestCase):
    """ImgUtils.inset_rects_to_texel_centers — edge UVs sample border-texel centers.

    The defect this exists for: a rect edge on a texel BOUNDARY makes every
    bilinear tap along a shared 3D edge split onto the neighboring item's
    gutter texel — up to 50% of the tap's weight reading another item's
    lighting.
    """

    def test_full_span_edges_move_to_border_texel_centers(self):
        # A snapped cell [32..64) x [0..32) px at 128: uv 0/1 must map to the
        # centers of the border texels (32.5 / 63.5), not the boundaries.
        (sx, sy, ox, oy) = ImgUtils.inset_rects_to_texel_centers(
            [(0.25, 0.25, 0.25, 0.0)], 128
        )[0]
        self.assertAlmostEqual(ox * 128, 32.5, places=6)
        self.assertAlmostEqual((ox + sx) * 128, 63.5, places=6)
        self.assertAlmostEqual(oy * 128, 0.5, places=6)
        self.assertAlmostEqual((oy + sy) * 128, 31.5, places=6)

    def test_partial_bbox_maps_island_edges_to_centers(self):
        # Crop-composed production case: island u [0.0013, 0.332] folded so it
        # spans an ~30px cell. The ISLAND edges (not the rect's 0/1) must land
        # on texel centers, and interior mapping stays within half a texel.
        rect = (0.3448275862068966, 0.12890625, 0.48046875, 0.15234375)
        bbox = (0.001292, 0.003876, 0.332041, 0.996124)
        (sx, sy, ox, oy) = ImgUtils.inset_rects_to_texel_centers(
            [rect], 256, bboxes=[bbox]
        )[0]
        for uv, px in ((bbox[0], None), (bbox[2], None)):
            edge = (ox + sx * uv) * 256
            self.assertAlmostEqual(edge % 1.0, 0.5, places=6, msg=f"u={uv} -> {edge}")
        for vv in (bbox[1], bbox[3]):
            edge = (oy + sy * vv) * 256
            self.assertAlmostEqual(edge % 1.0, 0.5, places=6, msg=f"v={vv} -> {edge}")
        # Interior samples shift by less than one texel vs the original rect.
        u_mid = (bbox[0] + bbox[2]) / 2
        self.assertLess(abs((ox + sx * u_mid) - (rect[2] + rect[0] * u_mid)) * 256, 1.0)

    def test_none_bbox_entry_means_full_coverage(self):
        rects = [(0.5, 0.5, 0.0, 0.0), (0.5, 0.5, 0.5, 0.5)]
        with_none = ImgUtils.inset_rects_to_texel_centers(
            rects, 64, bboxes=[None, None]
        )
        without = ImgUtils.inset_rects_to_texel_centers(rects, 64)
        self.assertEqual(with_none, without)

    def test_sub_two_texel_content_passes_through(self):
        # One-texel-wide content has no interior to stretch across.
        (rect,) = ImgUtils.inset_rects_to_texel_centers([(1 / 64, 0.5, 0.0, 0.0)], 64)
        self.assertEqual(rect, (1 / 64, 0.5, 0.0, 0.0))

    def test_exact_boundary_is_float_noise_tolerant(self):
        # Edges arriving a hair past an exact texel boundary must not gain or
        # lose a texel to floor/ceil.
        noisy = (0.25 + 1e-9, 0.25, 0.25 - 1e-9, 0.0)
        clean = (0.25, 0.25, 0.25, 0.0)
        self.assertEqual(
            ImgUtils.inset_rects_to_texel_centers([noisy], 128),
            ImgUtils.inset_rects_to_texel_centers([clean], 128),
        )


class ConvertSceneLinearTest(unittest.TestCase):
    """ImgUtils.convert_scene_linear -- linear light between colour-space primaries.

    The defect this exists for: Arnold renders, and arnoldRenderToTexture
    writes, in the scene's rendering space -- ACEScg by default -- and every
    lightmap consumer reads linear Rec.709. A pure-red sRGB texture baked to
    (0.611, 0.070, 0.021) (measured, mtoa 5.5, 2026-10-02), and a production
    room's lightmap shipped its lighting tint ~30% under-saturated.
    """

    # What Maya's default config makes of a pure-red sRGB texel in ACEScg.
    ACESCG_RED = (0.6131, 0.0702, 0.0206)

    def test_acescg_red_comes_back_rec709_red(self):
        img = np.array([[self.ACESCG_RED]], np.float32)
        out = ImgUtils.convert_scene_linear(img, "ACEScg")
        np.testing.assert_allclose(out[0, 0], (1.0, 0.0, 0.0), atol=1e-3)

    def test_white_is_white_in_every_space(self):
        img = np.ones((2, 2, 3), np.float32)
        for space in (
            "ACEScg",
            "ACES2065-1",
            "scene-linear DCI-P3 D65",
            "scene-linear Rec.2020",
        ):
            np.testing.assert_allclose(
                ImgUtils.convert_scene_linear(img, space), img, atol=1e-5, err_msg=space
            )

    def test_the_same_space_is_untouched(self):
        img = np.random.default_rng(0).random((4, 4, 3)).astype(np.float32)
        out = ImgUtils.convert_scene_linear(img, "scene-linear Rec.709-sRGB")
        np.testing.assert_array_equal(out, img)

    def test_bgr_order_and_alpha_ride_through(self):
        img = np.array([[self.ACESCG_RED[::-1] + (0.25,)]], np.float32)  # BGRA
        out = ImgUtils.convert_scene_linear(img, "ACEScg", bgr=True)
        np.testing.assert_allclose(out[0, 0], (0.0, 0.0, 1.0, 0.25), atol=1e-3)

    def test_an_aces_config_name_resolves_to_the_same_space(self):
        img = np.array([[self.ACESCG_RED]], np.float32)
        a = ImgUtils.convert_scene_linear(img, "ACEScg")
        b = ImgUtils.convert_scene_linear(
            img, "ACES - ACEScg", "Utility - Linear - sRGB"
        )
        np.testing.assert_allclose(a, b, atol=2e-3)
        # Blender 5.1's config (datafiles/colormanagement/config.ocio): its
        # names and aliases for the same spaces. Several raised KeyError.
        for name, space in (
            ("Linear Rec.709", "scene-linear Rec.709-sRGB"),
            ("Linear BT.709", "scene-linear Rec.709-sRGB"),
            ("lin_rec709_srgb", "scene-linear Rec.709-sRGB"),
            ("lin_rec709_scene", "scene-linear Rec.709-sRGB"),
            ("Linear DCI-P3 D65", "scene-linear DCI-P3 D65"),
            ("lin_p3d65_scene", "scene-linear DCI-P3 D65"),
            ("Linear BT.2020", "scene-linear Rec.2020"),
            ("lin_rec2020_scene", "scene-linear Rec.2020"),
            ("Linear ACEScg", "ACEScg"),
            ("lin_ap1_scene", "ACEScg"),
            ("Linear ACES", "ACES2065-1"),
            ("lin_ap0_scene", "ACES2065-1"),
        ):
            with self.subTest(name=name):
                np.testing.assert_array_equal(
                    ImgUtils.convert_scene_linear(img, name),
                    ImgUtils.convert_scene_linear(img, space),
                )

    def test_an_unknown_space_raises(self):
        with self.assertRaises(KeyError):
            ImgUtils.convert_scene_linear(np.ones((1, 1, 3)), "ARRI LogC (v3-EI800)")


class BlackbodyRgbTest(unittest.TestCase):
    """ImgUtils.blackbody_rgb -- USD's reference blackbody, what a light
    statement's ``colorTemperature`` means: linear Rec.709 at luminance 1.
    Added: 2026-12-04"""

    def test_4500_kelvin_is_usds_color(self):
        np.testing.assert_allclose(
            ImgUtils.blackbody_rgb(4500), (1.3009, 0.9456, 0.6526), atol=1e-3
        )

    def test_its_luminance_is_one(self):
        for kelvin in (1000, 2700, 4500, 6500, 9000, 10000):
            r, g, b = ImgUtils.blackbody_rgb(kelvin)
            self.assertAlmostEqual(
                0.2126 * r + 0.7152 * g + 0.0722 * b, 1.0, places=6, msg=kelvin
            )

    def test_a_temperature_outside_its_table_is_the_tables_end(self):
        self.assertEqual(ImgUtils.blackbody_rgb(500), ImgUtils.blackbody_rgb(1000))
        self.assertEqual(ImgUtils.blackbody_rgb(20000), ImgUtils.blackbody_rgb(10000))

    def test_the_vendored_copy_matches_usd(self):
        """The copy's drift guard: USD's own function, where pxr imports."""
        try:
            from pxr import UsdLux
        except ImportError:
            self.skipTest("pxr (usd-core) is not installed")
        for kelvin in range(800, 12001, 25):
            np.testing.assert_allclose(
                ImgUtils.blackbody_rgb(kelvin),
                tuple(UsdLux.BlackbodyTemperatureAsRgb(kelvin)),
                atol=2e-6,  # USD evaluates in float32
                err_msg=str(kelvin),
            )


class ResizeIntoCellTest(unittest.TestCase):
    """ImgUtils.resize_into_cell -- a tile resampled into the cell it is published in.

    The defect this exists for: atlas tiles were resized EDGE-TO-EDGE into
    their cells (INTER_AREA) while their rects are published with the source
    edges on border-texel CENTERS (:meth:`inset_rects_to_texel_centers`), so
    every edge sample read content from half a texel inside; and the border
    ring a partial coverage left was refilled from the ring inside it. On a
    production room's 18-texel wall cells two coplanar panels met with a 31%
    step under a perfectly smooth light field.
    """

    def _ramp(self, w=64, h=8):
        x = np.arange(w, dtype=np.float32) + 0.5  # texel centers
        return np.tile(x[None, :], (h, 1)), x

    def test_edge_centers_land_source_edges_on_border_texel_centers(self):
        img, _x = self._ramp(64)
        out, cov = ImgUtils.resize_into_cell(img, (9, 4), edge_centers=True)
        self.assertEqual(out.shape, (4, 9))
        step = 64 / 8  # output centers span the source edge to edge
        # Interior texels: a box mean of a ramp is its centre.
        for i in range(1, 8):
            self.assertAlmostEqual(float(out[0, i]), i * step, places=4)
        # Border texels average the half of their footprint inside the source.
        self.assertAlmostEqual(float(out[0, 0]), step / 4, places=4)
        self.assertAlmostEqual(float(out[0, 8]), 64 - step / 4, places=4)
        np.testing.assert_allclose(cov, 1.0)

    def test_without_edge_centers_it_is_a_plain_area_resize(self):
        rng = np.random.default_rng(3)
        img = rng.random((32, 48, 3)).astype(np.float32)
        out, _cov = ImgUtils.resize_into_cell(img, (12, 8), edge_centers=False)
        blocks = img.reshape(8, 4, 12, 4, 3).mean(axis=(1, 3))
        np.testing.assert_allclose(out, blocks, rtol=1e-5, atol=1e-6)

    def test_coverage_weights_out_the_gutter(self):
        # Left half island at 2.0, right half gutter garbage (coverage 0).
        img = np.zeros((8, 8, 3), np.float32)
        img[:, :4] = 2.0
        img[:, 4:] = 50.0
        coverage = np.zeros((8, 8), np.float32)
        coverage[:, :4] = 1.0
        out, cov = ImgUtils.resize_into_cell(
            img, (1, 1), coverage=coverage, edge_centers=False
        )
        np.testing.assert_allclose(out[0, 0], 2.0, rtol=1e-6)
        self.assertAlmostEqual(float(cov[0, 0]), 0.5, places=6)

    def test_uncovered_cell_texels_are_zero_with_zero_coverage(self):
        img = np.full((8, 8), 3.0, np.float32)
        coverage = np.zeros((8, 8), np.float32)
        coverage[:, :2] = 1.0
        out, cov = ImgUtils.resize_into_cell(
            img, (4, 1), coverage=coverage, edge_centers=False
        )
        self.assertEqual(float(cov[0, 3]), 0.0)
        self.assertEqual(float(out[0, 3]), 0.0)
        self.assertAlmostEqual(float(out[0, 0]), 3.0, places=6)

    def test_hdr_peak_does_not_cost_distant_texels_precision(self):
        img = np.ones((1024, 1024), np.float32)
        img[-1, -1] = 65504.0
        out, _cov = ImgUtils.resize_into_cell(img, (64, 64), edge_centers=True)
        np.testing.assert_allclose(out[:32, :32], 1.0, rtol=0, atol=1e-6)

    def test_sub_two_texel_cell_is_never_edge_centred(self):
        # inset_rects_to_texel_centers passes such a rect through unchanged,
        # so the resample must not centre it either (on EITHER axis).
        img, _x = self._ramp(64)
        a, _ = ImgUtils.resize_into_cell(img, (9, 1), edge_centers=True)
        b, _ = ImgUtils.resize_into_cell(img, (9, 1), edge_centers=False)
        np.testing.assert_allclose(a, b)

    def test_two_panels_meet_without_a_step_under_a_smooth_field(self):
        # The production symptom, end to end through the published mapping.
        n, ss, panel = 18, 14, 3.94
        u = (np.arange(n * ss) + 0.5) / (n * ss)

        def field(x):
            return 1.0 + 1.5 * np.exp(-((x - panel - 0.35) ** 2) / (2 * 0.7**2))

        cells = []
        for x0 in (0.0, panel):
            src = np.tile(field(x0 + u * panel)[None, :], (4, 1)).astype(np.float32)
            cells.append(ImgUtils.resize_into_cell(src, (n, 2), edge_centers=True)[0])
        # Published: source edges on border-texel centers -> u=1 / u=0 read the
        # border texels themselves.
        a, b = float(cells[0][0, -1]), float(cells[1][0, 0])
        self.assertLess(abs(a - b) / ((a + b) / 2), 0.06)


class StitchSeamsTest(unittest.TestCase):
    """ImgUtils.stitch_seams -- two cells that meet at a 3D edge read ONE value there.

    The defect this exists for: every wall panel of a production room is its
    own atlas cell with its own sampling noise, so two coplanar panels showed a
    step along every shared edge however well each cell was finished.
    """

    def _two_cells(self):
        img = np.zeros((8, 20, 3), np.float32)
        img[:, 1:9] = 1.0  # cell A, texels 1..8
        img[:, 11:19] = 1.3  # cell B, texels 11..18
        # The shared edge: A's right border-texel centre (x=8) meets B's left (x=11).
        ys = np.linspace(0.0, 7.0, 15)
        pairs = np.stack([np.full_like(ys, 8.0), ys, np.full_like(ys, 11.0), ys], 1)
        return img, pairs

    def test_both_sides_read_one_value(self):
        img, pairs = self._two_cells()
        out = ImgUtils.stitch_seams(img, pairs)
        a = out[:, 8].mean(axis=1)
        b = out[:, 11].mean(axis=1)
        np.testing.assert_allclose(a, b, atol=2e-3)
        # Met halfway: neither side is simply copied onto the other.
        self.assertGreater(float(a.mean()), 1.05)
        self.assertLess(float(a.mean()), 1.25)

    def test_only_the_tapped_texels_move(self):
        img, pairs = self._two_cells()
        out = ImgUtils.stitch_seams(img, pairs)
        untouched = np.ones(img.shape[:2], bool)
        untouched[:, [8, 11]] = False
        np.testing.assert_array_equal(out[untouched], img[untouched])

    def test_a_sample_between_texels_is_matched_as_sampled(self):
        img, _ = self._two_cells()
        img[:, 7] = 0.8  # a ramp inside A
        pairs = np.array([[7.6, 3.0, 11.0, 3.0]])
        out = ImgUtils.stitch_seams(img, pairs)

        def bilinear(a, x, y):
            x0, y0 = int(np.floor(x)), int(np.floor(y))
            fx, fy = x - x0, y - y0
            return (
                a[y0, x0] * (1 - fx) * (1 - fy)
                + a[y0, x0 + 1] * fx * (1 - fy)
                + a[y0 + 1, x0] * (1 - fx) * fy
                + a[y0 + 1, x0 + 1] * fx * fy
            )

        np.testing.assert_allclose(
            bilinear(out, 7.6, 3.0), bilinear(out, 11.0, 3.0), atol=2e-3
        )

    def test_no_pairs_is_a_copy(self):
        img, _ = self._two_cells()
        out = ImgUtils.stitch_seams(img, np.zeros((0, 4)))
        np.testing.assert_array_equal(out, img)
        self.assertIsNot(out, img)

    def test_an_8bit_image_saturates_instead_of_wrapping(self):
        """Solved in float and cast straight back, a tap pushed past 255
        WRAPPED: a bright texel beside dark ones, raised to make its read meet
        the other side's, came back 79 where the solve said 335."""
        img = np.zeros((4, 8), np.uint8)
        img[1, 1] = 250
        img[1, 2] = img[2, 1] = img[2, 2] = 10
        img[1, 5] = 240
        pairs = np.array([[1.5, 1.5, 5.0, 1.0]])  # a 4-tap read against one texel
        out = ImgUtils.stitch_seams(img, pairs)
        solved = ImgUtils.stitch_seams(img.astype(np.float32), pairs)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out[1, 1]), 255)
        np.testing.assert_array_equal(
            out, np.clip(np.rint(solved), 0, 255).astype(np.uint8)
        )

    def test_held_texels_never_change_and_the_pair_still_meets(self):
        """One-sided: a cell the caller holds -- another object's lighting in
        an atlas re-baked in place -- keeps every texel, and the free side
        moves the WHOLE way to meet it rather than half."""
        img, pairs = self._two_cells()
        hold = np.zeros(img.shape[:2], bool)
        hold[:, 1:9] = True  # cell A
        out = ImgUtils.stitch_seams(img, pairs, hold=hold)
        np.testing.assert_array_equal(out[hold], img[hold])
        np.testing.assert_allclose(
            out[:, 11].mean(axis=1), out[:, 8].mean(axis=1), atol=2e-3
        )
        np.testing.assert_allclose(out[:, 11], 1.0, atol=2e-3)

    def test_a_partly_held_read_moves_its_free_taps_only(self):
        img, _ = self._two_cells()
        img[:, 7] = 0.8
        hold = np.zeros(img.shape[:2], bool)
        hold[:, 7] = True  # one of the read's two taps
        pairs = np.array([[7.5, 3.0, 11.0, 3.0]])
        out = ImgUtils.stitch_seams(img, pairs, hold=hold)
        np.testing.assert_array_equal(out[hold], img[hold])
        a = 0.5 * (out[3, 7] + out[3, 8])
        np.testing.assert_allclose(a, out[3, 11], atol=2e-3)

    def test_a_pair_held_on_both_sides_is_left_as_it_is(self):
        img, pairs = self._two_cells()
        out = ImgUtils.stitch_seams(img, pairs, hold=np.ones(img.shape[:2], bool))
        np.testing.assert_array_equal(out, img)

    def test_an_empty_hold_is_the_two_sided_solve(self):
        img, pairs = self._two_cells()
        np.testing.assert_array_equal(
            ImgUtils.stitch_seams(img, pairs, hold=np.zeros(img.shape[:2], bool)),
            ImgUtils.stitch_seams(img, pairs),
        )

    def test_a_hold_of_another_shape_raises(self):
        img, pairs = self._two_cells()
        with self.assertRaises(ValueError):
            ImgUtils.stitch_seams(img, pairs, hold=np.zeros((2, 2), bool))


class AtlasSeamPairsTest(unittest.TestCase):
    """ImgUtils.atlas_seam_pairs -- which atlas positions are one 3D point of a shared edge.

    The correspondence stitch_seams needs: matched only between coplanar
    members on opposite sides of an edge they both run along (mayatk's and
    blendertk's lightmap atlas, 2026-10-02 / 2026-10-16).
    """

    SIZE = 64

    @staticmethod
    def _quad(x0, x1, y0, y1, z=0.0, normal=(0.0, 0.0, 1.0)):
        """A flat quad's four open edges, its lightmap UV the unit square over it."""
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2, z])
        rows = []
        for k in range(4):
            pa = np.array([*corners[k], z])
            pb = np.array([*corners[(k + 1) % 4], z])
            along = (pb - pa) / np.linalg.norm(pb - pa)
            inward = (centre - pa) - ((centre - pa) @ along) * along
            rows.append([*pa, *pb, *uvs[k], *uvs[(k + 1) % 4], *normal, *inward])
        return np.array(rows)

    @staticmethod
    def _rotate_x(edges, degrees):
        """*edges* rotated about the world x axis (points, normals, inward)."""
        r = np.radians(degrees)
        m = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
        out = edges.copy()
        for c in (0, 3, 10, 13):
            out[:, c : c + 3] = edges[:, c : c + 3] @ m.T
        return out

    def _uv(self, x, y, rect):
        """Pixel position back to the member's own UV through *rect*."""
        sx, sy, ox, oy = rect
        u = ((x + 0.5) / self.SIZE - ox) / sx
        v = (1.0 - (y + 0.5) / self.SIZE - oy) / sy
        return u, v

    def test_coplanar_neighbours_read_one_point(self):
        rects = [(0.4, 0.4, 0.05, 0.05), (0.4, 0.4, 0.55, 0.05)]
        pairs = ImgUtils.atlas_seam_pairs(
            [self._quad(0, 1, 0, 1), self._quad(1, 2, 0, 1)], rects, self.SIZE
        )
        self.assertEqual(pairs.shape[1], 4)
        # Twice per atlas texel along the edge: 0.4 * 64 = 25.6 texels.
        self.assertEqual(len(pairs), 52)
        for xa, ya, xb, yb in pairs:
            ua, va = self._uv(xa, ya, rects[0])
            ub, vb = self._uv(xb, yb, rects[1])
            self.assertAlmostEqual(ua, 1.0, places=6)  # A's right edge
            self.assertAlmostEqual(ub, 0.0, places=6)  # B's left edge
            self.assertAlmostEqual(va, vb, places=6)  # the same 3D point

    def test_a_t_junction_matches_piecewise(self):
        rects = [
            (0.2, 0.4, 0.05, 0.05),
            (0.2, 0.2, 0.30, 0.05),
            (0.2, 0.2, 0.30, 0.30),
        ]
        long_ = self._quad(0, 1, 0, 2)
        pairs = ImgUtils.atlas_seam_pairs(
            [long_, self._quad(1, 2, 0, 1), self._quad(1, 2, 1, 2)], rects, self.SIZE
        )
        # The long member's cell spans atlas u 0.05-0.25; the short ones' 0.30-0.50.
        on_long = (pairs[:, 0] + 0.5) / self.SIZE < 0.275
        world_y = []
        for xa, ya, xb, yb in pairs[on_long]:
            ua, va = self._uv(xa, ya, rects[0])
            self.assertAlmostEqual(ua, 1.0, places=6)
            # Which short member: its cell, atlas v 0.05-0.25 or 0.30-0.50.
            lower = 1.0 - (yb + 0.5) / self.SIZE < 0.275
            ub, vb = self._uv(xb, yb, rects[1] if lower else rects[2])
            self.assertAlmostEqual(ub, 0.0, places=6)
            self.assertAlmostEqual(2.0 * va, vb + (0.0 if lower else 1.0), places=5)
            world_y.append(2.0 * va)
        self.assertLess(min(world_y), 0.1)
        self.assertGreater(max(world_y), 1.9)
        # Both halves of the long edge, and the two short members' own seam.
        self.assertTrue(any(y < 1.0 for y in world_y) and any(y > 1.0 for y in world_y))
        for xa, ya, xb, yb in pairs[~on_long]:
            ua, va = self._uv(xa, ya, rects[1])
            ub, vb = self._uv(xb, yb, rects[2])
            self.assertAlmostEqual(va, 1.0, places=6)
            self.assertAlmostEqual(vb, 0.0, places=6)
            self.assertAlmostEqual(ua, ub, places=6)
        self.assertGreater(int((~on_long).sum()), 0)

    def test_a_corner_is_not_matched(self):
        floor = self._quad(0, 1, 0, 1)
        # A wall standing on the floor's far edge (y = 1), facing back over it.
        wall = self._rotate_x(self._quad(0, 1, -1, 0), 90.0)
        wall[:, [1, 4]] += 1.0
        pairs = ImgUtils.atlas_seam_pairs(
            [floor, wall], [(0.4, 0.4, 0.05, 0.05)] * 2, self.SIZE
        )
        self.assertEqual(len(pairs), 0)

    def test_a_fold_is_not_matched(self):
        """A panel folding up 30 degrees off the floor's edge (a ramp, a
        chamfer): on the OTHER side of the edge, but not in its plane."""
        floor = self._quad(0, 1, 0, 1)
        ramp = self._rotate_x(self._quad(0, 1, 0, 1), 30.0)
        ramp[:, [1, 4]] += 1.0  # its y = 0 edge onto the floor's y = 1 edge
        rects = [(0.4, 0.4, 0.05, 0.05), (0.4, 0.4, 0.55, 0.05)]
        self.assertEqual(len(ImgUtils.atlas_seam_pairs([floor, ramp], rects, 64)), 0)
        # The coplanar gate is what refuses it: opened, the fold matches.
        self.assertGreater(
            len(ImgUtils.atlas_seam_pairs([floor, ramp], rects, 64, coplanar=-2.0)), 0
        )

    def test_a_strip_standing_in_front_is_not_matched(self):
        pairs = ImgUtils.atlas_seam_pairs(
            [self._quad(0, 1, 0, 1), self._quad(1, 2, 0, 1, z=0.01)],
            [(0.4, 0.4, 0.05, 0.05), (0.4, 0.4, 0.55, 0.05)],
            self.SIZE,
        )
        self.assertEqual(len(pairs), 0)

    def test_a_decal_along_a_border_is_not_matched(self):
        """Both faces on the SAME side of the edge: a decal, not a neighbor."""
        rects = [(0.4, 0.4, 0.05, 0.05), (0.4, 0.4, 0.55, 0.05)]
        base, decal = self._quad(0, 1, 0, 1), self._quad(0.5, 1, 0, 1)
        self.assertEqual(len(ImgUtils.atlas_seam_pairs([base, decal], rects, 64)), 0)
        # The side test is what refuses it: the decal's face turned to the
        # other side of the shared line, it matches.
        decal[:, 13:16] *= -1.0
        self.assertGreater(len(ImgUtils.atlas_seam_pairs([base, decal], rects, 64)), 0)

    def test_a_member_without_edges_is_skipped(self):
        rects = [(0.4, 0.4, 0.05, 0.05), (0.4, 0.4, 0.55, 0.05)]
        self.assertEqual(
            len(ImgUtils.atlas_seam_pairs([self._quad(0, 1, 0, 1), None], rects, 64)),
            0,
        )
        self.assertEqual(
            len(
                ImgUtils.atlas_seam_pairs(
                    [None, self._quad(0, 1, 0, 1), self._quad(1, 2, 0, 1)],
                    [rects[0], *rects],
                    64,
                )
            ),
            52,
        )

    def test_mismatched_lengths_raise(self):
        with self.assertRaises(ValueError):
            ImgUtils.atlas_seam_pairs([self._quad(0, 1, 0, 1)], [], 64)

    def test_the_pairs_stitch_two_noisy_cells(self):
        """End to end with stitch_seams: two cells with their own noise read one
        value along the edge they share."""
        rects = [(0.4, 0.4, 0.05, 0.05), (0.4, 0.4, 0.55, 0.05)]
        pairs = ImgUtils.atlas_seam_pairs(
            [self._quad(0, 1, 0, 1), self._quad(1, 2, 0, 1)], rects, self.SIZE
        )
        rng = np.random.default_rng(3)
        img = (1.0 + 0.1 * rng.standard_normal((self.SIZE, self.SIZE))).astype(
            np.float32
        )
        out = ImgUtils.stitch_seams(img, pairs)

        def bilinear(a, x, y):
            x0, y0 = int(np.floor(x)), int(np.floor(y))
            fx, fy = x - x0, y - y0
            return (
                a[y0, x0] * (1 - fx) * (1 - fy)
                + a[y0, x0 + 1] * fx * (1 - fy)
                + a[y0 + 1, x0] * (1 - fx) * fy
                + a[y0 + 1, x0 + 1] * fx * fy
            )

        before = [abs(bilinear(img, *p[:2]) - bilinear(img, *p[2:])) for p in pairs]
        after = [abs(bilinear(out, *p[:2]) - bilinear(out, *p[2:])) for p in pairs]
        self.assertGreater(max(before), 0.05)
        self.assertLess(max(after), 5e-3)


class TestSoundTexels(unittest.TestCase):
    """ImgUtils.sound_texels -- which texels of a light map hold light at all. Added: 2026-12-24"""

    def setUp(self):
        self.map = np.full((8, 8, 3), 0.5, np.float32)

    def test_what_no_light_map_holds_is_not_light(self):
        self.map[1, 1, 0], self.map[2, 2, 1], self.map[3, 3], self.map[4, 4, 2] = np.nan, np.inf, 1e38, 65504.0
        lost = ~ImgUtils.sound_texels(self.map)
        self.assertEqual(sorted(zip(*np.nonzero(lost))), [(1, 1), (2, 2), (3, 3), (4, 4)])

    def test_only_the_masks_texels_are_answered_for(self):
        mask = np.zeros((8, 8), bool)
        mask[:2] = True
        self.map[1, 1], self.map[6, 6] = np.inf, np.inf
        sound = ImgUtils.sound_texels(self.map, mask)
        self.assertEqual((int(sound.sum()), bool(sound[1, 1]), bool(sound[6, 6])), (15, False, False))

    def test_a_map_blown_out_for_the_most_part_keeps_its_light(self):
        """Its lights are too strong: filled from the few texels under the ceiling, it would read as well lit."""
        self.map[:5], self.map[7, 7] = 1e6, np.inf
        sound = ImgUtils.sound_texels(self.map)
        self.assertEqual((bool(sound[0, 0]), bool(sound[6, 6]), bool(sound[7, 7])), (True, True, False))


class ExtrapolateFillTest(unittest.TestCase):
    """ImgUtils.extrapolate_fill -- grow a mask by continuing its content's slope.

    The defect this exists for: a lightmap cell's border texels were refilled
    (and its denoise windows truncated) by averaging the texels inside them,
    which reads a light ramp from further in than the edge -- every shared
    panel edge of a production room showed a step.
    """

    def _ramp(self):
        y, x = np.mgrid[0:12, 0:16].astype(np.float32)
        img = np.dstack([1.0 + 0.1 * x + 0.05 * y] * 3)
        mask = np.zeros((12, 16), bool)
        mask[3:9, 4:12] = True
        return img, mask

    def test_a_ramp_continues_exactly(self):
        img, mask = self._ramp()
        seed = np.where(mask[..., None], img, 0.0)
        out, grown = ImgUtils.extrapolate_fill(seed, mask, rings=2)
        new = grown & ~mask
        self.assertTrue(new.any())
        np.testing.assert_allclose(out[new], img[new], rtol=1e-5)
        np.testing.assert_array_equal(out[mask], seed[mask])

    def test_rings_grow_along_the_axes(self):
        _img, mask = self._ramp()
        seed = np.where(mask[..., None], 1.0, 0.0).astype(np.float32)
        _out, one = ImgUtils.extrapolate_fill(seed, mask, rings=1)
        # One ring: the four sides, not the diagonal corners.
        self.assertTrue(one[2, 6] and one[9, 6] and one[5, 3] and one[5, 12])
        self.assertFalse(one[2, 3])
        _out, three = ImgUtils.extrapolate_fill(seed, mask, rings=3)
        self.assertTrue(three[0, 6] and three[5, 1])

    def test_a_steep_drop_is_clamped_positive(self):
        img = np.zeros((1, 6), np.float32)
        img[0, 2:] = [0.2, 2.0, 2.0, 2.0]
        mask = np.zeros((1, 6), bool)
        mask[0, 2:] = True
        out, grown = ImgUtils.extrapolate_fill(img, mask, rings=2)
        self.assertTrue(grown[0, 1] and grown[0, 0])
        self.assertGreater(float(out[0, 1]), 0.0)
        self.assertGreaterEqual(float(out[0, 1]), 0.5 * 0.2 - 1e-6)
        self.assertLessEqual(float(out[0, 1]), 2.0 * 0.2 + 1e-6)

    def test_a_texel_one_deep_is_left_for_the_dilation(self):
        # A one-texel-wide island has no slope to continue.
        img = np.zeros((5, 5), np.float32)
        mask = np.zeros((5, 5), bool)
        mask[:, 2] = True
        img[:, 2] = 1.0
        out, grown = ImgUtils.extrapolate_fill(img, mask, rings=1)
        np.testing.assert_array_equal(grown, mask)
        np.testing.assert_array_equal(out, img)

    def test_never_wraps_at_the_frame(self):
        img = np.zeros((1, 8), np.float32)
        img[0, :3] = [3.0, 2.0, 1.0]
        mask = np.zeros((1, 8), bool)
        mask[0, :3] = True
        out, grown = ImgUtils.extrapolate_fill(img, mask, rings=1)
        self.assertTrue(grown[0, 3])
        self.assertFalse(grown[0, 7], "the far frame edge is not a neighbour")
        self.assertAlmostEqual(float(out[0, 3]), 0.5, places=6)  # clamp: 0.5 * 1.0

    def test_an_8bit_ramp_saturates_instead_of_wrapping(self):
        """Extrapolated in float and cast straight back, an 8-bit ramp running
        past 255 WRAPPED: 60, 130, 200 continued to 270, stored as 14."""
        img = np.zeros((1, 6), np.uint8)
        img[0, :3] = [60, 130, 200]
        mask = np.zeros((1, 6), bool)
        mask[0, :3] = True
        out, grown = ImgUtils.extrapolate_fill(img, mask, rings=1)
        self.assertTrue(grown[0, 3])
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out[0].tolist(), [60, 130, 200, 255, 0, 0])


class FillEmptyTexelsTest(unittest.TestCase):
    """ImgUtils.fill_empty_texels — no background texel survives the fill."""

    def test_every_empty_texel_takes_its_nearest_valid_color(self):
        img = np.zeros((16, 16, 3), dtype=np.float32)
        img[2:6, 2:6] = (1.0, 2.0, 3.0)  # one island far from the far corner
        out = ImgUtils.fill_empty_texels(img)
        self.assertTrue((out > 0).all(), "background texels survived the fill")
        # The far corner's nearest valid texel is the island: same color.
        np.testing.assert_allclose(out[15, 15], (1.0, 2.0, 3.0))
        # Valid texels are untouched.
        np.testing.assert_allclose(out[2:6, 2:6], img[2:6, 2:6])

    def test_two_islands_fill_from_the_nearer_one(self):
        img = np.zeros((8, 32), dtype=np.float32)
        img[:, 0:2] = 1.0
        img[:, 30:32] = 5.0
        mask = img > 0
        out = ImgUtils.fill_empty_texels(img, mask=mask)
        self.assertEqual(float(out[4, 3]), 1.0)  # near the left island
        self.assertEqual(float(out[4, 28]), 5.0)  # near the right island

    def test_all_empty_returns_copy_unchanged(self):
        img = np.zeros((4, 4, 3), dtype=np.float32)
        out = ImgUtils.fill_empty_texels(img)
        self.assertEqual(float(out.sum()), 0.0)

    def test_mask_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            ImgUtils.fill_empty_texels(
                np.zeros((4, 4), dtype=np.float32), mask=np.ones((2, 2), dtype=bool)
            )

    # ---- the cv2-less path (Blender's Python ships no cv2) ------------------
    # ``sys.modules[name] = None`` makes ``import cv2`` raise ImportError, which
    # is exactly the condition the fallback exists for.

    def test_without_cv2_every_texel_is_filled_from_nearby_content(self):
        """No background survives, the ring next to an island is exact, and no
        colour is invented -- every filled texel lies within the valid range."""
        import sys
        from unittest import mock

        img = np.zeros((70, 45, 3), dtype=np.float32)
        img[5:20, 5:15] = (1.0, 2.0, 3.0)
        img[50:66, 30:41] = (9.0, 8.0, 7.0)
        mask = img.any(axis=2)
        with mock.patch.dict(sys.modules, {"cv2": None}):
            out = ImgUtils.fill_empty_texels(img, mask=mask)
        self.assertEqual(out.shape, img.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue((out > 0).all(), "background texels survived the fill")
        np.testing.assert_array_equal(out[mask], img[mask])  # valid untouched
        # The texels a bilinear tap can reach take their own island's colour.
        np.testing.assert_allclose(
            out[20:23, 5:15], np.broadcast_to((1.0, 2.0, 3.0), (3, 10, 3))
        )
        np.testing.assert_allclose(
            out[47:50, 30:41], np.broadcast_to((9.0, 8.0, 7.0), (3, 11, 3))
        )
        lo, hi = img[mask].min(axis=0), img[mask].max(axis=0)
        self.assertTrue((out >= lo - 1e-5).all() and (out <= hi + 1e-5).all())

    def test_without_cv2_odd_sizes_2d_and_integer_dtypes_round_trip(self):
        import sys
        from unittest import mock

        img = np.zeros((37, 53), dtype=np.uint8)
        img[10:14, 20:30] = 200
        with mock.patch.dict(sys.modules, {"cv2": None}):
            out = ImgUtils.fill_empty_texels(img)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, img.shape)
        self.assertTrue((out == 200).all())

    def test_without_cv2_matches_the_exact_fill_where_it_matters(self):
        """Against cv2's exact nearest fill, the two agree on every texel within
        the ring of an island; only the far field (mip fodder) may differ."""
        import sys
        from unittest import mock

        rng = np.random.default_rng(7)
        img = np.zeros((96, 96, 3), dtype=np.float32)
        for _ in range(6):
            y, x = rng.integers(0, 80, size=2)
            img[y : y + 12, x : x + 12] = rng.random(3) + 0.1
        mask = img.any(axis=2)
        exact = ImgUtils.fill_empty_texels(img, mask=mask)
        with mock.patch.dict(sys.modules, {"cv2": None}):
            approx = ImgUtils.fill_empty_texels(img, mask=mask)
        _, ring = ImgUtils.dilate_image(
            mask.astype(np.float32), mask, iterations=1, return_mask=True
        )
        near = ring & ~mask
        # One texel out, a neighbor average of a single island IS that island.
        single = np.isclose(approx[near], exact[near], atol=1e-5).all(axis=-1)
        self.assertGreater(float(single.mean()), 0.9)
        self.assertTrue((approx > 0).all())

    """ImgUtils.flip_rect_v — bottom-left UV rect <-> top-down glTF texture space."""

    def test_known_value(self):
        # Bottom-left quarter (UV) is the TOP-left quarter in glTF texture space.
        self.assertEqual(
            ImgUtils.flip_rect_v([0.5, 0.5, 0.0, 0.0]), [0.5, 0.5, 0.0, 0.5]
        )

    def test_identity_is_a_fixed_point(self):
        self.assertEqual(
            ImgUtils.flip_rect_v([1.0, 1.0, 0.0, 0.0]), [1.0, 1.0, 0.0, 0.0]
        )

    def test_involution(self):
        rect = [0.4375, 0.9375, 0.03125, 0.53125]
        double = ImgUtils.flip_rect_v(ImgUtils.flip_rect_v(rect))
        for got, want in zip(double, rect):
            self.assertAlmostEqual(got, want, places=9)


@unittest.skipUnless(HAS_CV2, "cv2 required for assemble_atlas resize")
class AtlasAssembleTest(unittest.TestCase):
    """ImgUtils.assemble_atlas — pack per-item images into one atlas at rects."""

    def test_two_stacked_rects_place_with_uv_flip(self):
        # layout([1,1], rows=2): rect[0] oy=0 (UV bottom), rect[1] oy=0.5 (UV top).
        # The UV-bottom rect must land in the BOTTOM image rows (the vertical flip).
        rects = ImgUtils.compute_atlas_layout([1.0, 1.0], rows=2)
        red = np.zeros((4, 4, 3), np.float32)
        red[..., 0] = 1.0
        green = np.zeros((4, 4, 3), np.float32)
        green[..., 1] = 1.0
        atlas = ImgUtils.assemble_atlas([red, green], rects, 8)
        self.assertEqual(atlas.shape, (8, 8, 3))
        self.assertAlmostEqual(float(atlas[7, 0, 0]), 1.0)  # bottom rows == red
        self.assertAlmostEqual(float(atlas[0, 0, 1]), 1.0)  # top rows == green
        self.assertAlmostEqual(float(atlas[7, 0, 1]), 0.0)  # no green at bottom

    def test_size_tuple_and_dtype_preserved(self):
        rects = ImgUtils.compute_atlas_layout([1.0])
        img = (np.ones((2, 2, 3)) * 0.5).astype(np.float32)
        atlas = ImgUtils.assemble_atlas([img], rects, (6, 4))
        self.assertEqual(atlas.shape, (4, 6, 3))  # (H, W, C) from (width, height)
        self.assertEqual(atlas.dtype, np.float32)

    def test_zero_weight_rect_is_skipped(self):
        # The heavy item fills the whole atlas; the degenerate zero-area rects
        # place nothing, so the background fill is fully overwritten.
        rects = ImgUtils.compute_atlas_layout([10.0, 0.0, 0.0], rows=2)
        imgs = [np.full((2, 2, 3), float(c), np.float32) for c in (1, 2, 3)]
        atlas = ImgUtils.assemble_atlas(imgs, rects, 8, background=-1.0)
        self.assertTrue((atlas == 1.0).all())  # all img0, no background, no img1/2

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            ImgUtils.assemble_atlas([np.zeros((2, 2, 3), np.float32)], [], 4)

    def test_an_8bit_atlas_rounds_and_saturates(self):
        """Resized in float and cast straight back, an 8-bit atlas truncated
        each averaged texel toward dark (63.75 -> 63) and wrapped a background
        past the range (256 -> 0)."""
        img = np.zeros((2, 2, 3), np.uint8)
        img[0, 0] = 255  # a 2x2 averaged into one texel: 63.75
        atlas = ImgUtils.assemble_atlas(
            [img], [(0.5, 0.5, 0.0, 0.0)], 2, background=256.0
        )
        self.assertEqual(atlas.dtype, np.uint8)
        self.assertEqual(atlas[..., 0].tolist(), [[255, 255], [64, 255]])

    def test_grayscale_round_trips_2d(self):
        rects = ImgUtils.compute_atlas_layout([1.0])
        img = np.full((2, 2), 0.25, np.float32)
        atlas = ImgUtils.assemble_atlas([img], rects, 4)
        self.assertEqual(atlas.ndim, 2)  # 2D in -> 2D out
        self.assertTrue((atlas == 0.25).all())

    def test_a_rect_overhanging_the_canvas_places_what_fits(self):
        """A rect that rounds past the frame must not cost the whole atlas.

        The destination slice clips at the canvas edge while the resized source
        keeps its full size, so the assignment is a shape mismatch -- and the
        exception kills every OTHER item's placement too. mayatk's own mask
        builder clamps for exactly this reason, so the possibility is real
        upstream; the primitive has to survive it.
        """
        img = np.ones((8, 8, 3), np.float32)
        # Straddling each edge, plus a rect entirely outside (which must not
        # produce a negative slice stop -- that wraps and mismatches again).
        for rect in [
            (0.5, 0.5, -0.25, 0.25),  # off the left
            (0.5, 0.5, 0.75, 0.25),  # off the right
            (0.5, 0.5, 0.25, -0.25),  # off the bottom
            (0.5, 0.5, 0.25, 0.75),  # off the top
            (0.4, 0.4, 1.3, -0.6),  # wholly past two edges
            (1.5, 1.5, -0.25, -0.25),  # larger than the canvas
        ]:
            with self.subTest(rect=rect):
                atlas = ImgUtils.assemble_atlas([img], [rect], 16)
                self.assertEqual(atlas.shape, (16, 16, 3))

    def test_an_overhanging_rect_does_not_lose_its_neighbours(self):
        """One bad rect used to take the whole atlas down with it."""
        a = np.full((8, 8, 3), 1.0, np.float32)
        b = np.full((8, 8, 3), 2.0, np.float32)
        atlas = ImgUtils.assemble_atlas(
            [a, b], [(0.5, 1.0, 0.0, 0.0), (0.5, 1.0, 0.9, 0.0)], 16
        )
        self.assertTrue((atlas[:, :8] == 1.0).all())  # the in-bounds item landed
        self.assertTrue((atlas[:, 8:] == 2.0).any())  # so did the overhanging part

    def test_a_canvas_keeps_every_texel_no_rect_covers(self):
        """In place: an existing atlas is the canvas, and only the rects placed
        on it change -- every other cell, another object's lighting, is kept
        bit for bit."""
        canvas = np.random.default_rng(7).random((8, 8, 3)).astype(np.float32)
        before = canvas.copy()
        tile = np.full((4, 4, 3), 5.0, np.float32)
        atlas = ImgUtils.assemble_atlas(
            [tile], [(0.5, 0.5, 0.0, 0.0)], 8, canvas=canvas
        )
        placed = np.zeros((8, 8), bool)
        placed[4:, :4] = True  # UV bottom-left: the bottom rows
        np.testing.assert_array_equal(atlas[~placed], before[~placed])
        self.assertTrue((atlas[placed] == 5.0).all())
        np.testing.assert_array_equal(canvas, before)  # a copy, never the caller's
        self.assertEqual(atlas.dtype, canvas.dtype)

    def test_a_canvas_with_nothing_placed_is_a_copy(self):
        canvas = np.full((4, 4, 3), 0.5, np.float32)
        atlas = ImgUtils.assemble_atlas([], [], 4, canvas=canvas)
        np.testing.assert_array_equal(atlas, canvas)
        self.assertIsNot(atlas, canvas)

    def test_a_canvas_of_another_size_raises(self):
        with self.assertRaises(ValueError):
            ImgUtils.assemble_atlas(
                [np.zeros((2, 2, 3), np.float32)],
                [(1.0, 1.0, 0.0, 0.0)],
                8,
                canvas=np.zeros((4, 4, 3), np.float32),
            )


class RasterizeUvTrianglesTest(unittest.TestCase):
    """ImgUtils.rasterize_uv_triangles -- the coverage every lightmap refill reads.

    Vectorized 2026-10-02 (a per-triangle Python fill took 13 s of a 96-tile
    production bake's refill); the rule is unchanged and pinned here.
    """

    @staticmethod
    def _assert_matches_the_reference(rng, trials):
        from pythontk.img_utils._rasterize import _ImgRasterizeInternal as R

        for _ in range(trials):
            tris = rng.random((int(rng.integers(1, 12)), 3, 2)) * 1.2 - 0.1
            dim = int(rng.integers(6, 48))
            pts = np.stack([tris[..., 0] * dim, (1 - tris[..., 1]) * dim], -1)
            ref = np.zeros((dim, dim), np.uint8)
            for tri in pts:
                R._fill_triangle(ref, tri)
            np.testing.assert_array_equal(R._scanline_fill(pts, dim), ref)

    @staticmethod
    def _tall_strips(n):
        """*n* triangles, two to each of side-by-side strips 0.8 of the frame
        tall: their heights sum to 0.8 n frames (a fluted column's unwrap)."""
        xs = np.linspace(0.05, 0.95, n // 2 + 1)
        tris = []
        for a, b in zip(xs[:-1], xs[1:]):
            tris += [[(a, 0.1), (b, 0.1), (b, 0.9)], [(a, 0.1), (b, 0.9), (a, 0.9)]]
        return np.array(tris)

    def test_spans_match_the_per_triangle_centre_rule(self):
        self._assert_matches_the_reference(np.random.default_rng(11), 60)

    def test_bands_and_chunks_cover_what_one_pass_does(self):
        """Spans are built a band of rows and a bounded chunk of triangles at a
        time: bands a row or two tall and chunks of a triangle or two (a
        triangle taller than a chunk on its own) change no texel."""
        from unittest import mock
        from pythontk.img_utils._rasterize import _ImgRasterizeInternal as R

        with mock.patch.object(R, "_SCANLINE_CELLS", 64):
            with mock.patch.object(R, "_SCANLINE_SPANS", 5):
                self._assert_matches_the_reference(np.random.default_rng(23), 40)

    def test_scratch_does_not_grow_with_the_triangles_summed_height(self):
        """Every (triangle, row) span was built at once, so the scratch grew
        with the triangles' SUMMED height: 2048 tall strips at 2048 x 4
        supersample took 2.0 GB (now 0.2). Spans are built a bounded chunk at
        a time -- the budget lowered here, so a small frame needs many."""
        import tracemalloc
        from unittest import mock
        from pythontk.img_utils._rasterize import _ImgRasterizeInternal as R

        def peak(n):
            tris = self._tall_strips(n)
            tracing = tracemalloc.is_tracing()
            if not tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            base = tracemalloc.get_traced_memory()[0]
            try:
                ImgUtils.rasterize_uv_triangles(tris, size=128, supersample=2)
                return tracemalloc.get_traced_memory()[1] - base
            finally:
                if not tracing:
                    tracemalloc.stop()

        with mock.patch.object(R, "_SCANLINE_SPANS", 1 << 12):
            few, many = peak(250), peak(2000)
        self.assertLess(many, 1.5 * few, f"{few} B for 250 strips, {many} for 2000")

    def test_a_quad_on_texel_lines_is_fully_covered_inside(self):
        quad = [
            [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75)],
            [(0.25, 0.25), (0.75, 0.75), (0.25, 0.75)],
        ]
        cov = ImgUtils.rasterize_uv_triangles(quad, size=8, supersample=4)
        self.assertTrue((cov[2:6, 2:6] == 255).all())
        self.assertEqual(int(cov[:2].max()), 0)
        self.assertEqual(int(cov[:, 6:].max()), 0)

    def test_degenerate_and_offframe_triangles_cover_nothing(self):
        cov = ImgUtils.rasterize_uv_triangles(
            [[(0.1, 0.1), (0.2, 0.2), (0.3, 0.3)], [(2, 2), (3, 2), (2, 3)]], size=8
        )
        self.assertEqual(int(cov.max()), 0)


class UvRegionMaskTest(unittest.TestCase):
    """ImgUtils.uv_region_mask -- the texels a part of a UV layout owns (a swap limited to a mesh or its faces).

    Added: 2026-12-13. A footprint's raw coverage is partial along its edge (104 texels of a test quad at
    supersample 4) and stops at its outline, where a texture's padding begins: used as a weight it half-changes
    the border and leaves the padding the old color."""

    @staticmethod
    def _quad(u0, v0, u1, v1):
        return [[(u0, v0), (u1, v0), (u1, v1)], [(u0, v0), (u1, v1), (u0, v1)]]

    def test_it_is_solid_and_takes_its_padding(self):
        quad = self._quad(0.21, 0.21, 0.615, 0.615)  # off the texel lines, as a real shell is
        cover = ImgUtils.rasterize_uv_triangles(quad, size=64, supersample=4)
        mask = ImgUtils.uv_region_mask(quad, size=64, padding=3)
        self.assertEqual((mask.shape, mask.dtype), ((64, 64), np.bool_))
        self.assertTrue(mask[cover > 0].all(), "every texel the footprint touches, the partly covered too")
        rows, cols = np.nonzero(cover > 0)
        box = np.zeros_like(mask)
        box[rows.min() - 3 : rows.max() + 4, cols.min() - 3 : cols.max() + 4] = True
        self.assertTrue(np.array_equal(mask, box), "and three texels of padding around it, no more")
        self.assertEqual(ImgUtils.uv_region_mask(quad, size=(32, 64), padding=0).shape, (32, 64))
        by_size = ImgUtils.uv_region_mask(quad, size=512)
        rows = np.nonzero(by_size.any(axis=1))[0]
        cover = np.nonzero((ImgUtils.rasterize_uv_triangles(quad, size=512, supersample=1) > 0).any(axis=1))[0]
        self.assertEqual(int(cover.min() - rows.min()), 2, "by default a 256th of the longer side")

    @staticmethod
    def _touched(tris, size, slack=1e-9):
        """The texels of a *size* map (one tile) each triangle meets by more than *slack* (texels) on every
        separating axis: the texel's two and each edge's normal. With the default, the texels a face overlaps;
        with a negative one, also those it touches at a border alone, which the mask may take or leave."""
        tris = np.asarray(tris, dtype=float).reshape(-1, 3, 2)
        pts = np.stack([tris[..., 0] * size, (1.0 - tris[..., 1]) * size], axis=-1)  # in texels, y down
        iy, ix = np.mgrid[0:size, 0:size].astype(float)
        corners = np.stack([np.stack([ix + dx, iy + dy], -1) for dx in (0, 1) for dy in (0, 1)], -2)
        hit = np.zeros((size, size), dtype=bool)
        for tri in pts:
            meets = (tri[:, 0].min() < ix + 1 - slack) & (tri[:, 0].max() > ix + slack)
            meets &= (tri[:, 1].min() < iy + 1 - slack) & (tri[:, 1].max() > iy + slack)
            for k in range(3):
                a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
                normal = np.array([a[1] - b[1], b[0] - a[0]])
                normal = normal / max(float(np.hypot(*normal)), 1e-12)  # slack in texels on every axis
                low, high = sorted((float(a @ normal), float(c @ normal)))
                along = corners @ normal
                meets &= (along.max(axis=-1) > low + slack) & (along.min(axis=-1) < high - slack)
            hit |= meets
        return hit

    def test_every_texel_a_face_touches_is_its_own_however_thin(self):
        """Bug (review, 2026-12-13): the mask was the coverage at two samples a texel each way and each
        triangle's center texel, so a face thinner than a texel lost the texels between them (a sliver 0.3 of a
        texel tall and 30 long touches 26, and 21 were missing even with the default padding), and 14 per cent of
        the touched texels of small random faces; a limited swap left them as they were."""
        size = 64
        sliver = [[(4.1 / size, 1 - 20.05 / size), (34.1 / size, 1 - 20.35 / size), (34.1 / size, 1 - 20.05 / size)]]
        rng = np.random.default_rng(7)
        corner = rng.uniform(0.1, 0.9, (120, 1, 2))
        small = corner + rng.uniform(-2.5, 2.5, (120, 3, 2)) / size  # faces of a few texels, off the texel lines
        for name, tris in (("a sliver", sliver), ("small faces", small)):
            with self.subTest(name):
                mask = ImgUtils.uv_region_mask(tris, size=size, padding=0)
                overlaps, touches = self._touched(tris, size), self._touched(tris, size, slack=-1e-9)
                missing, past = int(np.count_nonzero(overlaps & ~mask)), int(np.count_nonzero(mask & ~touches))
                self.assertEqual((missing, past), (0, 0), f"of {int(overlaps.sum())} overlapped: left out, past")

    def test_it_stops_at_what_the_other_faces_own(self):
        """The gutter between two shells is shared: each takes the texels nearer it, so neither's padding is
        recolored with the other."""
        mine, theirs = self._quad(0.125, 0.25, 0.4375, 0.75), self._quad(0.5625, 0.25, 0.875, 0.75)  # 8 texels apart
        mask = ImgUtils.uv_region_mask(mine, size=64, others=theirs, padding=8)
        self.assertTrue(mask[20:44, 8:28].all(), "its own texels")
        self.assertTrue(mask[30, 28:32].all(), "its half of the gutter")
        self.assertFalse(mask[30, 32:].any(), "not the other half, nor the other shell")
        self.assertTrue(mask[30, 0:8].all(), "its padding on the free side, the whole width asked for")
        both = ImgUtils.uv_region_mask(mine + theirs, size=64, padding=8)
        self.assertTrue(both[30, 28:36].all(), "with no other face named, the whole gutter is its own")

    def test_faces_of_one_shell_part_at_their_shared_edge(self):
        """Selected faces beside unselected ones: the texels along the edge they share go to the side that covers
        more of each, and the selection never spreads over the other faces."""
        mine, theirs = self._quad(0.25, 0.25, 0.5078, 0.75), self._quad(0.5078, 0.25, 0.75, 0.75)
        mask = ImgUtils.uv_region_mask(mine, size=64, others=theirs, padding=4)
        self.assertTrue(mask[30, 16:32].all())
        self.assertTrue(mask[30, 32], "0.5078 x 64 = 32.5: the texel it half covers is its own (a tie is the selection's)")
        self.assertFalse(mask[30, 33:48].any(), "none of the other faces' texels")
        self.assertTrue(mask[30, 12:16].all(), "its padding where no face is")

    def test_a_shell_in_another_tile_is_counted_where_it_reads_the_map(self):
        """A shell moved a whole tile over (a mirrored or stacked shell kept out of a bake's way) still samples
        the same texels of a repeating map."""
        here = ImgUtils.uv_region_mask(self._quad(0.25, 0.25, 0.5, 0.5), size=32, padding=1)
        there = ImgUtils.uv_region_mask(self._quad(1.25, -0.75, 1.5, -0.5), size=32, padding=1)
        self.assertTrue(here.any() and np.array_equal(here, there))

    def test_a_shell_across_the_tile_border_is_counted_on_both_sides_of_it(self):
        """A shell that crosses its tile's border (a tiling map's shells often do) reads the far side of the file
        past it: each triangle counts in every tile it touches. Added: 2026-12-13 (counted in its center's tile
        alone, this shell lost 4 of its 32 texels)."""
        band = np.zeros((8, 8), dtype=bool)
        band[4:] = True  # V 0 - 0.5: the file's lower half
        across = ImgUtils.uv_region_mask(self._quad(0.5, 0.0, 1.5, 0.5), size=8, padding=0)
        self.assertTrue(np.array_equal(across, band), across.astype(int).tolist())
        wide = ImgUtils.uv_region_mask(self._quad(-0.25, 0.0, 2.25, 0.5), size=8, padding=0)
        self.assertTrue(np.array_equal(wide, band), "a face wider than the tile reads all of its columns")
        half = np.zeros((8, 8), dtype=bool)
        half[4:, 4:] = True
        on_it = ImgUtils.uv_region_mask(self._quad(0.5, 0.0, 1.0 + 1e-7, 0.5), size=8, padding=0)
        self.assertTrue(np.array_equal(on_it, half), "a border reached by rounding alone is not crossed")

    def test_a_face_that_holds_a_whole_tile_reads_the_whole_map(self):
        """A tiling map on a face larger than a tile: every texel is that face's, wherever in the layout it lies."""
        mask = ImgUtils.uv_region_mask(self._quad(10.3, -4.2, 14.3, -2.2), size=16, padding=0)
        self.assertTrue(mask.all())
        _mask, shared = ImgUtils.uv_region_mask(
            self._quad(0.25, 0.25, 0.75, 0.75), size=16, others=self._quad(0.0, 0.0, 4.0, 2.0), return_shared=True
        )
        self.assertEqual(shared, 1.0, "and it lies over every other face reading the map")

    def test_a_long_thin_face_costs_the_tiles_it_crosses_not_its_box(self):
        """Bug: a triangle was copied into every tile of its UV box, so one sliver reaching 400 tiles (a stray UV
        point) made 160,000 copies and held the panel for 75 s. It crosses about 800. Fixed: 2026-12-13."""
        sliver = np.array([[(0.1, 0.1), (0.2, 0.1), (6.0, 6.0)]])
        mask = ImgUtils.uv_region_mask(sliver, size=32, padding=0)
        overlaps, touches = np.zeros((32, 32), dtype=bool), np.zeros((32, 32), dtype=bool)
        for u in range(6):  # the same face, copied into every tile of its box
            for v in range(6):
                overlaps |= self._touched(sliver - (u, v), 32)
                touches |= self._touched(sliver - (u, v), 32, slack=-1e-9)
        self.assertFalse((overlaps & ~mask).any(), "every texel it overlaps in any tile")
        self.assertFalse((mask & ~touches).any(), "and none it does not reach")
        long = np.array([[(0.1, 0.1), (0.2, 0.1), (200.0, 200.0)]])
        self.assertLess(len(ImgUtils._in_every_tile(long)), 4 * 200, "the tiles along it, not the 40,000 of its box")
        self.assertTrue(ImgUtils.uv_region_mask(long, size=32, padding=0).any())

    def test_a_face_that_reaches_too_far_is_refused_and_one_with_no_uvs_is_left_out(self):
        """A UV point thrown thousands of tiles out reads lines of texels all over the map, and costs a copy a
        tile: refused, with the reach said. A face whose UVs are no numbers has no texels."""
        quad = self._quad(0.25, 0.25, 0.5, 0.5)
        with self.assertRaises(ValueError) as refused:
            ImgUtils.uv_region_mask(quad + [[(0.1, 0.1), (0.2, 0.1), (5000.0, 0.3)]], size=32)
        self.assertIn("5,000", str(refused.exception))
        nan = [[(float("nan"), 0.1), (0.2, 0.1), (0.2, 0.2)]]
        self.assertTrue(np.array_equal(ImgUtils.uv_region_mask(quad + nan, size=32), ImgUtils.uv_region_mask(quad, size=32)))
        self.assertFalse(ImgUtils.uv_region_mask(nan, size=32).any())

    def test_a_shell_smaller_than_a_texel_still_owns_its_texel(self):
        """Bug: coverage is sampled twice a texel each way, so a shell under half a texel wide between two samples
        was no texel at all: a small part's region was empty on the preview and not on the full map. Each
        triangle's center texel is its own. Fixed: 2026-12-13."""
        speck = self._quad(0.4125, 0.4125, 0.4625, 0.4625)  # 0.4 of a texel at 8 px, inside (row 4, column 3)
        self.assertEqual(int(ImgUtils.rasterize_uv_triangles(speck, size=8, supersample=2).max()), 0, "no sample in it")
        mask = ImgUtils.uv_region_mask(speck, size=8, padding=0)
        self.assertEqual(np.argwhere(mask).tolist(), [[4, 3]])
        self.assertEqual(int(ImgUtils.uv_region_mask(speck, size=8, padding=1).sum()), 9, "and its padding grows from it")
        taken = ImgUtils.uv_region_mask(speck, size=8, others=self._quad(0.0, 0.0, 1.0, 1.0), padding=0)
        self.assertFalse(taken.any(), "a texel another face covers whole is not the speck's")

    def test_it_says_how_much_of_the_part_other_faces_lie_over(self):
        """UVs laid over each other (a stacked or mirrored shell) read the same texels: no mask parts them, so
        the caller is told how much of the part that is."""
        quad = self._quad(0.25, 0.25, 0.75, 0.75)
        mask, shared = ImgUtils.uv_region_mask(quad, size=32, others=self._quad(1.25, 0.25, 1.75, 0.75), return_shared=True)
        self.assertTrue(mask[16, 16], "a tie is the selection's: the part is still its own")
        self.assertEqual(shared, 1.0, "a shell stacked a tile over lies on all of it")
        beside = ImgUtils.uv_region_mask(quad, size=32, others=self._quad(0.75, 0.25, 0.95, 0.75), return_shared=True)
        self.assertEqual(beside[1], 0.0, "faces that only share an edge lie over none of it")
        self.assertEqual(ImgUtils.uv_region_mask(quad, size=32, return_shared=True)[1], 0.0)
        self.assertEqual(ImgUtils.uv_region_mask([], size=32, others=quad, return_shared=True)[1], 0.0)

    def test_nothing_selected_is_an_empty_mask(self):
        mask = ImgUtils.uv_region_mask(np.zeros((0, 3, 2)), size=16, others=self._quad(0.1, 0.1, 0.9, 0.9))
        self.assertEqual((mask.shape, bool(mask.any())), ((16, 16), False))


class RasterizeSilhouetteTest(unittest.TestCase):
    """ImgUtils.rasterize_silhouette — DCC-agnostic shadow-silhouette rasterizer (numpy only)."""

    # A unit quad on the XY plane (z const) -> two triangles.
    QUAD = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=float)
    TRIS = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)

    def test_returns_rgba_uint8(self):
        img = ImgUtils.rasterize_silhouette([(self.QUAD, self.TRIS)], size=64, axis="z")
        self.assertEqual(img.shape, (64, 64, 4))
        self.assertEqual(img.dtype, np.uint8)

    def test_uniform_sharp_coverage(self):
        # blur=0 -> sharp; quad [-1,1] with extent=2.2 maps to ~px 3..60 of 64 (~0.79 coverage).
        a = ImgUtils.rasterize_silhouette(
            [(self.QUAD, self.TRIS)],
            size=64,
            axis="z",
            uniform_alpha=True,
            blur_amount=0,
        )[:, :, 3]
        self.assertGreater((a > 0).mean(), 0.6)
        self.assertLess((a > 0).mean(), 0.95)
        self.assertGreater(a[32, 32], 0)  # centre filled
        self.assertEqual(a[0, 0], 0)  # corner empty (quad < frame)

    def test_contact_falloff_is_a_gradient(self):
        a = ImgUtils.rasterize_silhouette(
            [(self.QUAD, self.TRIS)], size=64, axis="z", blur_amount=0
        )[:, :, 3].astype(float)
        self.assertGreater(
            a[a > 0].std(), 5.0
        )  # non-uniform alpha under the silhouette

    def test_auto_axis_nonempty(self):
        img = ImgUtils.rasterize_silhouette(
            [(self.QUAD, self.TRIS)], size=32, axis="auto"
        )
        self.assertTrue((img[:, :, 3] > 0).any())

    def test_empty_geometry_raises(self):
        with self.assertRaises(ValueError):
            ImgUtils.rasterize_silhouette([], size=16)

    def test_degenerate_triangle_no_crash(self):
        deg = np.zeros((3, 3), dtype=float)
        img = ImgUtils.rasterize_silhouette(
            [(deg, np.array([[0, 1, 2]]))], size=16, uniform_alpha=True
        )
        self.assertEqual(img.shape, (16, 16, 4))

    def test_pil_free_blur_path(self):
        """The default (blurred) path must work without PIL — blendertk's ShadowRig runs under
        Blender's PIL-less Python. Force ``Image=None`` so the numpy Gaussian fallback is exercised
        end-to-end through rasterize_silhouette."""
        import pythontk.img_utils._img_utils as iu

        saved = iu.Image
        iu.Image = None
        try:
            img = ImgUtils.rasterize_silhouette(
                [(self.QUAD, self.TRIS)], size=64, axis="z", blur_amount=1.5
            )
        finally:
            iu.Image = saved
        self.assertEqual(img.shape, (64, 64, 4))
        self.assertTrue((img[:, :, 3] > 0).any())


class GaussianBlurNumpyFallbackTest(unittest.TestCase):
    """ImgUtils._gaussian_blur_array_numpy — pure-numpy PIL-free blur (the Blender/no-PIL path)."""

    def test_2d_blur_smooths_and_preserves_shape_dtype(self):
        a = np.zeros((32, 32), dtype=np.uint8)
        a[16, 16] = 255  # impulse
        out = ImgUtils._gaussian_blur_array_numpy(a, 2.0, None)
        self.assertEqual(out.shape, (32, 32))
        self.assertEqual(out.dtype, np.uint8)
        self.assertLess(int(out[16, 16]), 255)  # spread the impulse
        self.assertGreater(int(out[16, 17]), 0)  # energy bled to neighbors

    def test_rgba_channel_restricted(self):
        rgba = (np.random.RandomState(0).rand(16, 16, 4) * 255).astype(np.uint8)
        out = ImgUtils._gaussian_blur_array_numpy(rgba, 2.0, "A")
        self.assertTrue(np.array_equal(out[:, :, :3], rgba[:, :, :3]))  # RGB untouched
        self.assertFalse(np.array_equal(out[:, :, 3], rgba[:, :, 3]))  # alpha blurred

    def test_matches_pil_path_closely(self):
        a = (np.random.RandomState(1).rand(32, 32) * 255).astype(np.uint8)
        pil = ImgUtils._gaussian_blur_array(a, 1.5, None)  # PIL (present in this env)
        npy = ImgUtils._gaussian_blur_array_numpy(a, 1.5, None)
        self.assertLess(
            float(np.abs(pil.astype(float) - npy.astype(float)).mean()), 6.0
        )


class ValidateImageIntegrityTest(unittest.TestCase):
    """ImgUtils.validate_image_integrity — pure-Python completeness check.

    Motivation: a truncated/partially-synced HDR loads as a null texture in
    Maya's Viewport 2.0 and crashes the IBL path; this gate refuses such files
    before they reach a native loader.
    """

    HDR_HEADER = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 16 +X 16\n"

    def _write(self, suffix, blob):
        f = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        f.write(blob)
        f.close()
        self.addCleanup(lambda: os.path.exists(f.name) and os.remove(f.name))
        return f.name

    def test_missing_file(self):
        ok, why = ImgUtils.validate_image_integrity(r"C:/no/such/file_xyz.hdr")
        self.assertFalse(ok)
        self.assertIn("not found", why)

    def test_empty_file(self):
        ok, why = ImgUtils.validate_image_integrity(self._write(".hdr", b""))
        self.assertFalse(ok)
        self.assertIn("empty", why)

    def test_truncated_hdr(self):
        # Declares 16x16 RLE but provides only the scanline marker, no data.
        path = self._write(".hdr", self.HDR_HEADER + b"\x02\x02\x00\x10")
        ok, why = ImgUtils.validate_image_integrity(path)
        self.assertFalse(ok)
        self.assertIn("truncated", why)

    def test_complete_flat_rgbe_hdr(self):
        # Old/flat RGBE: 16*16*4 bytes of pixel data, no run markers (width<8
        # marker path is skipped, so this exercises the flat fallback).
        blob = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 4\n" + b"\x10" * (
            4 * 4 * 4
        )
        ok, why = ImgUtils.validate_image_integrity(self._write(".hdr", blob))
        self.assertTrue(ok, why)

    def test_exr_bad_magic(self):
        ok, why = ImgUtils.validate_image_integrity(
            self._write(".exr", b"XXXX" + b"0" * 100)
        )
        self.assertFalse(ok)

    def test_exr_valid_magic(self):
        blob = b"\x76\x2f\x31\x01" + b"\x00" * 200
        ok, _ = ImgUtils.validate_image_integrity(self._write(".exr", blob))
        self.assertTrue(ok)

    def test_unknown_extension_is_not_rejected(self):
        ok, _ = ImgUtils.validate_image_integrity(
            self._write(".png", b"\x89PNG" + b"0" * 50)
        )
        self.assertTrue(ok)


class ListImageFilesTest(unittest.TestCase):
    """ImgUtils.list_image_files — the SfM-ingest directory-scan SSoT."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for name in ("b.png", "a.JPG", "notes.txt", "c.tiff"):
            with open(os.path.join(self.tmp, name), "wb") as f:
                f.write(b"x")

    def test_default_exts_sorted_names(self):
        # Case-insensitive ext match, non-images excluded, sorted by name.
        self.assertEqual(
            ImgUtils.list_image_files(self.tmp), ["a.JPG", "b.png", "c.tiff"]
        )

    def test_full_paths(self):
        paths = ImgUtils.list_image_files(self.tmp, full_paths=True)
        self.assertEqual(
            [os.path.basename(p) for p in paths], ["a.JPG", "b.png", "c.tiff"]
        )
        self.assertTrue(all(os.path.isfile(p) for p in paths))

    def test_custom_exts(self):
        self.assertEqual(ImgUtils.list_image_files(self.tmp, exts=(".png",)), ["b.png"])

    def test_exts_accepts_bare_string_and_any_case(self):
        # A bare string must not be tuple-ized into single characters,
        # and caller-supplied extensions match case-insensitively.
        self.assertEqual(ImgUtils.list_image_files(self.tmp, exts=".png"), ["b.png"])
        self.assertEqual(ImgUtils.list_image_files(self.tmp, exts=(".PNG",)), ["b.png"])
        self.assertEqual(ImgUtils.list_image_files(self.tmp, exts=(".jpg",)), ["a.JPG"])


class UniqueDirStemsTest(unittest.TestCase):
    """ImgUtils.unique_dir_stems — collision-proof per-source output names
    (the curator/equalizer key their per-source output dirs by these)."""

    def test_distinct_basenames_pass_through(self):
        from pythontk import ImgUtils

        self.assertEqual(
            ImgUtils.unique_dir_stems(["/x/capA", "/x/capB"]),
            ["capA", "capB"],
        )

    def test_same_basename_gets_parent_qualified(self):
        from pythontk import ImgUtils

        stems = ImgUtils.unique_dir_stems(["/x/capA/images", "/x/capB/images"])
        self.assertEqual(len(set(stems)), 2)
        self.assertEqual(stems, ["capA_images", "capB_images"])

    def test_identical_paths_fall_back_to_index(self):
        from pythontk import ImgUtils

        stems = ImgUtils.unique_dir_stems(["/x/a", "/x/a"])
        self.assertEqual(len(set(stems)), 2)

    def test_order_is_preserved(self):
        from pythontk import ImgUtils

        dirs = ["/p1/images", "/z/solo", "/p2/images"]
        stems = ImgUtils.unique_dir_stems(dirs)
        self.assertEqual(stems[1], "solo")
        self.assertEqual(len(set(stems)), 3)


class BitDepthAndBlurChannelRegressionTest(unittest.TestCase):
    """Regressions for the set_bit_depth canonical-mode remap and the
    gaussian_blur LA-alpha channel indexing (fix_groups_p2 entry 22)."""

    def test_set_bit_depth_normalizes_exotic_modes_without_crashing(self):
        """The old ``{v: k for k, v in bit_depth}`` inversion was order-dependent
        and kept only the LAST mode per bit count (16->'PA', 24->'HSV',
        32->'I;32LS'), so 'F'/'CMYK' raised ValueError on convert() and 'YCbCr'
        silently corrupted. A canonical map must normalize each exotic mode to a
        standard, loadable mode instead. (map_type is unknown so enforce_mode is
        skipped and the exotic input survives to the bit-depth branch.)"""
        for mode, expected in (
            ("F", "RGBA"),
            ("CMYK", "RGBA"),
            ("I", "RGBA"),
            ("YCbCr", "RGB"),
            ("LAB", "RGB"),
            ("HSV", "RGB"),
        ):
            with self.subTest(mode=mode):
                out = ImgUtils.set_bit_depth(Image.new(mode, (4, 4)), "__unknown__")
                self.assertEqual(out.mode, expected)

    def test_set_bit_depth_leaves_standard_modes_untouched(self):
        for mode in ("RGB", "RGBA", "L", "LA", "1", "P"):
            with self.subTest(mode=mode):
                out = ImgUtils.set_bit_depth(Image.new(mode, (4, 4)), "__unknown__")
                self.assertEqual(out.mode, mode)

    def test_set_bit_depth_keeps_alpha_and_scales_high_bit_values(self):
        """A two-band mode is a band and its alpha, and a float or 32-bit map
        keeps its values. Bug: LA and PA (16 bits in all) were read as one
        16-bit band and converted to I;16, their alpha dropped and an 8-bit
        value left near black; F and I were clipped (a float 0.5 to black).
        Fixed: 2026-12-03"""
        pa = Image.new("RGBA", (4, 4), (10, 20, 30, 50)).convert("PA")
        out = ImgUtils.set_bit_depth(pa, "__unknown__")
        self.assertEqual((out.mode, out.getpixel((0, 0))), ("RGBA", (10, 20, 30, 50)))
        la = ImgUtils.set_bit_depth(Image.new("LA", (4, 4), (100, 50)), "__unknown__")
        self.assertEqual(la.getpixel((0, 0)), (100, 50))
        half = ImgUtils.set_bit_depth(Image.new("F", (4, 4), 0.5), "__unknown__")
        self.assertEqual(half.getpixel((0, 0))[:3], (128, 128, 128))

    def test_gaussian_blur_la_alpha_pil_path(self):
        """gaussian_blur(channel='A') on an LA image must resolve the alpha band
        by its real position (index 1), not the fixed RGBA slot 3 -- which made
        ``idx >= len(bands)`` fire and raise 'Channel A not present'."""
        im = Image.new("LA", (16, 16))
        px = im.load()
        for x in range(16):
            for y in range(16):
                px[x, y] = (100, 0 if (x + y) % 2 == 0 else 255)  # flat L, noisy A
        out = ImgUtils.gaussian_blur(im, radius=2.0, channel="A")
        self.assertEqual(out.mode, "LA")
        in_l, in_a = (np.asarray(b) for b in im.split())
        out_l, out_a = (np.asarray(b) for b in out.split())
        self.assertTrue(np.array_equal(out_l, in_l))  # luminance untouched
        self.assertFalse(np.array_equal(out_a, in_a))  # alpha blurred

    def test_gaussian_blur_la_alpha_numpy_fallback_only_blurs_alpha(self):
        """The pure-numpy LA path used a fixed RGBA index map, so channel='A'
        (idx 3, not < 2 channels) fell through to blurring EVERY channel. It must
        blur only the alpha (index 1) and leave luminance intact."""
        arr = np.zeros((16, 16, 2), dtype=np.float64)
        arr[..., 0] = 0.5  # flat L
        arr[::2, ::2, 1] = 1.0  # noisy A
        out = ImgUtils._gaussian_blur_array_numpy(arr, 2.0, "A")
        self.assertTrue(np.allclose(out[..., 0], arr[..., 0]))  # L untouched
        self.assertFalse(np.allclose(out[..., 1], arr[..., 1]))  # A blurred


class TestKelvinToLinearRgb(unittest.TestCase):
    """Blackbody colour temperature -> linear RGB, for authoring light colour."""

    def _fn(self):
        from pythontk import ImgUtils

        return ImgUtils.kelvin_to_linear_rgb

    def test_warm_is_red_dominant_and_cool_is_balanced(self):
        warm = self._fn()(2700)
        cool = self._fn()(6500)
        self.assertGreater(warm[0], warm[1])
        self.assertGreater(warm[1], warm[2])
        # 6500K is near the white point: all three channels close together.
        self.assertLess(max(cool) - min(cool), 0.1, f"6500K not neutral: {cool}")

    def test_blue_rises_monotonically_with_temperature(self):
        blues = [self._fn()(k)[2] for k in (2000, 3000, 4000, 5000, 6500)]
        self.assertEqual(blues, sorted(blues), f"not monotonic: {blues}")

    def test_normalised_to_peak_one(self):
        for kelvin in (1500, 4000, 10000):
            self.assertAlmostEqual(max(self._fn()(kelvin)), 1.0, places=6)

    def test_unnormalised_keeps_the_fit_magnitudes(self):
        raw = self._fn()(2700, normalize=False)
        self.assertLessEqual(max(raw), 1.0)

    def test_out_of_range_is_clamped_not_raised(self):
        self.assertEqual(self._fn()(0), self._fn()(1000))
        self.assertEqual(self._fn()(100000), self._fn()(40000))

    def test_returns_linear_not_srgb(self):
        """The whole point: a light wants linear, and the fit outputs sRGB.

        At 2700K the sRGB green is ~0.66; linearized it must be markedly
        lower. Handing a light the display-referred value makes it too pale.
        """
        self.assertLess(self._fn()(2700)[1], 0.5)


class TestKelvinTint(unittest.TestCase):
    """A light's colour at a temperature, with unit luminance: hue apart from level."""

    def test_a_tint_has_unit_luminance_and_the_blackbody_hue(self):
        from pythontk import ImgUtils

        for kelvin in (2200, 2700, 4000, 6500, 9000):
            tint = ImgUtils.kelvin_tint(kelvin)
            self.assertAlmostEqual(float(ImgUtils.luminance(tint)), 1.0, places=6)
            rgb = ImgUtils.kelvin_to_linear_rgb(kelvin)
            for c, r in zip(tint, rgb):  # the same hue, scaled
                self.assertAlmostEqual(c / tint[1], r / rgb[1], places=6)
        self.assertEqual(ImgUtils.kelvin_tint(None), (1.0, 1.0, 1.0))
        warm = ImgUtils.kelvin_tint(2700)
        self.assertGreater(warm[0], warm[2])


class TestLuminance(unittest.TestCase):
    def test_bt709_weights_over_the_last_axis(self):
        from pythontk import Color, ImgUtils

        rgb = np.random.default_rng(0).random((4, 5, 4)).astype(np.float32)
        out = ImgUtils.luminance(rgb)
        self.assertEqual((out.shape, out.dtype), ((4, 5), np.float64))
        np.testing.assert_allclose(
            out, rgb[..., :3].astype(np.float64) @ np.asarray(Color.REC709_LUMINANCE)
        )
        self.assertAlmostEqual(float(ImgUtils.luminance([1, 1, 1])), 1.0, places=12)


class TestSampleBilinear(unittest.TestCase):
    def test_pixel_centres_are_exact_and_between_is_a_blend(self):
        from pythontk import ImgUtils

        arr = np.arange(12, dtype=np.float64).reshape(3, 4)
        px, py = np.array([0.0, 0.5, 3.0, 9.0]), np.array([0.0, 0.0, 2.0, -5.0])
        np.testing.assert_allclose(
            ImgUtils.sample_bilinear(arr, px, py), [0.0, 0.5, 11.0, 3.0]
        )  # clamped at the edges
        rgb = np.dstack([arr, arr * 2, arr * 3])
        np.testing.assert_allclose(
            ImgUtils.sample_bilinear(rgb, np.array([1.5]), np.array([1.0])),
            [[5.5, 11.0, 16.5]],
        )


class WebPWriteTest(unittest.TestCase):
    """WebP's writer defaults are the hazard, not the format.

    Pillow writes WebP at *lossy q80* unless told otherwise, so picking
    ".webp" off a format menu would silently degrade every map. save_image
    inverts that: lossless unless a quality is asked for.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="img_webp_")
        # Noise, not a flat fill — a constant image survives any codec and
        # would make a lossy write look lossless.
        rng = np.random.default_rng(0)
        self.src = Image.fromarray(
            rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), "RGB"
        )

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _path(self, name):
        return os.path.join(self.test_dir, name)

    def _off(self, path):
        """How far off the worst pixel's worst channel is, of 100."""
        return ImageCheck(self.src, by="number").compare(path, ImageLimits.exact()).off

    def test_webp_is_writable(self):
        self.assertIn("webp", ImgUtils.writable)
        self.assertIn("webp", ImgUtils.readable)

    def test_defaults_to_lossless(self):
        path = self._path("a.webp")
        ImgUtils.save_image(self.src, path)
        self.assertEqual(self._off(path), 0)

    def test_a_transparent_pixel_keeps_its_color(self):
        """The color under an alpha of 0 is data: a packed map's metallic and
        occlusion under a smoothness of 0, a cutout's fill under its holes.
        Bug: WebP's writer dropped it to black unless told ``exact``, lossless
        or not. Fixed: 2026-12-04"""
        color = np.full((16, 16, 3), (200, 120, 40), np.uint8)
        alpha = np.full((16, 16, 1), 255, np.uint8)
        alpha[:, :8] = 0
        packed = Image.fromarray(np.concatenate([color, alpha], axis=2))
        for name, quality, limit in (("lossless.webp", None, 0), ("lossy.webp", 90, 8)):
            with self.subTest(name):
                path = self._path(name)
                ImgUtils.save_image(packed, path, quality=quality)
                back = np.asarray(Image.open(path).convert("RGBA"), np.int16)
                under = np.abs(back[:, :8, :3] - color[:, :8]).max()
                self.assertLessEqual(under, limit)

    def test_quality_makes_it_lossy(self):
        lossless, lossy = self._path("b.webp"), self._path("c.webp")
        ImgUtils.save_image(self.src, lossless)
        ImgUtils.save_image(self.src, lossy, quality=80)
        self.assertGreater(self._off(lossy), 0)
        self.assertLess(os.path.getsize(lossy), os.path.getsize(lossless))

    def test_explicit_kwargs_outrank_the_default(self):
        # A caller who really wants lossless-with-effort keeps control.
        path = self._path("d.webp")
        ImgUtils.save_image(self.src, path, quality=80, lossless=True)
        self.assertEqual(self._off(path), 0)

    def test_quality_on_a_lossless_container_is_ignored(self):
        path = self._path("e.png")
        ImgUtils.save_image(self.src, path, quality=10)
        self.assertEqual(self._off(path), 0)

    def test_oversize_raises_before_the_encoder_does(self):
        big = Image.new("RGB", (ImgUtils.WEBP_MAX_DIMENSION + 1, 4))
        with self.assertRaises(ValueError) as ctx:
            ImgUtils.save_image(big, self._path("f.webp"))
        self.assertIn(str(ImgUtils.WEBP_MAX_DIMENSION), str(ctx.exception))

    def test_jpeg_defaults_to_444_chroma(self):
        """4:2:0 is what destroys a normal map's X/Y vectors."""
        path = self._path("g.jpg")
        ImgUtils.save_image(self.src, path)
        self.assertEqual(Image.open(path).layer[0][1:3], (1, 1))


class EffectiveModeTest(unittest.TestCase):
    """What a container actually stores, versus what it was handed.

    Invisible until after the write — half of these raise instead of
    degrading — so the table is measured, and the writer and the optimizer's
    prediction both read from it.
    """

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="img_mode_")

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_lossless_containers_hold_everything(self):
        for ext in ("png", "tiff", "tif"):
            for mode in ("L", "LA", "P", "RGB", "RGBA", "I;16"):
                self.assertEqual(ImgUtils.effective_mode(mode, ext), mode)

    def test_webp_has_no_grayscale_or_palette(self):
        self.assertEqual(ImgUtils.effective_mode("L", "webp"), "RGB")
        self.assertEqual(ImgUtils.effective_mode("P", "webp"), "RGB")
        self.assertEqual(ImgUtils.effective_mode("LA", "webp"), "RGBA")
        self.assertEqual(ImgUtils.effective_mode("RGB", "webp"), "RGB")

    def test_jpeg_has_no_alpha(self):
        for mode, expected in (("RGBA", "RGB"), ("LA", "L"), ("P", "RGB")):
            self.assertEqual(ImgUtils.effective_mode(mode, "jpg"), expected)
            self.assertEqual(ImgUtils.effective_mode(mode, "jpeg"), expected)

    def test_leading_dot_and_case_are_tolerated(self):
        self.assertEqual(ImgUtils.effective_mode("L", ".WEBP"), "RGB")

    def test_unknown_container_passes_the_mode_through(self):
        self.assertEqual(ImgUtils.effective_mode("L", "xyz"), "L")

    def test_table_matches_what_pillow_actually_writes(self):
        """The table is a measurement; this is the measurement. The float
        containers are OpenCV's writers: measured by the bands it reads back."""
        for ext, fallbacks in ImgUtils._CONTAINER_MODE_FALLBACKS.items():
            if ext in ImgUtils.DELIVERY_FORMATS:
                # Not a Pillow writer: the ktx2 rows are measured against the
                # encoder's staged PNG instead — test_ktx2_encoder.py,
                # ``test_staged_modes_match_the_fallback_table``.
                continue
            cv2 = None
            if ImgUtils.image_formats[ext].backend == "cv2":
                try:
                    import cv2
                except ImportError:
                    continue
            for mode in fallbacks:
                path = os.path.join(
                    self.test_dir, f"m_{ext}_{mode.replace(';', '')}.{ext}"
                )
                ImgUtils.save_image(Image.new(mode, (8, 8)), path)
                expected = ImgUtils.effective_mode(mode, ext)
                if cv2 is None:
                    self.assertEqual(Image.open(path).mode, expected, f"{mode} -> .{ext}")
                    continue
                data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                bands = 1 if data.ndim == 2 else data.shape[2]
                self.assertEqual(bands, len(Image.new(expected, (1, 1)).getbands()), f"{mode} -> .{ext}")

    def test_modes_jpeg_used_to_reject_now_save(self):
        """Regression: save_image special-cased only RGBA, so P / LA / I;16
        raised OSError on a .jpg write."""
        for mode in ("P", "LA", "RGBA", "I;16"):
            path = os.path.join(self.test_dir, f"j_{mode.replace(';', '')}.jpg")
            ImgUtils.save_image(Image.new(mode, (16, 16)), path)
            self.assertTrue(os.path.isfile(path), mode)

    def test_every_mode_saves_to_every_pillow_container(self):
        """Bug: PA, 32-bit integer, float, CMYK and YCbCr images raised
        OSError or ValueError on PNG, JPEG, BMP, TGA or GIF writes (a float
        map from numpy is mode F). Fixed: 2026-12-03"""
        modes = ("1", "L", "LA", "P", "PA", "RGB", "RGBA", "I", "I;16", "F", "CMYK", "YCbCr")
        for ext in ("png", "jpg", "bmp", "tga", "gif", "tiff", "webp"):
            for mode in modes:
                with self.subTest(ext=ext, mode=mode):
                    path = os.path.join(self.test_dir, f"e_{mode.replace(';', '')}.{ext}")
                    ImgUtils.save_image(Image.new(mode, (8, 8)), path)
                    self.assertTrue(os.path.isfile(path))

    def test_every_mode_keeps_its_values_in_the_mode_it_is_said_to(self):
        """A ramp, not a blank image: each container stores the mode
        effective_mode names, readably, and a 16-bit, 32-bit or float source
        keeps its values, scaled. Bug: WebP and GIF had no row for 32-bit
        integer or float images, so Pillow's own conversion clipped a 0-65535
        ramp white past 255 and truncated a 0-1 float one to black (a 0.98
        error); effective_mode named a mode the file did not hold (1-bit, CMYK
        and YCbCr in WebP, 1-bit in GIF and JPEG, YCbCr in JPEG); a YCbCr TIFF
        was written that Pillow cannot read; and WebP blacked out the gray
        under an LA image's transparent pixels. Fixed: 2026-12-04"""
        import numpy as np

        ramp = np.linspace(0.0, 1.0, 64).reshape(8, 8)
        gray = Image.fromarray((ramp * 255).astype(np.uint8))
        rgb = Image.merge(
            "RGB", (gray, gray.rotate(90), gray.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        )
        sources = {
            "1": gray.point(lambda v: 255 if v > 127 else 0).convert("1"),
            "L": gray,
            "LA": Image.merge("LA", (gray, gray.rotate(90))),
            "RGB": rgb,
            "RGBA": Image.merge("RGBA", (*rgb.split(), gray.rotate(90))),
            "I": Image.fromarray((ramp * 65535).astype(np.int32)),
            "I;16": Image.fromarray((ramp * 65535).astype(np.uint16)),
            "F": Image.fromarray(ramp.astype(np.float32)),
            "CMYK": rgb.convert("CMYK"),
            "YCbCr": rgb.convert("YCbCr"),
        }

        def gray_of(image):
            """Its color made gray on a 0-1 scale, whatever its depth."""
            values = ImgUtils.read_values(image)
            return values[..., :3].mean(axis=2) if values.shape[2] >= 3 else values[..., 0]

        for ext in ("png", "jpg", "bmp", "tga", "gif", "tiff", "tif", "webp"):
            for mode, source in sources.items():
                with self.subTest(ext=ext, mode=mode):
                    path = os.path.join(self.test_dir, f"v_{mode.replace(';', '')}.{ext}")
                    ImgUtils.save_image(source, path)
                    with Image.open(path) as back:
                        back.load()
                        self.assertEqual(back.mode, ImgUtils.effective_mode(mode, ext))
                        error = np.abs(gray_of(source) - gray_of(path)).max()
                    # Within a JPEG's or a palette's loss; a clipped ramp is 0.98.
                    self.assertLess(error, 0.1)

    def test_an_alpha_a_container_drops_is_said_unless_opaque(self):
        """A container with no alpha (JPEG, Radiance HDR) drops it: said when
        the alpha holds anything but opaque white -- a packed map's data, a
        mask -- and quiet when it is opaque. Bug: always quiet.
        Fixed: 2026-12-03"""
        data = Image.new("RGBA", (8, 8), (10, 20, 30, 128))
        # Radiance HDR is written through OpenCV, an optional dependency.
        for ext in ("jpg", "hdr") if HAS_CV2 else ("jpg",):
            with self.subTest(ext=ext):
                with self.assertLogs(ImgUtils.logger, "WARNING") as caught:
                    ImgUtils.save_image(data, os.path.join(self.test_dir, f"a.{ext}"))
                self.assertTrue(any("channel A" in m for m in caught.output), caught.output)
        opaque = Image.new("RGBA", (8, 8), (10, 20, 30, 255))
        with self.assertLogs(ImgUtils.logger, "WARNING") as caught:
            ImgUtils.logger.warning("the only warning")
            ImgUtils.save_image(opaque, os.path.join(self.test_dir, "o.jpg"))
        self.assertEqual(len(caught.output), 1, caught.output)

    def test_high_entropy_jpeg_survives_optimize(self):
        """Regression: q95 + 4:4:4 + optimize=True overflowed Pillow's buffer.

        In optimize mode libjpeg needs one buffer sized for the whole encoded
        image, and Pillow guesses it from the pixel count (``2*w*h`` at quality
        >= 95) on the assumption of 4:2:0 chroma. The JPEG defaults changed to
        q95 at 4:4:4 -- right for a normal map, whose X/Y vectors chroma
        subsampling turns to mush -- and full-resolution chroma on a
        high-frequency map exceeds that guess, so Pillow raised ``OSError:
        broken data stream when writing image file`` instead of growing it.

        ``optimize=True`` is not hypothetical: ``MapOptimizer.optimize_map``
        passes it on every save, so this broke the .jpg path of the texture
        optimizer for exactly the detailed maps it exists to process. Measured
        on random-noise RGB before the fix: 256^2 encoded to 159 KB against a
        131 KB budget and 1024^2 to 2.48 MB against 2 MB -- every size failed.
        """
        import numpy as np

        rng = np.random.default_rng(0)
        for size in (256, 512):
            noise = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
            path = os.path.join(self.test_dir, f"noise_{size}.jpg")
            ImgUtils.save_image(Image.fromarray(noise, "RGB"), path, optimize=True)
            self.assertTrue(os.path.isfile(path), f"{size} did not write")
            self.assertGreater(os.path.getsize(path), 0, f"{size} wrote empty")

    def test_rgb_to_gif_quantises_adaptively(self):
        """Regression: the container-mode fallback used the WEB palette.

        GIF is always palettised, so ``_CONTAINER_MODE_FALLBACKS`` coerces
        RGB -> P before the write. A bare ``convert("P")`` takes Pillow's
        default 216-colour WEB palette, where the ``GifImagePlugin`` write this
        fallback replaced quantized ADAPTIVELY. Measured on a gradient:
        49/255 max (19.4 mean) round-trip error against the plugin's 17/2.76 --
        a visible banding regression from a change meant only to pick the mode.
        """
        import numpy as np

        size = 128
        ramp = np.zeros((size, size, 3), np.uint8)
        ramp[..., 0] = np.linspace(0, 255, size, dtype=np.uint8)[None, :]
        ramp[..., 1] = np.linspace(0, 255, size, dtype=np.uint8)[:, None]
        ramp[..., 2] = 128

        path = os.path.join(self.test_dir, "ramp.gif")
        ImgUtils.save_image(Image.fromarray(ramp, "RGB"), path)
        back = np.asarray(Image.open(path).convert("RGB"), np.int16)
        error = np.abs(back - ramp.astype(np.int16))

        # The plugin's own adaptive quantization scores 17 max / 2.76 mean; the
        # WEB palette scores 49 / 19.4. Bound between them, nearer the good one.
        self.assertLess(int(error.max()), 30, "palette looks non-adaptive")
        self.assertLess(float(error.mean()), 6.0, "palette looks non-adaptive")

    def test_jpeg_buffer_widening_is_not_leaked_globally(self):
        """The MAXBLOCK bump is per-save: it is process-wide state."""
        from PIL import ImageFile

        before = ImageFile.MAXBLOCK
        img = Image.new("RGB", (64, 64), (128, 64, 32))
        ImgUtils.save_image(
            img, os.path.join(self.test_dir, "restore.jpg"), optimize=True
        )
        self.assertEqual(ImageFile.MAXBLOCK, before)


class _FakeKtx2Encoder:
    """Records encode calls and writes a KTX2-magic marker file."""

    MAGIC = b"\xabKTX 20\xbb\r\n\x1a\n"

    def __init__(self):
        self.calls = []

    def encode(
        self, source, output, codec="UASTC", srgb=True, mipmaps=True, quality=None
    ):
        self.calls.append(
            {
                "codec": codec,
                "srgb": srgb,
                "mipmaps": mipmaps,
                "quality": quality,
                "size": getattr(source, "size", None),
                "mode": getattr(source, "mode", None),
            }
        )
        with open(output, "wb") as fh:
            fh.write(self.MAGIC + codec.encode("ascii"))
        return output


class ImgKtx2RoutingTest(BaseTestCase):
    """save_image's ktx2 delivery route and its capability surfaces."""

    def setUp(self):
        super().setUp()
        self.out_dir = os.path.join(
            os.path.dirname(__file__), "temp_tests", f"imgktx2_{self._testMethodName}"
        )
        os.makedirs(self.out_dir, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.out_dir, ignore_errors=True)
        self.fake = _FakeKtx2Encoder()
        ImgUtils.register_ktx2_encoder(self.fake)
        self.addCleanup(ImgUtils.register_ktx2_encoder, None)

    def test_delivery_formats_stay_out_of_writable(self):
        """The index-persistence contract: ``writable`` must not grow."""
        self.assertIn("ktx2", ImgUtils.DELIVERY_FORMATS)
        self.assertNotIn("ktx2", ImgUtils.writable)
        self.assertNotIn("ktx2", ImgUtils.image_formats)

    def test_effective_mode_flattens_sixteen_bit(self):
        self.assertEqual(ImgUtils.effective_mode("I;16", "ktx2"), "L")
        self.assertEqual(ImgUtils.effective_mode("I", "ktx2"), "L")
        self.assertEqual(ImgUtils.effective_mode("P", "ktx2"), "RGB")

    def test_save_image_routes_to_registered_encoder(self):
        path = os.path.join(self.out_dir, "wall.ktx2")
        ImgUtils.save_image(
            ImgUtils.create_image("RGB", (8, 8), (200, 30, 40)),
            path,
            compression="ETC1S",
            quality=70,
            colorspace="linear",
        )
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(len(self.fake.calls), 1)
        call = self.fake.calls[0]
        self.assertEqual(call["codec"], "ETC1S")
        self.assertFalse(call["srgb"])
        self.assertTrue(call["mipmaps"])
        self.assertEqual(call["quality"], 70)

    def test_the_rdo_pair_rides_a_uastc_save_only(self):
        """``save_image`` hands the RDO pair to a UASTC encode and to nothing
        else: an ETC1S encode has no RDO stage, and an encoder that models
        neither keyword -- this file's fake -- must still take every save that
        does not use them. Added: 2026-09-19"""
        image = ImgUtils.create_image("RGB", (8, 8))
        ImgUtils.save_image(
            image,
            os.path.join(self.out_dir, "color.ktx2"),
            compression="ETC1S",
            uastc_rdo=1.0,
            uastc_rdo_dictionary=1024,
        )
        self.assertEqual(self.fake.calls[-1]["codec"], "ETC1S")

        seen = {}

        class _RdoAware(_FakeKtx2Encoder):
            def encode(
                self, source, output, uastc_rdo=None, uastc_rdo_dictionary=None, **kw
            ):
                seen.update(rdo=uastc_rdo, rdo_dictionary=uastc_rdo_dictionary)
                return super().encode(source, output, **kw)

        ImgUtils.register_ktx2_encoder(_RdoAware())
        ImgUtils.save_image(
            image,
            os.path.join(self.out_dir, "normal.ktx2"),
            compression="UASTC",
            uastc_rdo=0.75,
            uastc_rdo_dictionary=1024,
        )
        self.assertEqual(seen, {"rdo": 0.75, "rdo_dictionary": 1024})

    def test_save_image_ktx2_defaults_to_uastc_srgb(self):
        """A bare save with no map-type context takes the quality-safe codec."""
        ImgUtils.save_image(
            ImgUtils.create_image("RGB", (8, 8)),
            os.path.join(self.out_dir, "bare.ktx2"),
        )
        call = self.fake.calls[0]
        self.assertEqual(call["codec"], "UASTC")
        self.assertTrue(call["srgb"])

    def test_ktx2_available_reflects_registration(self):
        self.assertTrue(ImgUtils.ktx2_available())

    def test_ktx2_available_is_a_predicate_when_the_resolver_refuses(self):
        """A resolver that raises (no binary, no catalog) means "not
        available" -- the caller asked a question, not for an install."""
        from unittest import mock

        with mock.patch.object(
            ImgUtils, "resolve_ktx2_encoder", side_effect=FileNotFoundError("none")
        ):
            self.assertFalse(ImgUtils.ktx2_available())

    def test_missing_encoder_raises_fix_shaped_error(self):
        from unittest import mock

        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

        ImgUtils.register_ktx2_encoder(None)
        with (
            mock.patch.object(Ktx2Encoder, "available", return_value=False),
            mock.patch.object(
                Ktx2Encoder, "resolve_toktx", side_effect=FileNotFoundError("no toktx")
            ),
        ):
            self.assertFalse(ImgUtils.ktx2_available())
            with self.assertRaises(FileNotFoundError) as ctx:
                ImgUtils.save_image(
                    ImgUtils.create_image("RGB", (4, 4)),
                    os.path.join(self.out_dir, "no_encoder.ktx2"),
                )
        self.assertIn("register_ktx2_encoder", str(ctx.exception))

    def test_required_raises_even_if_resolve_toktx_disagrees_with_available(self):
        """`resolve_ktx2_encoder(required=True)` must not fall through to
        `return None` when `available()` is False but `resolve_toktx(required=True)`
        unexpectedly succeeds (e.g. a race between the two discovery calls, or
        a partially-mocked test elsewhere) -- required=True is a promise of a
        usable encoder or a raise, never a silent None."""
        from unittest import mock

        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

        ImgUtils.register_ktx2_encoder(None)
        with (
            mock.patch.object(Ktx2Encoder, "available", return_value=False),
            mock.patch.object(
                Ktx2Encoder, "resolve_toktx", return_value=r"C:\fake\toktx.exe"
            ),
        ):
            with self.assertRaises(FileNotFoundError) as ctx:
                ImgUtils.resolve_ktx2_encoder(required=True)
        self.assertIn("register_ktx2_encoder", str(ctx.exception))

    def test_auto_install_returns_an_encoder_bound_to_the_installed_binary(self):
        """``auto_install=True`` forwards to ``Ktx2Encoder.resolve_toktx`` --
        the prompt policy included, so a GUI's consent dialog reaches the
        install -- and binds the path it returns, never a second discovery
        pass that could miss a just-written catalog entry."""
        from unittest import mock

        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

        ImgUtils.register_ktx2_encoder(None)

        def consent(question):
            return True

        with (
            mock.patch.object(Ktx2Encoder, "available", return_value=False),
            mock.patch.object(
                Ktx2Encoder, "resolve_toktx", return_value=r"C:\managed\toktx.exe"
            ) as resolve,
        ):
            encoder = ImgUtils.resolve_ktx2_encoder(
                required=True, auto_install=True, prompt=consent
            )
        self.assertIsInstance(encoder, Ktx2Encoder)
        self.assertEqual(encoder._toktx, r"C:\managed\toktx.exe")
        resolve.assert_called_once_with(
            required=True, auto_install=True, prompt=consent
        )

    def test_ensure_returns_none_when_an_encoder_is_already_available(self):
        """``None`` is the contract's "nothing was installed" — the value every
        caller branches on to decide whether to report a path. It must not
        offer an install, or a user with toktx already on PATH is asked to
        download it."""
        from unittest import mock

        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

        ImgUtils.register_ktx2_encoder(None)
        with mock.patch.object(Ktx2Encoder, "available", return_value=True):
            with mock.patch.object(Ktx2Encoder, "resolve_toktx") as resolve:
                self.assertIsNone(ImgUtils.ensure_ktx2_encoder())
        resolve.assert_not_called()

    def test_ensure_returns_the_path_it_installed(self):
        """The other half of the contract, and the reason it is a path rather
        than a bool: the caller reports WHAT answered."""
        from unittest import mock

        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

        ImgUtils.register_ktx2_encoder(None)

        def consent(question):
            return True

        with mock.patch.object(Ktx2Encoder, "available", return_value=False):
            with mock.patch.object(
                Ktx2Encoder, "resolve_toktx", return_value=r"C:\managed\toktx.exe"
            ):
                installed = ImgUtils.ensure_ktx2_encoder(prompt=consent)
        self.assertEqual(installed, r"C:\managed\toktx.exe")

    def test_ensure_raises_the_fix_shaped_error_when_declined(self):
        """Callers surface this verbatim, so it has to keep naming the install.

        Also pins the ``auto_install`` backstop: ``resolve_toktx`` returning a
        falsy path without raising (mocked here; a partial install or a future
        signature change for real) must NOT become a silent "nothing to
        install" -- ``required=True`` promises an encoder or an exception."""
        from unittest import mock

        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

        ImgUtils.register_ktx2_encoder(None)
        with mock.patch.object(Ktx2Encoder, "available", return_value=False):
            with mock.patch.object(Ktx2Encoder, "resolve_toktx", return_value=None):
                with self.assertRaises(FileNotFoundError) as ctx:
                    ImgUtils.ensure_ktx2_encoder(prompt=lambda _q: False)
        self.assertIn("register_ktx2_encoder", str(ctx.exception))


class OptionalPILGuardTest(unittest.TestCase):
    """Every module-level ``try: from PIL import …`` must bind ALL of its names.

    Pillow is optional here, and a guard that imports six names but only assigns
    ``Image = None`` in its ``except`` leaves the other five *undefined* — so the
    call site raises ``NameError: name 'ImageOps' is not defined`` instead of taking
    the intended "no Pillow" branch. It also defeats late provisioning: hosts that
    install Pillow *after* pythontk is imported (blendertk's ``ensure_image_deps``
    does exactly this inside Blender, whose bundled Python ships no PIL) re-bind
    these globals by looking for the ``None`` ones — a name that was never created
    is invisible to that repair, so the module stays broken for the whole session.
    That was a live failure: the Blender Material Converter could not pack
    Metallic/Smoothness.

    Static, so it holds for every module in the package — including ones added later
    — and it fails in an environment that *does* have Pillow, where the runtime
    NameError never shows up.
    """

    PKG_ROOT = REPO_ROOT / "pythontk"

    @staticmethod
    def _handler_bound_names(handler):
        """Names assigned anywhere in an ``except`` handler body (chained assignment
        included: ``a = b = c = None`` binds all three)."""
        bound = set()
        for node in ast.walk(handler):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        bound.add(target.id)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                if isinstance(node.target, ast.Name):
                    bound.add(node.target.id)
        return bound

    def test_module_level_pil_guards_bind_every_imported_name(self):
        offenders = []
        for path in sorted(self.PKG_ROOT.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for stmt in tree.body:  # module level only — a function-local import
                if not isinstance(stmt, ast.Try):  # raises at call time by design
                    continue
                imported = set()
                for node in stmt.body:
                    if (
                        isinstance(node, ast.ImportFrom)
                        and (node.module or "").split(".")[0] == "PIL"
                    ):
                        imported |= {a.asname or a.name for a in node.names}
                if not imported:
                    continue
                bound = set()
                for handler in stmt.handlers:
                    bound |= self._handler_bound_names(handler)
                unbound = imported - bound
                if unbound:
                    offenders.append(
                        f"{path.relative_to(REPO_ROOT).as_posix()}:{stmt.lineno} "
                        f"leaves {sorted(unbound)} unbound"
                    )
        self.assertEqual(
            offenders,
            [],
            "guarded PIL imports must assign every name in their except branch:\n"
            + "\n".join(offenders),
        )


class DroppedChannelsByModeTest(unittest.TestCase):
    """`dropped_channels` answers for a target MODE as well as a container.

    A registry-declared mode discards bands exactly the way a container does,
    so the band rule is asked the same question from two directions rather
    than written twice.
    """

    def test_a_narrowing_mode_drops_alpha(self):
        self.assertEqual(ImgUtils.dropped_channels("RGBA", target_mode="RGB"), ("A",))

    def test_a_widening_mode_drops_nothing(self):
        """Widening replicates or unrolls; it never truncates."""
        self.assertEqual(ImgUtils.dropped_channels("L", target_mode="RGB"), ())
        self.assertEqual(ImgUtils.dropped_channels("RGB", target_mode="RGBA"), ())

    def test_an_unchanged_mode_drops_nothing(self):
        self.assertEqual(ImgUtils.dropped_channels("RGBA", target_mode="RGBA"), ())

    def test_the_container_form_is_unchanged(self):
        """The ext question still answers as it did, from the same rule."""
        self.assertEqual(ImgUtils.dropped_channels("RGBA", "jpg"), ("A",))
        self.assertEqual(ImgUtils.dropped_channels("RGBA", "png"), ())


class ChannelsCarryingDataTest(unittest.TestCase):
    """A discarded band is only a LOSS when something was in it."""

    def test_a_varying_band_is_data(self):
        img = ImgUtils.create_image("RGBA", (4, 4), (255, 0, 0, 255))
        img.putpixel((0, 0), (255, 0, 0, 0))
        self.assertEqual(ImgUtils.channels_carrying_data(img, ("A",)), ("A",))

    def test_a_uniform_band_is_not_data(self):
        """A fully opaque alpha costs nothing, and shouting trains the reader
        past the line that matters."""
        img = ImgUtils.create_image("RGBA", (4, 4), (255, 0, 0, 255))
        self.assertEqual(ImgUtils.channels_carrying_data(img, ("A",)), ())

    def test_a_SINGLE_band_image_reports_its_one_band(self):
        """PIL answers one ``(min, max)`` pair for a single-band image rather
        than a tuple of them, so zipping it raw pairs the band with the
        minimum and the range test reads it as absent."""
        img = ImgUtils.create_image("L", (4, 4), 10)
        img.putpixel((0, 0), 200)
        self.assertEqual(ImgUtils.channels_carrying_data(img, ("L",)), ("L",))

    def test_a_SINGLE_band_image_that_does_not_vary_is_quiet(self):
        img = ImgUtils.create_image("L", (4, 4), 10)
        self.assertEqual(ImgUtils.channels_carrying_data(img, ("L",)), ())

    def test_a_band_the_image_does_not_have_is_ignored(self):
        img = ImgUtils.create_image("RGB", (4, 4), (255, 0, 0))
        self.assertEqual(ImgUtils.channels_carrying_data(img, ("A",)), ())

    def test_a_constant_alpha_short_of_opaque_is_data(self):
        """A packed map's uniform alpha is its constant smoothness: dropped,
        it reads as opaque, 1.0. Bug: only a VARYING band counted, so a
        constant 0.5 went without a word. Fixed: 2026-12-03"""
        for alpha in (0, 128):
            with self.subTest(alpha=alpha):
                img = ImgUtils.create_image("RGBA", (4, 4), (255, 0, 0, alpha))
                self.assertEqual(ImgUtils.channels_carrying_data(img, ("A",)), ("A",))


class ComposeRectTest(unittest.TestCase):
    """``ImgUtils.compose_rect`` -- two UV rects folded into one."""

    def test_composed_samples_what_the_two_steps_sampled(self):
        inner = [0.5, 0.25, 0.1, 0.6]
        outer = [0.8, 0.9, 0.05, 0.02]
        both = ImgUtils.compose_rect(outer, inner)
        for u, v in ((0.0, 0.0), (1.0, 1.0), (0.3, 0.7)):
            step = (u * inner[0] + inner[2], v * inner[1] + inner[3])
            want = (step[0] * outer[0] + outer[2], step[1] * outer[1] + outer[3])
            got = (u * both[0] + both[2], v * both[1] + both[3])
            self.assertAlmostEqual(want[0], got[0])
            self.assertAlmostEqual(want[1], got[1])

    def test_no_outer_rect_is_the_identity(self):
        rect = [0.5, 0.25, 0.1, 0.6]
        self.assertEqual(ImgUtils.compose_rect(None, rect), rect)


class ImgUtilsLayoutTest(unittest.TestCase):
    """The facade split by job keeps its surface and its layering."""

    _PKG = Path(__file__).resolve().parents[1] / "pythontk" / "img_utils"

    def _modules(self):
        return [self._PKG / "_img_utils.py"] + sorted(
            p for p in self._PKG.glob("_*.py") if p.name not in ("_img_utils.py",)
        )

    def test_no_module_level_import_of_an_engine(self):
        # A *_utils root sits below core_utils/engines: the texture taxonomy is
        # reached only through deferred imports inside the methods that need it.
        offenders = []
        for path in self._modules():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and "engines" in (
                    node.module or ""
                ):
                    offenders.append(f"{path.name}: {ast.unparse(node)}")
        self.assertEqual(offenders, [])

    def test_public_methods_stay_on_the_facade(self):
        # The resolver registers flat names (ptk.<method>) from the class's own
        # body, so a public method living only on an internal base drops out.
        for base in ImgUtils.__mro__[1:]:
            if base.__name__.startswith("_Img"):
                on_base = {n for n in vars(base) if not n.startswith("_")}
                self.assertEqual(on_base - set(vars(ImgUtils)), set(), base.__name__)


class DetectNormalMapFormatTest(unittest.TestCase):
    """ImgUtils.detect_normal_map_format -- the handedness read off a map's content.

    It is image analysis, so it lives in img_utils: the UV transfer (geo_utils,
    which ranks below the texture engines) reads it as well as MapFactory.
    """

    @staticmethod
    def _relief(green_down: bool) -> "Image.Image":
        """A hemisphere's tangent-space normals: OpenGL (G ~ +dH/drow), or DirectX."""
        n = 256
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
        r2 = ((xx - n / 2) ** 2 + (yy - n / 2) ** 2) / (n / 2) ** 2
        h = np.clip(1.0 - r2, 0.0, 1.0) * 40.0
        x = -np.gradient(h, axis=1)
        y = np.gradient(h, axis=0) * (-1.0 if green_down else 1.0)
        v = np.stack([x, y, np.ones_like(h)], axis=-1)
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        return Image.fromarray(np.round((v * 0.5 + 0.5) * 255).astype(np.uint8), "RGB")

    def test_relief_reads_its_convention_and_a_flat_fill_abstains(self):
        self.assertEqual(
            ImgUtils.detect_normal_map_format(self._relief(False)), "OpenGL"
        )
        self.assertEqual(
            ImgUtils.detect_normal_map_format(self._relief(True)), "DirectX"
        )
        flat = Image.new("RGB", (64, 64), (128, 128, 255))
        self.assertIsNone(ImgUtils.detect_normal_map_format(flat))

    def test_the_map_factory_reads_the_same(self):
        img = self._relief(False)
        self.assertEqual(
            TextureMapFactory.detect_normal_map_format(img),
            ImgUtils.detect_normal_map_format(img),
        )


class TonemapTest(unittest.TestCase):
    """ImgUtils.tonemap: a viewer's display transform, as its shader computes it."""

    # three.js ACESFilmicToneMapping (the WebXR viewer's), output linear 0..1:
    # frozen from the formula measured against the live viewer at 1.3/255.
    GOLDEN = {
        (0.18, 0.18, 0.18): (0.213105, 0.213105, 0.213103),
        (1.0, 1.0, 1.0): (0.763397, 0.763397, 0.763390),
        (0.05, 0.02, 0.01): (0.027060, 0.007393, 0.003022),
        (4.0, 2.0, 0.5): (0.971334, 0.892481, 0.691585),
        (0.0, 0.0, 0.0): (0.0, 0.0, 0.0),
    }

    def test_aces_filmic_matches_the_viewer(self):
        lin = np.array(list(self.GOLDEN), np.float32)
        out = ImgUtils.tonemap(lin, "aces_filmic")
        np.testing.assert_allclose(out, np.array(list(self.GOLDEN.values())), atol=2e-6)

    def test_exposure_scales_the_input(self):
        lin = np.random.default_rng(1).random((4, 5, 3)).astype(np.float32)
        np.testing.assert_allclose(
            ImgUtils.tonemap(lin, "aces_filmic", exposure=2.0),
            ImgUtils.tonemap(lin * 2.0, "aces_filmic"),
            atol=1e-6,
        )

    def test_an_unknown_operator_is_refused_by_name(self):
        with self.assertRaises(ValueError) as ctx:
            ImgUtils.tonemap(np.zeros((1, 1, 3)), "filmic9")
        self.assertIn("filmic9", str(ctx.exception))


class LinearToOklabTest(unittest.TestCase):
    """ImgUtils.linear_to_oklab against Bjorn Ottosson's reference values."""

    def test_reference_values(self):
        lab = ImgUtils.linear_to_oklab(np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
        np.testing.assert_allclose(lab[0], [1.0, 0.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(lab[1], [0.627955, 0.224863, 0.125846], atol=1e-4)
        np.testing.assert_allclose(lab[2], [0.866440, -0.233888, 0.179498], atol=1e-4)
        np.testing.assert_allclose(lab[3], [0.452014, -0.032457, -0.311528], atol=1e-4)

    def test_shape_is_kept(self):
        self.assertEqual(ImgUtils.linear_to_oklab(np.zeros((3, 4, 3))).shape, (3, 4, 3))


class ResampleAreaTest(unittest.TestCase):
    """ImgUtils.resample_area: exact box averaging of float data."""

    def test_an_integer_factor_is_the_block_mean(self):
        img = np.arange(4 * 6 * 2, dtype=np.float32).reshape(4, 6, 2)
        out = ImgUtils.resample_area(img, (3, 2))
        np.testing.assert_allclose(out, img.reshape(2, 2, 3, 2, 2).mean(axis=(1, 3)), atol=1e-5)

    def test_a_fractional_factor_weighs_by_overlap(self):
        row = np.array([[1.0, 2.0, 4.0]], np.float32)
        out = ImgUtils.resample_area(row, (2, 1))
        # output pixel 0 covers input [0, 1.5): 1 + half of 2; pixel 1 covers [1.5, 3)
        np.testing.assert_allclose(out, [[(1 + 0.5 * 2) / 1.5, (0.5 * 2 + 4) / 1.5]], atol=1e-6)

    def test_the_mean_is_kept(self):
        img = np.random.default_rng(2).random((37, 53, 3)).astype(np.float32)
        out = ImgUtils.resample_area(img, (20, 11))
        self.assertEqual(out.shape, (11, 20, 3))
        np.testing.assert_allclose(out.mean(axis=(0, 1)), img.mean(axis=(0, 1)), rtol=1e-4)

    def test_a_pixel_that_is_no_number_leaves_none_in_its_own_cells_alone(self):
        """One of them made every cell of the result so, unless the size was cut by a whole number."""
        img = np.random.default_rng(4).random((12, 12, 3)).astype(np.float32)
        for size in ((6, 6), (5, 5), (12, 5), (13, 13)):
            whole = ImgUtils.resample_area(img, size)
            for bad in (np.nan, np.inf, -np.inf):
                with self.subTest(size=size, bad=bad):
                    torn = img.copy()
                    torn[7, 4, 1] = bad
                    out = ImgUtils.resample_area(torn, size)
                    lost = np.isnan(out)
                    self.assertFalse(np.isinf(out).any())
                    self.assertTrue(1 <= lost.sum() <= 4, lost.sum())
                    self.assertTrue(lost[7 * size[1] // 12, 4 * size[0] // 12, 1])
                    np.testing.assert_array_equal(out[~lost], whole[~lost])


class WarpQuadTest(unittest.TestCase):
    """ImgUtils.warp_quad: a quadrilateral resampled onto a rectangle."""

    def test_the_full_frame_is_the_image(self):
        img = np.random.default_rng(3).random((6, 8, 3)).astype(np.float32)
        corners = [(0, 0), (8, 0), (8, 6), (0, 6)]  # pixel edges: TL, TR, BR, BL
        np.testing.assert_allclose(ImgUtils.warp_quad(img, corners, (8, 6)), img, atol=1e-5)

    def test_a_half_size_rectangle_samples_between_pixels(self):
        img = np.zeros((4, 4), np.float32)
        img[:, 2:] = 1.0  # right half lit
        out = ImgUtils.warp_quad(img, [(0, 0), (4, 0), (4, 4), (0, 4)], (2, 2))
        np.testing.assert_allclose(out, [[0.0, 1.0], [0.0, 1.0]], atol=1e-6)



class ImgUtilsReportingTest(unittest.TestCase):
    """What ImgUtils reports goes through its class logger, and a failure it
    cannot recover from raises (CODE_STANDARD section 8) -- never a print."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="ptk_img_report_")
        self.addCleanup(shutil.rmtree, self.temp_dir, ignore_errors=True)

    def test_a_missing_or_unreadable_image_is_named_and_skipped(self):
        good = os.path.join(self.temp_dir, "good.png")
        Image.new("RGB", (4, 4)).save(good)
        broken = os.path.join(self.temp_dir, "broken.png")
        with open(broken, "wb") as f:
            f.write(b"not an image")
        missing = os.path.join(self.temp_dir, "missing.png")
        with self.assertLogs(ImgUtils.logger, level="WARNING") as said:
            info = ImgUtils.get_image_info([good, broken, missing])
        self.assertEqual([entry["name"] for entry in info], ["good.png"])
        text = "\n".join(said.output)
        self.assertIn("broken.png", text)
        self.assertIn("missing.png", text)

    def test_an_unreadable_image_is_no_constant_colour_it_raises(self):
        with self.assertRaises(Exception):
            ImgUtils.is_image_constant(os.path.join(self.temp_dir, "nope.png"))

    def test_a_pot_resize_is_shown_by_default(self):
        """A resize the caller did not size itself is said where a user sees it."""
        from conftest import shown_by_default

        with shown_by_default(ImgUtils) as shown:
            resized = ImgUtils.ensure_pot(Image.new("RGB", (100, 60)))
        self.assertEqual(resized.size, (128, 64))
        self.assertIn("Resizing to POT: 100x60 -> 128x64", shown.getvalue())

    def test_a_constant_image_reads_its_colour(self):
        self.assertEqual(
            ImgUtils.is_image_constant(Image.new("RGB", (4, 4), (255, 0, 0))),
            (True, (255, 0, 0)),
        )
        noisy = Image.new("L", (2, 1))
        noisy.putpixel((1, 0), 200)
        self.assertEqual(ImgUtils.is_image_constant(noisy), (False, None))


def _ramp16():
    """A 16-bit gray ramp, 0..65535 across 256 texels: mid-gray on average."""
    im = Image.fromarray(np.tile(np.linspace(0, 65535, 256).astype(np.uint16), (4, 1)))
    assert im.mode.startswith("I;16"), im.mode
    return im


class HighBitMapsKeepTheirValuesTest(unittest.TestCase):
    """A 16-bit or float map reaching an 8-bit mode is scaled at its value
    (``ImgUtils.convert_mode``). Bug: ``enforce_mode`` and ``save_image``'s
    container fallbacks used Pillow's own convert, which clips at 255, so a
    16-bit height map came out white."""

    def test_enforce_mode_scales_a_16_bit_map(self):
        for compatible in (False, True):
            out = ImgUtils.enforce_mode(_ramp16(), "L", allow_compatible=compatible)
            self.assertAlmostEqual(float(np.asarray(out).mean()), 127.5, delta=1.0)
        rgb = ImgUtils.enforce_mode(_ramp16(), "RGB")
        self.assertAlmostEqual(float(np.asarray(rgb).mean()), 127.5, delta=1.0)

    def test_enforce_mode_scales_a_float_map(self):
        im = Image.fromarray(np.tile(np.linspace(0, 1, 256, dtype=np.float32), (4, 1)))
        out = ImgUtils.enforce_mode(im, "L")
        self.assertAlmostEqual(float(np.asarray(out).mean()), 127.5, delta=1.0)

    def test_an_8_bit_container_keeps_a_16_bit_maps_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ("jpg", "bmp", "webp", "tga"):
                path = os.path.join(tmp, f"height.{ext}")
                ImgUtils.save_image(_ramp16(), path)
                with Image.open(path) as saved:
                    mean = float(np.asarray(saved.convert("L")).mean())
                self.assertAlmostEqual(mean, 127.5, delta=3.0, msg=ext)

    def test_a_float_container_keeps_the_unit_range_of_each_mode(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("cv2 unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            sources = {
                "i16": _ramp16(),
                "f": Image.fromarray(np.tile(np.linspace(0, 1, 256, dtype=np.float32), (4, 1))),
                "l": Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (4, 1))),
            }
            for name, im in sources.items():
                path = os.path.join(tmp, f"{name}.exr")
                ImgUtils.save_image(im, path)
                data = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                self.assertAlmostEqual(float(data.max()), 1.0, delta=0.01, msg=name)
                self.assertAlmostEqual(float(data.min()), 0.0, delta=0.01, msg=name)
            la = Image.merge("LA", [sources["l"], sources["l"]])
            ImgUtils.save_image(la, os.path.join(tmp, "la.hdr"))  # raised a raw cv2.error


class ResizeKeepsDataInAlphaTest(unittest.TestCase):
    """A resize filters each band on its own: a map whose alpha is data (a
    packed smoothness, a mask) keeps the color of every texel. Bug: Pillow
    premultiplies RGBA on every non-nearest resample, so a texel of alpha 3
    came back (170, 85, 85) and one of alpha 0 black."""

    def _rgba(self, alpha):
        return Image.new("RGBA", (8, 8), (200, 100, 50, alpha))

    def test_resize_image(self):
        for alpha in (0, 3, 255):
            out = ImgUtils.resize_image(self._rgba(alpha), 4, 4)
            self.assertEqual(out.mode, "RGBA")
            np.testing.assert_allclose(out.getpixel((1, 1)), (200, 100, 50, alpha), atol=1)

    def test_ensure_pot_and_mipmaps(self):
        im = Image.new("RGBA", (6, 6), (200, 100, 50, 3))
        np.testing.assert_allclose(ImgUtils.ensure_pot(im).getpixel((3, 3)), (200, 100, 50, 3), atol=1)
        chain = ImgUtils.generate_mipmaps(self._rgba(3))
        np.testing.assert_allclose(chain[1].getpixel((1, 1)), (200, 100, 50, 3), atol=1)

    def test_a_luminance_alpha_map(self):
        im = Image.new("LA", (8, 8), (180, 2))
        np.testing.assert_allclose(ImgUtils.resize_image(im, 4, 4).getpixel((1, 1)), (180, 2), atol=1)


class FitWithinTest(unittest.TestCase):
    """``fit_within`` caps the longest edge, the other from the aspect: the
    size every texture ceiling resizes to. Added: 2026-12-03"""

    def test_the_longest_edge_takes_the_ceiling(self):
        self.assertEqual(ImgUtils.fit_within((4096, 1024), 1024), (1024, 256))
        self.assertEqual(ImgUtils.fit_within((1000, 3000), 512), (171, 512))
        self.assertEqual(ImgUtils.fit_within((5000, 2), 100), (100, 1))

    def test_a_size_that_fits_or_no_ceiling_is_kept(self):
        for ceiling in (2048, 0, None):
            with self.subTest(ceiling=ceiling):
                self.assertEqual(ImgUtils.fit_within((2048, 512), ceiling), (2048, 512))


class ResizeKeepsACutoutsEdgeTest(unittest.TestCase):
    """A cutout's alpha is coverage: ``alpha_is_transparency=True`` fills each
    hole's color from the nearest visible texel before the straight resample
    (alpha dilation), so the visible edge keeps its color. Bug: every band
    resampled straight (the data-alpha fix above), so the black under the
    holes bled into the edge: a dark fringe around every cutout resized.
    Fixed: 2026-12-03"""

    def test_the_edge_keeps_its_color(self):
        from conftest import cutout_map, edge_darkening

        for mode in ("RGBA", "LA"):
            with self.subTest(mode=mode):
                cutout = cutout_map(mode=mode)
                straight = ImgUtils.resize_image(cutout, 6, 6)
                self.assertGreater(edge_darkening(straight), 20)
                resized = ImgUtils.resize_image(cutout, 6, 6, alpha_is_transparency=True)
                self.assertEqual(resized.mode, mode)
                self.assertLessEqual(edge_darkening(resized), 1)
                # The coverage itself resamples as it did.
                self.assertEqual(
                    resized.getchannel("A").tobytes(), straight.getchannel("A").tobytes()
                )

    def test_pot_and_mips_keep_the_edge_when_told(self):
        """ensure_pot and generate_mipmaps take resize_image's
        alpha_is_transparency. Bug: neither could be told the alpha is a
        cutout's, so both darkened its edge. Fixed: 2026-12-04"""
        from conftest import cutout_map, edge_darkening

        cutout = cutout_map(size=(24, 24))  # rounds to 32
        self.assertGreater(edge_darkening(ImgUtils.ensure_pot(cutout)), 20)
        pot = ImgUtils.ensure_pot(cutout, alpha_is_transparency=True)
        self.assertEqual(pot.size, (32, 32))
        self.assertLessEqual(edge_darkening(pot), 1)
        for level in ImgUtils.generate_mipmaps(cutout_map(), alpha_is_transparency=True)[1:]:
            self.assertLessEqual(edge_darkening(level), 1, level.size)

    def test_a_map_with_no_holes_or_nothing_visible_resizes_as_before(self):
        from conftest import cutout_map

        for image in (
            Image.new("RGBA", (16, 16), (200, 100, 50, 128)),
            Image.new("RGBA", (16, 16), (200, 100, 50, 0)),
            cutout_map().convert("RGB"),
        ):
            with self.subTest(mode=image.mode, extrema=image.getextrema()):
                self.assertEqual(
                    ImgUtils.resize_image(image, 6, 6, alpha_is_transparency=True).tobytes(),
                    ImgUtils.resize_image(image, 6, 6).tobytes(),
                )


class PackedChannelsKeepTheirContainerTest(unittest.TestCase):
    """A packed or extracted map is written in its path's format, as
    ``save_image`` dispatches. Bug: the default ``output_format="PNG"`` reached
    Pillow as ``format=``, so a ``.tga`` held PNG bytes, and the Map Packer's
    "JPG" raised ``KeyError``."""

    def _bands(self):
        return {ch: Image.new("L", (4, 4), value) for ch, value in zip("RGB", (10, 20, 30))}

    def test_pack_writes_the_paths_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ext, expected, fmt in (("tga", "TGA", None), ("jpg", "JPEG", "JPG"), ("tif", "TIFF", "TIF")):
                path = os.path.join(tmp, f"packed.{ext}")
                kwargs = {"output_format": fmt} if fmt else {}
                ImgUtils.pack_channels(self._bands(), output_path=path, **kwargs)
                with Image.open(path) as saved:
                    self.assertEqual(saved.format, expected, ext)

    def test_output_format_names_the_extension_a_bare_path_lacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = ImgUtils.pack_channels(
                self._bands(), output_path=os.path.join(tmp, "packed"), output_format="TGA"
            )
            self.assertTrue(out.endswith(".tga"), out)
            with Image.open(out) as saved:
                self.assertEqual(saved.format, "TGA")

    def test_extract_writes_the_extension_it_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            rgb = Image.merge("RGB", list(self._bands().values()))
            out = ImgUtils.extract_channels(
                rgb, {"R": {"suffix": "_r"}}, output_dir=tmp, base_name="m", ext="tga"
            )
            with Image.open(out["R"]) as saved:
                self.assertEqual(saved.format, "TGA")


if __name__ == "__main__":
    unittest.main(exit=False)

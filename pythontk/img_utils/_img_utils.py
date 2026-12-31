# !/usr/bin/python
# coding=utf-8
from __future__ import annotations

import os
import math
import logging
import threading

# OpenEXR is enabled by the package root (pythontk/__init__.py): a call here
# made the resolver load this module, PIL and numpy at every import.
from contextlib import contextmanager
from typing import (
    List,
    Tuple,
    Dict,
    Union,
    Any,
    Callable,
    NamedTuple,
    Optional,
    Sequence,
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from PIL import Image as PILImage

try:
    import numpy as np
except ImportError as e:
    logging.getLogger(__name__).debug(f"# ImportError: {__file__}\n\t{e}")
    np = None  # type: ignore
try:
    from PIL import Image, ImageOps, ImageMode
except ImportError as e:
    logging.getLogger(__name__).debug(f"# ImportError: {__file__}\n\t{e}")
    # Bind EVERY name the ``try`` imports, not just ``Image``. Two reasons, and the
    # second is the one that bit: (1) an unbound name raises ``NameError`` at its call
    # site instead of taking the intended "no Pillow" branch, and (2) a name that was
    # never created is invisible to late provisioning -- blendertk's
    # ``ensure_image_deps`` installs Pillow into Blender's Python *after* pythontk is
    # already imported and then rebinds these globals, but it can only repair names
    # that exist. Leaving them out silently broke every ImageOps path in
    # Blender even once Pillow was present.
    Image = ImageOps = ImageMode = None  # type: ignore

# From this package:
from pythontk.core_utils._core_utils import CoreUtils
from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.core_utils.logging_mixin import LoggingMixin
from pythontk.core_utils.naming_convention import NamingConvention
from pythontk.file_utils._file_utils import FileUtils

# The facade's bodies, split by concept (CODE_STANDARD section 3): each is an
# ImgUtils base, so helpers resolve through ``cls`` and the public methods
# (signatures + docstrings) stay here for the flat ``ptk.<method>`` surface.
from pythontk.img_utils._image_header import _ImgHeaderInternal
from pythontk.img_utils._codecs import _ImgCodecInternal
from pythontk.img_utils._channels import _ImgChannelInternal
from pythontk.img_utils._filters import _ImgFilterInternal
from pythontk.img_utils._atlas import _ImgAtlasInternal
from pythontk.img_utils._rasterize import _ImgRasterizeInternal
from pythontk.img_utils._color_space import _ImgColorSpaceInternal


class ImageFormat(NamedTuple):
    """Per-format IO capability. ``backend`` selects the library used to read/write:
    ``"pil"``, Pillow (the default), or ``"cv2"``, OpenCV, for the float formats
    Pillow cannot handle (EXR, HDR).

    A class statement, not a ``namedtuple(...)`` assignment, so the resolver's
    lazy scan of this module publishes it as ``ptk.ImageFormat``.
    """

    read: bool
    write: bool
    backend: str


class ImgUtils(
    _ImgHeaderInternal,
    _ImgCodecInternal,
    _ImgChannelInternal,
    _ImgFilterInternal,
    _ImgAtlasInternal,
    _ImgRasterizeInternal,
    _ImgColorSpaceInternal,
    LoggingMixin,
    HelpMixin,
):
    """Helper methods for working with image file formats."""

    # ------------------------------------------------------------------
    # Image-format capability table — single source of truth for which
    # extensions are textures, whether each can be read/written, and which
    # backend handles it. The ``recognized`` / ``readable`` / ``writable``
    # sets below are *derived* from this table so they cannot drift.
    # ------------------------------------------------------------------
    image_formats: Dict[str, ImageFormat] = {
        "png": ImageFormat(True, True, "pil"),
        "jpg": ImageFormat(True, True, "pil"),
        "jpeg": ImageFormat(True, True, "pil"),
        "webp": ImageFormat(True, True, "pil"),
        "bmp": ImageFormat(True, True, "pil"),
        "tga": ImageFormat(True, True, "pil"),
        "tiff": ImageFormat(True, True, "pil"),
        "gif": ImageFormat(True, True, "pil"),
        "dds": ImageFormat(
            True, True, "pil"
        ),  # DXT-tier; BC7/BC6H unsupported by PIL's writer
        "exr": ImageFormat(True, True, "cv2"),
        "hdr": ImageFormat(True, True, "cv2"),
    }

    # A format's other spellings, each naming its row above: found and read as
    # that format, never offered as an output choice of its own. They trail
    # ``recognized`` / ``readable`` and stay out of ``writable``, whose order
    # output combos persist by index.
    _FORMAT_ALIASES: Dict[str, str] = {"tif": "tiff"}

    recognized = tuple(image_formats) + tuple(_FORMAT_ALIASES)  # discovery / dialogs
    readable = tuple(e for e, f in image_formats.items() if f.read) + tuple(
        _FORMAT_ALIASES
    )  # load / scan
    writable = tuple(
        e for e, f in image_formats.items() if f.write
    )  # convert / output menus

    # Backward-compatible alias for the historical flat list (discovery surfaces).
    texture_file_types = list(recognized)

    # Encode-only delivery containers, written through an external encoder
    # rather than PIL/cv2. Deliberately NOT folded into ``image_formats`` /
    # ``writable``: nothing here can be read back into an Image, and panels
    # persist their format combos by INDEX (``OutputTemplates.format_choices``
    # documents that position is a compatibility contract), so growing
    # ``writable`` would re-point every saved selection. A surface that wants
    # to offer KTX2 appends this set explicitly, gated on
    # :meth:`ktx2_available`.
    DELIVERY_FORMATS = ("ktx2",)

    # Containers only a DELIVERY carrier (a GLB, the web) may hold — never a
    # DCC scene's texture node or an FBX, whose consumers cannot read them.
    # A superset of DELIVERY_FORMATS: KTX2 is encode-only, while WebP is a
    # perfectly readable image *here* (PIL decodes it, glTF embeds it natively
    # via EXT_texture_webp) and still unreadable *there* — measured 2026-08-25,
    # a Maya `file` node pointed at a 64x64 .webp reports outSize 0x0 where
    # png / tga / jpg all report 64x64, and an FBX exported with webp maps
    # binds no textures in any consumer. So webp must NOT join
    # DELIVERY_FORMATS (that one routes `save_image` to the external KTX2
    # encoder and gates a UI on `ktx2_available`); the distinction is which
    # DESTINATION may carry it, which is what this set names.
    # Consumers: the scene-exporter texture clamp in mayatk / blendertk
    # (`_resolved_output_type` / `_scene_safe_output_type`) — the GLB's own
    # container row (`ExportRun.glb_texture_params`) is deliberately NOT
    # clamped by it.
    DELIVERY_ONLY_FORMATS = DELIVERY_FORMATS + ("webp",)

    # Plain photographic raster formats (dotted, lowercase) — the directory-scan
    # set shared by the photogrammetry/SfM ingest cluster (ExposureEqualizer /
    # ImageCurator / MaskGenerator). A deliberate semantic subset of
    # ``image_formats``: capture stills only, no float/texture formats.
    IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

    # DDS block-compression formats Pillow's writer handles directly (no external
    # tool). BC7 / BC6H are not in this set — they need a registered codec.
    PIL_DDS_PIXEL_FORMATS = ("DXT1", "DXT3", "DXT5", "BC5")

    # Containers whose writer accepts a lossy quality setting. Everything else in
    # ``image_formats`` is lossless (or float), so a quality request against one
    # is a caller mistake worth naming rather than dropping on the floor.
    LOSSY_FORMATS = ("jpg", "jpeg", "webp")

    # The subset with NO lossless mode at all, so naming one as the output
    # container IS a request to degrade the pixels -- there is no "write it
    # losslessly instead" for these. WebP is deliberately absent: it has a
    # lossless mode and ``_apply_lossy_kwargs`` selects it when no quality is
    # requested, so a WebP target degrades nothing by default.
    ALWAYS_LOSSY_FORMATS = ("jpg", "jpeg")

    # JPEG has no lossless mode, so ``quality=None`` still has to pick a number.
    # 95/4:4:4 rather than Pillow's 75/4:2:0: this is a *texture* library, and
    # chroma subsampling is what turns a normal map's X/Y vectors to mush.
    JPEG_DEFAULT_QUALITY = 95

    # WebP's hard encoder ceiling on either edge. A larger source has to stay PNG
    # or be resized first — the encoder's own error names the limit but not the fix.
    WEBP_MAX_DIMENSION = 16383

    #: Threads for a batch of image encodes (see :meth:`encode_workers`).
    #: Deliberately well below a modern core count: each worker holds a fully
    #: decoded source (a 4096 RGBA is 67 MB) beside its resize and encode
    #: buffers, and these batches routinely run inside a DCC that is already
    #: holding the exported scene -- the ceiling is host memory, not cores.
    ENCODE_WORKERS = 8

    @classmethod
    def encode_workers(cls, requested: Optional[int] = None) -> int:
        """Threads for a batch of encodes: *requested* as given (at least 1),
        else :attr:`ENCODE_WORKERS` capped by the core count.

        The one policy the GLB texture pass (``MeshConvert.optimize_glb_textures``),
        ``MapOptimizer.optimize_maps`` and the DCC exporters' texture passes
        share. Pillow decodes, resizes and encodes in C with the GIL released,
        so threads scale close to linearly (measured: 31.8 s serial for 27
        production images).
        """
        if requested:
            return max(1, int(requested))
        return max(1, min(cls.ENCODE_WORKERS, os.cpu_count() or 1))

    # What each container ACTUALLY stores when it cannot hold the requested mode.
    # Measured against Pillow's writers (save + reopen), not assumed — half of
    # these raise rather than degrade, so a caller cannot discover them by
    # inspecting the result.
    #
    # This exists because a container's limits are invisible until after the
    # write: WebP has no grayscale mode at all, so an "L" roughness map comes
    # back as RGB. Left implicit, the optimizer would report 8-bit for a file
    # that is 24-bit on disk, and its dry run would predict a mode the real run
    # could not produce. Only modes whose stored form DIFFERS are listed.
    _CONTAINER_MODE_FALLBACKS: Dict[str, Dict[str, str]] = {
        # Holds the rest, 16-bit included; a 32-bit integer band is stored as
        # the 16 bits Pillow's writer kept of it (its own "I" support is
        # deprecated), a float one reduced to 8-bit.
        "png": {"PA": "RGBA", "I": "I;16", "F": "L", "CMYK": "RGB", "YCbCr": "RGB"},
        # RGB or RGBA alone, 8-bit: no grayscale and no palette; alpha survives.
        "webp": {
            "1": "RGB", "L": "RGB", "P": "RGB", "I;16": "RGB", "I": "RGB", "F": "RGB",
            "LA": "RGBA", "PA": "RGBA", "CMYK": "RGB", "YCbCr": "RGB",
        },
        # No alpha of any kind, no palette, 8-bit only; YCbCr reads back as RGB.
        "jpg": {
            "1": "L", "LA": "L", "P": "RGB", "PA": "RGB", "RGBA": "RGB", "I;16": "L",
            "I": "L", "F": "L", "YCbCr": "RGB",
        },
        "jpeg": {
            "1": "L", "LA": "L", "P": "RGB", "PA": "RGB", "RGBA": "RGB", "I;16": "L",
            "I": "L", "F": "L", "YCbCr": "RGB",
        },
        # Writes 24-bit; alpha is dropped and high-bit grayscale flattened.
        "bmp": {
            "LA": "L", "PA": "RGB", "RGBA": "RGB", "I;16": "L", "I": "L", "F": "L",
            "CMYK": "RGB", "YCbCr": "RGB",
        },
        "tga": {
            "PA": "RGBA", "I;16": "RGB", "I": "RGB", "F": "RGB",
            "CMYK": "RGB", "YCbCr": "RGB",
        },
        # Always palettized, whatever goes in.
        "gif": {
            "1": "P", "L": "P", "LA": "P", "RGB": "P", "RGBA": "P", "I;16": "P",
            "I": "P", "F": "P", "PA": "P", "CMYK": "P", "YCbCr": "P",
        },
        # Holds every mode but YCbCr, which Pillow writes and cannot read back.
        "tiff": {"YCbCr": "RGB"},
        # Basis Universal (KTX2) is 8-bit LDR: 16-bit grayscale flattens (a
        # precision loss the optimizer announces), palettes unroll, print and
        # video color models become RGB. The encoder stages exactly this
        # stored mode to the PNG toktx reads.
        "ktx2": {
            "1": "L", "P": "RGB", "PA": "RGBA", "I;16": "L", "I": "L",
            "CMYK": "RGB", "YCbCr": "RGB",
        },
        # The float containers (OpenCV's writers) keep a high-bit band as it
        # is, at its full scale. EXR stores 1-4 channels as given (an even
        # count carries alpha), so only a palette unrolls; Radiance HDR stores
        # RGB alone, a gray band repeated and alpha dropped.
        "exr": {"1": "L", "P": "RGB", "PA": "RGBA", "CMYK": "RGB", "YCbCr": "RGB"},
        "hdr": {
            "1": "RGB", "L": "RGB", "LA": "RGB", "P": "RGB", "PA": "RGB",
            "RGBA": "RGB", "CMYK": "RGB", "YCbCr": "RGB",
        },
    }

    @classmethod
    def effective_mode(cls, mode: str, ext: str) -> str:
        """The mode *ext* will actually store for an image in *mode*.

        Returns *mode* unchanged when the container can hold it — including for
        every container with no entry in :attr:`_CONTAINER_MODE_FALLBACKS`. A
        format's other spelling (``.tif``) reads its row.

        Parameters:
            mode: Requested PIL mode.
            ext: Target extension, with or without a leading dot.

        Returns:
            str: The stored mode — use it to predict or report what is on disk
            rather than what was handed to the writer.
        """
        ext = (ext or "").lower().lstrip(".")
        ext = cls._FORMAT_ALIASES.get(ext, ext)
        return cls._CONTAINER_MODE_FALLBACKS.get(ext, {}).get(mode, mode)

    @classmethod
    def dropped_channels(
        cls, mode: str, ext: str = "", *, target_mode: str = ""
    ) -> Tuple[str, ...]:
        """Band names a write or a conversion cannot keep from *mode*.

        A widening is not automatically a loss — "L" to WebP's RGB duplicates
        the one channel it had. This names the channels that actually go away,
        which for a PACKED map is the difference between a container note and
        destroyed data: MSAO carries Smoothness in alpha, so writing one to
        JPEG silently discards a material input rather than a transparency.

        Answers for a CONTAINER (*ext*) or for an explicit *target_mode* --
        a registry-declared mode narrows the same way a container does, and
        the band rule below is subtle enough that asking it twice would be
        two chances to get it wrong. Pass exactly one; *target_mode* wins.

        Parameters:
            mode: The source image mode.
            ext: The container being written to. Resolved through
                :meth:`effective_mode`.
            target_mode: An explicit destination mode, used verbatim.

        Returns:
            tuple: Band names present in *mode* but absent from the stored
            mode, in the source's own band order. Empty when nothing is lost.
        """
        stored = target_mode or cls.effective_mode(mode, ext)
        if stored == mode:
            return ()
        try:
            have = ImageMode.getmode(mode).bands
            kept = set(ImageMode.getmode(stored).bands)
        except (KeyError, ValueError):
            return ()
        # Comparing band NAMES alone is wrong: it reports "L" as dropped when
        # WebP stores an "L" map as RGB, which replicates the single channel
        # rather than truncating it. A band only disappears when the stored
        # mode has no counterpart carrying its data, and widening always has
        # one — "L"/"P" -> RGB replicate or unroll, "RGB" -> "P" quantizes but
        # keeps color, "I;16" -> "L" loses precision, not a channel. Across
        # every entry in _CONTAINER_MODE_FALLBACKS that leaves alpha as the one
        # band a container genuinely discards.
        return tuple(b for b in have if b == "A" and b not in kept)

    @classmethod
    def channels_carrying_data(cls, image, bands) -> Tuple[str, ...]:
        """Which of *bands* actually hold data in *image*.

        A dropped channel is only a LOSS if something was in it. Alpha that
        is uniformly opaque -- a lightmap, an albedo with no transparency --
        costs nothing, and warning about it trains the reader straight past
        the line that matters. Any other alpha is data, a constant one too:
        a packed map's uniform 0.5 is its smoothness, and dropping it reads
        as opaque, 1.0. Another band is data when it varies.

        Parameters:
            image: A PIL image.
            bands: Band names to test, e.g. the result of
                :meth:`dropped_channels`.

        Returns:
            tuple: Those of *bands* the image both HAS and varies across.
        """
        if not bands:
            return ()
        try:
            ranges = image.getextrema()
        except OSError:  # truncated source -- the writer will surface it
            return ()
        # A SINGLE-band image answers one ``(min, max)`` pair rather than a
        # tuple of them, so zipping it raw pairs the band with the MINIMUM and
        # the test below then reads it as "not a range" and stays quiet.
        if ranges and not isinstance(ranges[0], tuple):
            ranges = (ranges,)
        extrema = dict(zip(image.getbands(), ranges))
        return tuple(
            b
            for b in bands
            if isinstance(extrema.get(b), tuple)
            and (
                extrema[b] != (255, 255) if b == "A" else extrema[b][0] != extrema[b][1]
            )
        )

    @classmethod
    def channel_loss_warning(cls, image, ext: str) -> Optional[str]:
        """The warning for writing *image* to *ext* when that discards a
        channel holding data (:meth:`channels_carrying_data`), else None.

        A PACKED map is the case that matters: its alpha is a material input
        (MSAO keeps Smoothness there), so discarding it changes how the
        surface renders. The wording lives here, once: :meth:`save_image`
        says it while writing, and ``MapOptimizer`` in its dry run and before
        its own widening write.

        Parameters:
            image: A PIL image.
            ext: The container, with or without a leading dot.

        Returns:
            str | None: The warning, or None when no channel holding data is lost.
        """
        ext = (ext or "").lower().lstrip(".")
        dropped = cls.dropped_channels(image.mode, ext)
        carrying = cls.channels_carrying_data(image, dropped)
        if not carrying:
            return None
        return (
            f"channel {'/'.join(carrying)} carries data and is discarded by "
            f"'{ext}' - use png, tga, tiff, webp or exr to keep it"
        )

    # Optional external DDS codec for block formats Pillow can't write (BC7, BC6H).
    # Registered via :meth:`register_dds_codec`; ``None`` until an extension installs one.
    _dds_codec = None

    # Optional KTX2/Basis encoder override. ``None`` = discover the built-in
    # ``toktx`` wrapper on demand — see :meth:`resolve_ktx2_encoder`.
    _ktx2_encoder = None

    bit_depth = {  # Get bit depth from mode.
        "1": 1,
        "L": 8,
        "P": 8,
        "I;16": 16,
        "I;16B": 16,
        "I;16L": 16,
        "I;16S": 16,
        "I;16BS": 16,
        "I;16LS": 16,
        "LA": 16,
        "PA": 16,
        "RGB": 24,
        "RGBA": 32,
        "CMYK": 32,
        "YCbCr": 24,
        "LAB": 24,
        "HSV": 24,
        "F": 32,
        "I": 32,
        "I;32": 32,
        "I;32B": 32,
        "I;32L": 32,
        "I;32S": 32,
        "I;32BS": 32,
        "I;32LS": 32,
    }

    #: Pillow's ``MAX_IMAGE_PIXELS`` is one process-wide value, and the map
    #: builders load images on threads: :meth:`_pixel_guard_lifted` keeps the
    #: cap each load holding it asked for, under this lock.
    _pixel_guard_lock = threading.Lock()
    _pixel_guard_caps: List[Optional[int]] = []
    _pixel_guard_saved: Optional[int] = None

    @classmethod
    @contextmanager
    def _pixel_guard_lifted(cls, cap: Optional[int] = None):
        """Raise Pillow's ``MAX_IMAGE_PIXELS`` to twice *cap* for the block
        (``None``: lift it), so it neither warns nor refuses below twice the
        cap. Holders on other threads, or nested, are kept: the guard sits at
        the loosest any holds, so every other ``Image.open`` in the process
        keeps that bound meanwhile, and the value the first one found comes
        back when the last leaves. A save, raise and restore per call let one
        thread restore the cap under another mid-load (a false refusal), and
        the last one out left its raised cap for good.
        """
        if not hasattr(Image, "MAX_IMAGE_PIXELS"):
            yield
            return
        with cls._pixel_guard_lock:
            if not cls._pixel_guard_caps:
                cls._pixel_guard_saved = Image.MAX_IMAGE_PIXELS
            cls._pixel_guard_caps.append(cap)
            cls._hold_pixel_guard()
        try:
            yield
        finally:
            with cls._pixel_guard_lock:
                cls._pixel_guard_caps.remove(cap)
                cls._hold_pixel_guard()

    @classmethod
    def _hold_pixel_guard(cls) -> None:
        """Set Pillow's guard for the holders (the lock held): twice the
        loosest cap, none while one asks for none, the saved value once none
        is left."""
        caps = cls._pixel_guard_caps
        if not caps:
            Image.MAX_IMAGE_PIXELS = cls._pixel_guard_saved
        elif None in caps:
            Image.MAX_IMAGE_PIXELS = None
        else:
            Image.MAX_IMAGE_PIXELS = 2 * max(caps)

    @classmethod
    @contextmanager
    def allow_large_images(cls):
        """Context manager to load very large images: Pillow's
        ``MAX_IMAGE_PIXELS`` guard is lifted inside it, for the whole process
        (so it neither warns nor refuses), and put back after, safely across
        threads (:meth:`_pixel_guard_lifted`).
        """
        with cls._pixel_guard_lifted():
            yield

    @classmethod
    def ensure_image(
        cls,
        input_image: Union[str, Image.Image],
        mode: str = None,
        *,
        max_pixels: Optional[int] = 268_435_456,
    ) -> Image.Image:
        """Ensures the input is a valid PIL Image. Supports optional mode conversion.

        Parameters:
            input_image (str | PIL.Image.Image): Image file path or loaded Image.
            mode (str, optional): Converts the image to the given mode (e.g., "L", "RGB").
            max_pixels (int | None, optional): Combined control for large-image behavior.
                - > 0: This load's own cap in place of Pillow's ``MAX_IMAGE_PIXELS``: an
                  image over twice it is refused (``DecompressionBombError``), as Pillow
                  refuses over twice its own, and nothing is warned below that.
                - 0, None or less: Pillow's own guard, as the process set it.

        Returns:
            PIL.Image.Image: Valid image object, optionally converted to `mode`.
        """
        if Image is None:
            raise ImportError(
                "Pillow (PIL) is not installed. Image operations are unavailable."
            )

        if isinstance(input_image, (str, os.PathLike)):
            input_image = str(input_image)
            try:
                if max_pixels is not None and max_pixels > 0:
                    # This call's own cap, checked here as Pillow checks its
                    # global one (refused over twice the cap), the global held
                    # above it: setting it per call raced the other threads'.
                    with cls._pixel_guard_lifted(max_pixels):
                        image = Image.open(input_image)
                        pixels = image.size[0] * image.size[1]
                        if pixels > 2 * max_pixels:
                            image.close()
                            raise Image.DecompressionBombError(
                                f"Image size ({pixels} pixels) exceeds limit of "
                                f"{2 * max_pixels} pixels, could be decompression "
                                "bomb DOS attack."
                            )
                        image.load()  # Force read the image (PIL is lazy)
                else:  # Pillow's own guard, as the process set it
                    image = Image.open(input_image)
                    image.load()
            except IOError as e:
                raise IOError(
                    f"Unable to load image from path '{input_image}'. Error: {e}"
                )
        elif isinstance(input_image, Image.Image):
            image = input_image
        else:
            raise TypeError(
                "Input must be a file path (str) or a PIL.Image.Image object."
            )

        return cls.convert_mode(image, mode) if mode else image

    @classmethod
    def convert_mode(cls, image: "Image.Image", mode: str) -> "Image.Image":
        """*image* converted to *mode*, a high-bit source SCALED into an 8-bit one.

        Pillow implements ``I;16`` / ``I`` -> ``L`` (and every 8-bit mode) as a
        CLIP at 255 and ``F`` -> ``L`` as a truncation, so a 16-bit map of
        30000 (46% gray) converted to 255 and a float one of 0.5 to 0. Here a
        16-bit, 32-bit integer or float grayscale source reaching an 8-bit
        mode is first reduced at its value (:meth:`convert_i_to_l`,
        :meth:`convert_f_to_l`); a conversion between high-bit modes, or from
        an 8-bit one, is Pillow's own. The one place a source is normalized
        to a mode: :meth:`ensure_image` with a *mode* goes through it.

        Parameters:
            image: The image.
            mode: The target mode.
        """
        if image.mode == mode:
            return image
        high = image.mode == "F" or image.mode == "I" or image.mode.startswith("I;")
        target_high = mode == "F" or mode == "I" or mode.startswith("I;")
        if not high or target_high:
            return image.convert(mode)
        reduced = (
            cls.convert_f_to_l(image) if image.mode == "F" else cls.convert_i_to_l(image)
        )
        return reduced if mode == "L" else reduced.convert(mode)

    @classmethod
    def enforce_mode(
        cls, image: Image.Image, target_mode: str, allow_compatible: bool = False
    ) -> Image.Image:
        """Converts image to target_mode. Strict by default.

        With allow_compatible=True, smaller "compatible" modes are preserved
        instead of being upcast (file-size efficiency):
            - Target RGB: keep P (Indexed) and L (Grayscale)
            - Target RGBA: keep P (Indexed)

        Strict (default) is recommended for textures consumed by DCCs / engines
        that read PNG palette-transparency as alpha (e.g. Maya's file node sets
        fileHasAlpha=True from PNG transparency info even when no pixel is
        actually transparent). Allowing palette mode for RGB targets leaks that
        signal into downstream FBX export and produces unexpected alphaMode=BLEND
        materials in glTF.

        Parameters:
            image (PIL.Image.Image): Input image.
            target_mode (str): Desired mode (RGB, RGBA, L).
            allow_compatible (bool): If True, keep smaller compatible modes
                (P, L) instead of upcasting. Default False (strict).

        Every conversion is :meth:`convert_mode`'s, so a 16-bit or float map
        reaching an 8-bit mode keeps its values (Pillow's own clips them white).

        Returns:
            PIL.Image.Image: The converted (or original) image.
        """
        if allow_compatible:
            kept = {"RGB": ("P", "L"), "RGBA": ("P",)}.get(target_mode, ())
            if image.mode in kept:
                return image
        return cls.convert_mode(image, target_mode)

    @staticmethod
    def assert_pathlike(obj: object, name: str = "argument") -> None:
        """Assert that the given object is a valid path-like object.

        Parameters:
            obj (object): The object to check.
            name (str): The name of the argument for error messages.

        Raises:
            TypeError: If obj is not str, bytes, or os.PathLike.
        """
        if not isinstance(obj, (str, bytes, os.PathLike)):
            raise TypeError(
                f"Expected {name} as str, bytes, or os.PathLike, got {type(obj).__name__}"
            )

    @staticmethod
    def validate_image_integrity(filepath: str) -> Tuple[bool, str]:
        """Cheaply check that an image file is complete and decodable.

        Targets the files that crash native texture loaders: empty or
        truncated downloads (a partially-synced cloud file, an interrupted
        export) and stubs whose declared dimensions far exceed the bytes
        actually present. Pure-Python and zero-dependency — it does not fully
        decode pixels, so a clean result is a strong but not absolute
        guarantee, and an unrecognized structure is treated as ok (never a
        false reject).

        Coverage:
            * Radiance HDR (``.hdr`` / ``.pic``) — parses the resolution line
              and walks the RLE/flat scanlines; reports truncation precisely.
            * OpenEXR (``.exr``) — verifies the magic number and a sane
              minimum size (catches empty stubs / wrong-format files).
            * Other formats — only checks the file exists and is non-empty.

        Returns:
            (ok, detail): ``ok`` is False only when the file is provably bad;
            ``detail`` is a short reason ("" when ok).
        """
        fp = os.path.expandvars(filepath)
        try:
            size = os.path.getsize(fp)
        except OSError:
            return False, "file not found"
        if size == 0:
            return False, "file is empty"

        ext = os.path.splitext(fp)[1].lower().lstrip(".")
        try:
            if ext in ("hdr", "pic"):
                return ImgUtils._validate_radiance_hdr(fp)
            if ext == "exr":
                return ImgUtils._validate_exr(fp, size)
        except Exception as e:  # validation must never raise on the caller
            return True, f"unvalidated ({e})"
        return True, ""

    @staticmethod
    def create_image(mode, size=(4096, 4096), color=None):
        """Create a new image.

        Parameters:
            mode (str): Image color mode. ex. 'I', 'L', 'RGBA'
            size (tuple): Size as x and y coordinates.
            color (int)(tuple): Color values.
                    'I' mode image color must be int or single-element tuple.
        Returns:
            (obj) image.
        """
        return Image.new(mode, size, color)

    @classmethod
    def register_dds_codec(cls, codec) -> None:
        """Register an external DDS codec for block formats Pillow can't write.

        Pillow handles :attr:`PIL_DDS_PIXEL_FORMATS` (DXT/BC5) natively; BC7/BC6H
        need an external tool (e.g. texconv/nvtt). An extension installs one here.

        Parameters:
            codec: ``callable(im: PIL.Image, name: str, compression: str) -> None``
                that writes *im* to *name* using the *compression* block format.
        """
        cls._dds_codec = codec

    @classmethod
    def register_ktx2_encoder(cls, encoder) -> None:
        """Register the KTX2/Basis encoder ``save_image`` uses for ``.ktx2``.

        The same seam shape as :meth:`register_dds_codec`, with one difference:
        pythontk ships a default implementation
        (:class:`~pythontk.img_utils.ktx2_encoder.Ktx2Encoder`, a ``toktx`` CLI
        wrapper) that is picked up automatically whenever the binary is
        discoverable — so registration is only for substituting another
        implementation (or a fake in tests).

        Parameters:
            encoder: Object exposing ``encode(source, output, codec=...,
                srgb=..., mipmaps=..., quality=...)`` — the
                ``Ktx2Encoder.encode`` contract. ``None`` restores built-in
                discovery.
        """
        cls._ktx2_encoder = encoder

    @classmethod
    def resolve_ktx2_encoder(
        cls,
        required: bool = False,
        auto_install: bool = False,
        prompt: Union[bool, Callable[[str], bool]] = True,
    ):
        """The registered KTX2 encoder, or the built-in ``toktx`` wrapper.

        Parameters:
            required: If True, raise ``FileNotFoundError`` (naming the install
                source and the registration seam) instead of returning None.
            auto_install: When no encoder is discoverable, offer the managed
                KTX-Software download (:meth:`Ktx2Encoder.resolve_toktx`) and
                bind the encoder to what it installs.
            prompt: Consent policy for that download -- ``True`` asks on the
                console, ``False`` needs none, a callable ``(question) -> bool``
                is asked instead (a panel passes its dialog). See
                :meth:`AppInstaller.consent`.

        Returns:
            The encoder, or None when unavailable and *required* is False.
        """
        if cls._ktx2_encoder is not None:
            return cls._ktx2_encoder
        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

        if Ktx2Encoder.available():
            return Ktx2Encoder()
        if auto_install:
            # The install path owns consent, fetch, and the fix-shaped error.
            # Bind the path it hands back rather than re-discovering, so a
            # just-written catalog entry cannot be missed.
            toktx = Ktx2Encoder.resolve_toktx(
                required=required, auto_install=True, prompt=prompt
            )
            if toktx:
                return Ktx2Encoder(toktx=toktx)
            if required:
                # The same backstop the non-auto_install branch below spells
                # out, and it was missing here: `resolve_toktx(required=True)`
                # is EXPECTED to raise, but relying on a delegate to always
                # raise is what turns `required=True` -- a promise of a usable
                # encoder or an exception -- into a silent None handed to a
                # caller who asked for a guarantee. It then fails much later,
                # inside the encode, with no mention of the missing tool.
                raise Ktx2Encoder.not_installed_error()
            return None
        if required:
            # `Ktx2Encoder.resolve_toktx(required=True)` is expected to raise
            # this same FileNotFoundError -- but relying on the delegate to
            # always raise falls through to `return None` (handing "no
            # encoder" to a caller who explicitly asked for a guaranteed one)
            # if `available()` says False while `resolve_toktx` unexpectedly
            # succeeds. Raise unconditionally instead, with the encoder's own
            # fix-shaped message.
            raise Ktx2Encoder.not_installed_error()
        return None

    @classmethod
    def ktx2_available(cls) -> bool:
        """True when ``.ktx2`` output is currently writable — the capability
        gate a UI checks before offering :attr:`DELIVERY_FORMATS`."""
        # A predicate never raises: a resolver that refuses (no binary, no
        # catalog) answers "not available", which is the question asked.
        try:
            return cls.resolve_ktx2_encoder() is not None
        except FileNotFoundError:
            return False

    @classmethod
    def settle_ktx2_encoder(
        cls,
        prompt: Union[bool, Callable[[str], bool]],
        refused: Callable[[str], Any],
        installed: Optional[Callable[[str], Any]] = None,
    ) -> bool:
        """Whether a KTX2 run may go ahead: :meth:`ensure_ktx2_encoder`, with
        its two outcomes delivered to the host rather than raised at it.

        The step every panel that offers KTX2 was writing for itself -- Maya's
        and Blender's Scene Exporters, the WebXR preview, the Map Converter --
        each with its own copy of the same try/except and its own drift in
        what it told the user.  Nothing here is host-specific: the host says
        how it asks (*prompt*), how it refuses (*refused*: the fix-shaped
        message naming the manual install, to a log or a dialog) and, when it
        cares, how it reports an install it just made (*installed*: the
        binary's path).

        Parameters:
            prompt: As :meth:`ensure_ktx2_encoder`'s -- a consent callable, or
                a bool answering for the user.
            refused: Receives the message when the encoder is not there and
                the install was declined or failed.
            installed: Receives the installed binary's path when the call
                installed it; ``None`` reports nothing.

        Returns:
            True when an encoder is available now.
        """
        try:
            path = cls.ensure_ktx2_encoder(prompt=prompt)
        except FileNotFoundError as error:
            refused(str(error))
            return False
        if path and installed is not None:
            installed(path)
        return True

    @classmethod
    def ensure_ktx2_encoder(
        cls, prompt: Union[bool, Callable[[str], bool]] = True
    ) -> Optional[str]:
        """Guarantee a KTX2 encoder, offering the managed install when none is found.

        The **panel-side** counterpart of :meth:`resolve_ktx2_encoder`: a user
        who picks KTX2 in a UI must be offered the install, never handed a URL
        and an abort. Every such panel was writing the same four steps — probe,
        announce, resolve with consent, then re-discover the binary to report
        it — and by the third copy (Maya's Scene Exporter, Blender's, the WebXR
        preview) the re-discovery had no owner. It lives here because it is a
        property of the ENCODER, not of any host: nothing in it is Maya-, Blender-
        or Qt-specific, and mayatk and blendertk cannot import each other.

        Parameters:
            prompt: Consent policy for the download -- ``True`` asks on the
                console, ``False`` needs none, a callable ``(question) -> bool``
                is asked instead (a panel passes its dialog). See
                :meth:`AppInstaller.consent`.

        Returns:
            The ``toktx`` path this call INSTALLED, or ``None`` when an encoder
            was already available. That distinction is the whole return value:
            a caller reports "installed <path>" only for the first, and both
            answers are one call rather than a flag the caller has to carry
            past its own try/except.

        Raises:
            FileNotFoundError: There is still no encoder -- declined, or the
                install failed. It is the fix-shaped error naming the manual
                install, so a caller can surface it verbatim.
        """
        if cls.ktx2_available():
            return None
        # `required=True` is what makes a decline raise rather than return
        # None -- the caller asked for a guaranteed encoder.
        encoder = cls.resolve_ktx2_encoder(
            required=True, auto_install=True, prompt=prompt
        )
        # The path off the encoder the resolver just BOUND, never a second
        # discovery pass: the install may have written a catalog entry a fresh
        # `resolve_toktx()` would miss, which is the same reason the resolver
        # binds rather than re-discovers.
        #
        # getattr: a CUSTOM encoder registered through `register_ktx2_encoder`
        # need not be a `Ktx2Encoder` and so need not name a binary. It cannot
        # reach here today -- one would have made `ktx2_available()` true above
        # -- so this is about not turning a future seam into an AttributeError
        # in the middle of a consent flow.
        return getattr(encoder, "toktx", None)

    @classmethod
    def save_image(
        cls,
        image: Union[str, Image.Image],
        name: str,
        mode: str = None,
        bit_depth: int = None,
        compression: str = None,
        quality: int = None,
        colorspace: str = None,
        uastc_rdo: float = None,
        uastc_rdo_dictionary: int = None,
        **kwargs,
    ):
        """Save an image to ``name``, dispatching on the file extension.

        Routing follows :attr:`image_formats`: most formats use Pillow; float
        formats (EXR, HDR) use OpenCV via :meth:`_save_via_cv2`; the
        :attr:`DELIVERY_FORMATS` (``.ktx2``) route to the external encoder via
        :meth:`_save_ktx2`. A recognized but read-only format raises
        ``ValueError``.

        Parameters:
            image (str | PIL.Image.Image): Image object or file path.
            name (str): Output path including filename and extension (e.g., "output.png").
            mode (str, optional): Converts the image to the specified mode before saving (e.g., "RGB", "L").
            bit_depth (int, optional): Target per-channel bit depth. 16 writes a
                16-bit PNG/TIFF (8-bit sources are promoted); other containers fall
                back to 8-bit with a warning. 32-bit float is the EXR/HDR path.
            compression (str, optional): GPU compression scheme. For ``.dds`` a
                block format (e.g. "DXT5", "BC7" — see
                :meth:`_save_dds_compressed`); for ``.ktx2`` a Basis codec
                ("UASTC" or "ETC1S" — see :meth:`_save_ktx2`). Ignored elsewhere.
            quality (int, optional): Lossy quality (1-100) for the
                :attr:`LOSSY_FORMATS` containers, and the ETC1S quality dial for
                ``.ktx2``. **None means lossless wherever the container offers
                it** — see :meth:`_apply_lossy_kwargs`. A value passed against a
                lossless container is reported and ignored.
            colorspace (str, optional): Transfer-function label for containers
                that carry one — currently ``.ktx2`` ("sRGB"/"linear"; None =
                sRGB). A label, not a conversion: the loader samples by it, so
                linear data maps must say so. Ignored by the PIL/cv2 paths.
            uastc_rdo (float, optional): ``.ktx2`` UASTC encodes only -- the RDO
                lambda (``Ktx2Encoder`` ``uastc_rdo``); None = off. Which maps
                should take it, and at what cap, is the caller's policy
                (``MapOptimizer.resolve_uastc_rdo``).
            uastc_rdo_dictionary (int, optional): The RDO dictionary size with
                *uastc_rdo*; None = toktx's own.
            **kwargs: Additional arguments forwarded to PIL.Image.save (e.g.,
                optimize=True, compress_level=9). Ignored for OpenCV-backed formats.

        Raises:
            ValueError: *name* names a format this class can read but not write.
            OSError: an EXR/HDR write failed (see :meth:`_save_via_cv2`), or a
                16-bit color TIFF write (:meth:`_save_high_bit_depth`).
        """
        im = cls.ensure_image(image, mode)  # Now allows optional mode conversion

        ext = os.path.splitext(name)[1].lstrip(".").lower()

        # KTX2/Basis routes to the external encoder before every PIL concern:
        # bit depth (Basis is 8-bit), lossy kwargs, and encoder buffers do not
        # apply, and the mode fixup happens against the staged PNG instead.
        if ext in cls.DELIVERY_FORMATS:
            cls._save_ktx2(
                im,
                name,
                compression,
                quality,
                colorspace,
                uastc_rdo=uastc_rdo,
                uastc_rdo_dictionary=uastc_rdo_dictionary,
            )
            return

        fmt = cls.image_formats.get(ext)

        if fmt is not None and not fmt.write:
            raise ValueError(
                f"Cannot save {name!r}: {ext!r} is a read-only format in ImgUtils."
            )

        # GPU block-compressed DDS (DXT/BC5 via Pillow; BC7/BC6H via registered codec).
        if ext == "dds" and compression:
            cls._save_dds_compressed(im, name, compression)
            return

        lost = cls.channel_loss_warning(im, ext)
        if lost:
            cls.logger.warning(f"{os.path.basename(name)}: {lost}.")

        # Route float formats (EXR, HDR) through OpenCV — Pillow cannot write them.
        # Their table rows only reshape bands (never reduce a high-bit source).
        if fmt is not None and fmt.backend == "cv2":
            effective = cls.effective_mode(im.mode, ext)
            stored = im if effective == im.mode else im.convert(effective)
            cls._save_via_cv2(stored, name)
            return

        # 16-bit precision for PIL container formats (PNG/TIFF). Returns False when
        # the container can't hold it → fall through to the 8-bit path.
        if (
            bit_depth
            and int(bit_depth) >= 16
            and cls._save_high_bit_depth(im, name, int(bit_depth))
        ):
            return

        # Widen to what the container can actually hold. Replaces the former
        # RGBA->RGB-for-JPEG special case, which covered only one of the four
        # modes JPEG rejects (P, LA and I;16 raised OSError instead).
        effective = cls.effective_mode(im.mode, ext)
        if effective != im.mode:
            if effective == "P" and im.mode in ("RGB", "L"):
                # ADAPTIVE, not Pillow's default 216-color WEB palette. This
                # fallback replaced "let GifImagePlugin quantize on the way
                # out", which used an adaptive palette -- a bare convert("P")
                # does not, and measured 49/255 max (19.4 mean) round-trip
                # error on a gradient against the writer's own 17/2.76. A
                # palettising container must not come out worse than the
                # plugin it took the job from.
                #
                # Gated on the source mode because ADAPTIVE routes through
                # ``quantize()``, which accepts only RGB and L and raises
                # ``ValueError: image has wrong mode`` on the LA / RGBA / I;16
                # entries this same table maps to P. Those keep the plain
                # convert, i.e. exactly their previous behavior -- the
                # measured regression is on the RGB path.
                im = im.convert(effective, palette=Image.Palette.ADAPTIVE)
            else:
                # Scaled, not clipped: a 16-bit or float map keeps its values
                # in an 8-bit container (JPEG, BMP, WebP, TGA).
                im = cls.convert_mode(im, effective)

        if ext == "webp":
            cls._assert_webp_dimensions(im, name)

        if ext in cls.LOSSY_FORMATS:
            kwargs = cls._apply_lossy_kwargs(ext, quality, kwargs)
        elif quality is not None:
            cls.logger.warning(
                f"'{ext}' is a lossless container; ignoring "
                f"quality={quality} for {name}."
            )

        with cls._sized_encoder_buffer(im, ext, kwargs):
            im.save(name, **kwargs)

    @classmethod
    def load_image(cls, filepath):
        """Load an image and return a PIL copy, dispatching on the file extension.

        Float formats (EXR, HDR) are read via OpenCV (:meth:`_load_via_cv2`) and
        returned as an 8-bit PIL image (lossy — preview-grade); all others use
        Pillow directly.

        Parameters:
            filepath (str): The full path to the image file.

        Returns:
            (PIL.Image.Image) A copy of the loaded image object.
        """
        cls.assert_pathlike(filepath, "filepath")

        ext = os.path.splitext(str(filepath))[1].lstrip(".").lower()
        fmt = cls.image_formats.get(ext)
        if fmt is not None and fmt.backend == "cv2":
            return cls._load_via_cv2(str(filepath))

        with Image.open(filepath) as im:
            return im.copy()

    @classmethod
    def holds_light(
        cls,
        source: Union[str, os.PathLike, "Image.Image", "np.ndarray"],
        values: Optional["np.ndarray"] = None,
        linear: Optional[bool] = None,
        who: str = "The picture",
    ) -> bool:
        """Whether a picture's values are light (linear, past 1 where it is
        brighter than white), not a screen's encoded ones, from 0 to 1.

        An EXR or HDR file's are light, all others a screen's, unless *linear*
        says which.

        Parameters:
            source: What :meth:`read_values` reads.
            values: What it read there, to be held to that.
            linear: What the caller knows of it.
            who: What an error calls the picture.

        Raises:
            ValueError: nobody said, and *values* are neither: floats past 1 or
                below 0 in what is no format of light.
        """
        if linear is not None:
            return bool(linear)
        if isinstance(source, (str, os.PathLike)):
            ext = os.path.splitext(os.fspath(source))[1].lstrip(".").lower()
            fmt = cls.image_formats.get(ext)
            if fmt is not None and fmt.backend == "cv2":
                return True
        if values is not None:
            color = values[..., : 3 if values.shape[2] >= 3 else 1]
            low, high = float(color.min()), float(color.max())
            if not np.isfinite(high - low):  # a pixel of no number says neither
                real = np.isfinite(color)
                low, high = (float(f(color, where=real, initial=0.0)) for f in (np.min, np.max))
            if high > 1.001 or low < -0.001:  # what rounding leaves
                over = f"past 1 ({high:.4g})" if high > 1.001 else f"below 0 ({low:.4g})"
                raise ValueError(
                    f"{who} goes {over}: say if it is light (linear=True, or an EXR or HDR "
                    "file) or a screen's values (linear=False)."
                )
        return False

    @staticmethod
    def same_shape(
        size: Tuple[int, int], other: Tuple[int, int], tolerance: float = 0.021
    ) -> bool:
        """Whether two ``(width, height)`` sizes are of one shape: their ratios
        are the same within *tolerance*. The default takes what rounding to
        whole pixels does to a side of 50 or more."""
        return abs(size[0] * other[1] / (size[1] * other[0]) - 1) < tolerance

    @classmethod
    def read_values(
        cls, source: Union[str, os.PathLike, "Image.Image", "np.ndarray"]
    ) -> "np.ndarray":
        """A picture as numbers to compare or compute with, at the depth it has.

        An integer reads as a part of its type's full scale (white is 1, for 8
        bits and 16; a signed or a wider type is what maths on one of those
        leaves, and is read as 8 bits up to 255, as 16 past it), a float as it
        is, so light (:meth:`holds_light`) may go past 1. The channels are those stored,
        alpha last; a palette's are the colors it shows. :meth:`load_image`
        gives a picture to show or edit, 8 bits where Pillow has no deeper mode.

        Parameters:
            source: A file, a Pillow image or an array (rows, columns, or rows,
                columns, channels).

        Returns:
            float32 ``(rows, columns, channels)``, 1 to 4 channels.

        Raises:
            FileNotFoundError: there is no such file.
            OSError: it is no picture that can be read.
            ImportError: it takes OpenCV, which is not installed: an EXR or HDR
                file, 16-bit color, a float TIFF of several channels.
            ValueError: an array of another shape.
        """
        return super().read_values(source)

    @classmethod
    def cv2_read(
        cls, path: Union[str, os.PathLike], flags: Optional[int] = None
    ) -> Optional["np.ndarray"]:
        """``cv2.imread`` that opens any path: the image at *path*, or ``None``.

        On Windows ``cv2.imread`` opens its file by a narrow (ANSI) path, so a
        path with any character outside ASCII -- a folder named ``Résumé ★``,
        even plain ``résumé`` -- read as ``None``, the same as a missing file.
        This reads the bytes with Python's own file IO and decodes them in
        memory (``cv2.imdecode``, under :meth:`cv2_temp`) -- what ``imread``
        does with them: the same flags, EXIF orientation and pixels.

        Parameters:
            path: The image file (str or path-like).
            flags: ``cv2.IMREAD_*`` flags; ``None`` is ``cv2.IMREAD_COLOR``,
                ``cv2.imread``'s own default. ``cv2.IMREAD_UNCHANGED |
                cv2.IMREAD_ANYDEPTH`` keeps an EXR's float data.

        Returns:
            The decoded array (BGR[A], as cv2 orders channels), or ``None``
            when *path* is missing, empty or does not decode -- as
            ``cv2.imread``.

        Raises:
            ImportError: cv2 (opencv-python) is not installed.
        """
        return super().cv2_read(path, flags)

    @staticmethod
    def encode_png(
        pixels: bytes,
        width: int,
        height: int,
        channels: int = 4,
        bit_depth: int = 8,
        compress_level: int = 6,
    ) -> bytes:
        """The bytes of a PNG file of raw *pixels*, made with the standard library
        alone: for an application's own Python, which need not carry Pillow, and
        for a 16-bit color image, which Pillow cannot write.

        :meth:`save_image` writes any other image. The same pixels give the same
        bytes on every run.

        Parameters:
            pixels: The samples, row by row from the top, a texel's channels
                together; 16-bit ones big-endian.
            width: Texels across.
            height: Texels down.
            channels: 1 gray, 2 gray and alpha, 3 RGB, 4 RGBA.
            bit_depth: 8 or 16, a channel.
            compress_level: 0 (none) to 9 (smallest).

        Returns:
            What to write to the file.

        Raises:
            ValueError: *pixels* do not fill the image, or no PNG holds such a one.

        Example:
            >>> red = ImgUtils.encode_png(bytes((255, 0, 0)) * 16, 4, 4, channels=3)
        """
        return _ImgCodecInternal.encode_png(
            pixels, width, height, channels, bit_depth, compress_level
        )

    @staticmethod
    def png_with_text(data: bytes, key: str, text: str) -> bytes:
        """The PNG file *data* with *text* under *key*, beside its pixels and every
        other chunk as they are: what an image viewer lists and a decoder ignores.
        The same text gives the same bytes on every run.

        Parameters:
            data: The bytes of the file. Those of any other format come back as
                they are.
            key: The text's name (a PNG keyword: 1 to 79 Latin-1 characters). One
                the file holds under it is replaced.
            text: The text, Latin-1.

        Returns:
            What to write to the file.
        """
        return _ImgCodecInternal.png_with_text(data, key, text)

    @classmethod
    def cv2_write(
        cls,
        path: Union[str, os.PathLike],
        image: "np.ndarray",
        params: Optional[Sequence[int]] = None,
    ) -> bool:
        """``cv2.imwrite`` that writes any path: ``True`` once *image* is at *path*.

        On Windows ``cv2.imwrite`` opens its file by a narrow (ANSI) path, so
        a path with any character outside ASCII wrote nothing and returned
        ``False``. This encodes in memory (``cv2.imencode``, under
        :meth:`cv2_temp`) by *path*'s extension and writes the bytes with
        Python's own file IO -- the bytes ``imwrite`` writes.

        Parameters:
            path: The file to write (str or path-like); its extension picks
                the format. Its folder must exist.
            image: The array to encode (BGR[A], as cv2 orders channels).
            params: ``cv2.IMWRITE_*`` key/value pairs, as ``cv2.imwrite``
                takes them.

        Returns:
            ``False`` when the encode or the write fails (a part-written file
            is removed) -- as ``cv2.imwrite``, which reports a failure by
            return, never by raise. Check it.

        Raises:
            ImportError: cv2 (opencv-python) is not installed.
            cv2.error: no encoder for *path*'s extension, or *image* is empty
                -- as ``cv2.imwrite``.
        """
        return super().cv2_write(path, image, params)

    @classmethod
    def cv2_temp(cls):
        """Spell the temp folder in ASCII for OpenCV, for the block.

        ``with ImgUtils.cv2_temp(): ok, data = cv2.imencode(".exr", image)``.
        OpenCV's EXR and Radiance HDR codecs cannot work in memory:
        ``cv2.imencode`` / ``cv2.imdecode`` stage the bytes through a scratch
        file in the temp folder, opened by a narrow (ANSI) path. Under a temp
        folder whose path is not ASCII -- a Windows user named Zoë -- every
        EXR encode and decode failed, and HDR too once the name held a
        character the code page lacks (``★``). ``TMP`` and ``TEMP`` name a
        folder of the ecosystem temp root (:meth:`TempArtifacts.root`) for the
        block, spelled in ASCII (its 8.3 form where the volume keeps short
        names), so what a crashed codec leaves is swept like any temp entry.
        Blocks open at once -- nested, or
        on other threads -- share the one swap, undone when the last ends.
        Anywhere else (not Windows, an ASCII temp folder, a volume without
        short names) it changes nothing.

        :meth:`cv2_read` and :meth:`cv2_write` enter it themselves; enter it
        around a direct ``cv2.imencode`` / ``cv2.imdecode`` of EXR or HDR.

        Returns:
            A context manager.
        """
        return super().cv2_temp()

    @classmethod
    def list_image_files(cls, directory, exts=None, full_paths=False):
        """Sorted image file names in a directory (non-recursive).

        Parameters:
            directory (str): Directory to scan.
            exts (str/tuple, optional): Dotted extension(s) to accept, any
                    case; a bare string is treated as a single extension.
                    Defaults to :attr:`IMAGE_EXTS` (plain photographic formats).
            full_paths (bool): Return joined ``directory/name`` paths instead
                    of bare file names.

        Returns:
            (list) Sorted file names, or joined paths when ``full_paths=True``.
        """
        if exts is None:
            exts = cls.IMAGE_EXTS
        else:
            # A bare string would tuple-ize into single characters and
            # silently match on them; names are compared lowercased.
            if isinstance(exts, str):
                exts = (exts,)
            exts = tuple(e.lower() for e in exts)
        names = sorted(f for f in os.listdir(directory) if f.lower().endswith(exts))
        if full_paths:
            return [os.path.join(directory, f) for f in names]
        return names

    @staticmethod
    def unique_dir_stems(dirs):
        """Unique, order-preserving output stems for a set of directories.

        The stem is the directory basename; when two directories share a
        basename (e.g. ``capA/images`` and ``capB/images``) the parent
        directory name is prepended (``capA_images``) — walking further up
        the path until every stem is unique, with a positional-index suffix
        as the final fallback (identical paths passed twice). Consumers that
        write one output directory per input directory key them by these
        stems so same-basename sources can't clobber each other.

        Parameters:
            dirs (Sequence[str]): Directory paths (need not exist).

        Returns:
            (list) One stem per input, in input order.
        """
        norm = [os.path.normpath(str(d)) for d in dirs]
        stems = [os.path.basename(p) or p for p in norm]
        parents = [os.path.dirname(p) for p in norm]
        while len(set(stems)) != len(stems):
            dupes = {s for s in stems if stems.count(s) > 1}
            changed = False
            for i, s in enumerate(stems):
                parent_name = os.path.basename(parents[i])
                if s in dupes and parent_name:
                    stems[i] = f"{parent_name}_{s}"
                    parents[i] = os.path.dirname(parents[i])
                    changed = True
            if not changed:  # path components exhausted (identical inputs)
                stems = [f"{s}_{i}" if s in dupes else s for i, s in enumerate(stems)]
                break
        return stems

    @classmethod
    def get_images(
        cls,
        directory,
        inc=None,
        exc="",
    ):
        """Get bitmap images from a given directory as PIL images.

        Parameters:
            directory (string) = A full path to a directory containing images with the given file_types.
            inc (str): The files to include.
                    supports using the '*' operator: startswith*, *endswith, *contains*
            exc (str): The files to exclude.
                    (exlude take precidence over include)
        Returns:
            (dict) {<full file path>:<image object>}
        """
        if inc is None:
            inc = [f"*.{ext}" for ext in cls.readable]

        cls.assert_pathlike(directory, "directory")

        images = {}
        for f in FileUtils.get_dir_contents(
            directory, "filepath", inc_files=inc, exc_files=exc
        ):
            im = cls.load_image(f)
            images[f] = im

        return images

    @staticmethod
    def get_image_size(image_path: str) -> Optional[Tuple[int, int]]:
        """``(width, height)`` of an image, read as cheaply as possible.

        Parses the JPEG/PNG/DDS/TGA/OpenEXR/Radiance HDR header with the
        **stdlib only** (no PIL/numpy/cv2), so it works in dependency-light
        interpreters such as Metashape's bundled Python; falls back to PIL for
        other formats when available. ``None`` if the size can't be determined.
        Use this (not :meth:`get_image_info`) when you need only the dimensions
        and can't assume PIL is installed.

        Reads the file, so on an online-only cloud placeholder it triggers the
        download -- gate on :meth:`FileUtils.is_cloud_placeholder` first when
        sizing many files a user merely browses.
        """
        size = ImgUtils._image_size_from_header(image_path)
        if size:
            return size
        if Image is not None:
            try:
                with Image.open(image_path) as im:
                    return int(im.size[0]), int(im.size[1])
            except Exception:
                pass
        return None

    @staticmethod
    def get_image_mode(image_path: str) -> Optional[str]:
        """The image's channel layout, read as cheaply as possible.

        PIL's mode name (``"RGBA"``, ``"RGB"``, ``"L"``, ``"I;16"``, ``"P"``)
        from a lazy ``Image.open`` -- the header only, no pixels decoded. The
        float formats PIL does not read answer from their own headers: OpenEXR
        from its channel list (``"RGBA;16F"`` half, ``";32F"`` float, ``"L"``
        for luminance, ``"6ch"`` for a layered render), Radiance HDR as
        ``"RGB;32F"``. :meth:`format_bit_depth` spells a PIL mode's depth.
        ``None`` when the file is missing or unreadable.

        The :meth:`get_image_size` twin, with its cost: it reads the file, so
        gate on :meth:`FileUtils.is_cloud_placeholder` before probing many
        files a user merely browses.
        """
        mode = ImgUtils._image_mode_from_header(image_path)
        if mode:
            return mode
        if Image is not None:
            try:
                with Image.open(image_path) as im:
                    return str(im.mode)
            except Exception:
                pass
        return None

    #: The fields :meth:`texture_facts` can read.
    TEXTURE_FACTS = ("bytes", "dimensions", "mode")

    #: ``{(normalized file, field): ((mtime_ns, byte size), value)}`` behind
    #: :meth:`texture_facts` -- a table refreshes often; a header is read once
    #: per file version.
    _facts_cache: Dict[tuple, tuple] = {}

    @classmethod
    def texture_facts(
        cls, path: str, fields: Sequence[str] = TEXTURE_FACTS
    ) -> Dict[str, Any]:
        """What a texture listing shows beside a path, each read only if asked.

        *path* may be a tile / frame token pattern (``rock.<UDIM>.png``):
        ``"bytes"`` sums every file of the set, ``"dimensions"`` and
        ``"mode"`` read the first one's header (:meth:`get_image_size`,
        :meth:`get_image_mode` -- never the pixels). A field not in *fields* is
        never read, so a column that is hidden costs nothing. An online-only
        cloud placeholder answers ``"bytes"`` (a stat downloads nothing) but
        not the header fields, which would download it. Cached per file
        version.

        Parameters:
            path: An absolute file or token pattern.
            fields: Any of :attr:`TEXTURE_FACTS`.

        Returns:
            ``{"tiles": n, "online_only": bool, <field>: value}`` -- ``bytes``
            an int, ``dimensions`` ``(w, h)``, ``mode`` a mode string, either
            of the last two ``None`` when unreadable. ``{}`` when nothing is on
            disk.
        """
        from pythontk.file_utils.tiled_path import TiledPath

        files = TiledPath.tiles(path)
        if not files:
            return {}
        first = files[0]
        online_only = FileUtils.is_cloud_placeholder(first)
        facts: Dict[str, Any] = {"tiles": len(files), "online_only": online_only}

        def cached(file, field, read):
            try:
                stat = os.stat(file)
            except OSError:
                return None
            version = (stat.st_mtime_ns, stat.st_size)
            key = (os.path.normcase(os.path.abspath(file)), field)
            hit = cls._facts_cache.get(key)
            if hit and hit[0] == version:
                return hit[1]
            value = read(file)
            cls._facts_cache[key] = (version, value)
            return value

        if "bytes" in fields:
            total = 0
            for file in files:
                try:
                    total += os.path.getsize(file)
                except OSError:
                    pass
            facts["bytes"] = total
        if "dimensions" in fields:
            facts["dimensions"] = (
                None if online_only else cached(first, "size", cls.get_image_size)
            )
        if "mode" in fields:
            facts["mode"] = (
                None if online_only else cached(first, "mode", cls.get_image_mode)
            )
        return facts

    #: Width:height of an equirectangular (latlong) environment map.
    LATLONG_ASPECT = 2.0

    #: ``{normalized path: ((mtime_ns, byte size), (w, h) | None)}`` behind
    #: :meth:`is_equirectangular` -- a file browser re-lists on every open, so a
    #: header is read once per file version.
    _latlong_size_cache: Dict[str, tuple] = {}

    @classmethod
    def is_equirectangular(
        cls, image_path: str, tolerance: float = 0.05
    ) -> Optional[bool]:
        """Whether *image_path* is shaped like a latlong environment map (2:1).

        The projection a dome light / world background maps by default, and the
        shape no baked lightmap or tiling texture has (those are square). Read
        from the header (:meth:`get_image_size`), cached per file version.

        Parameters:
            image_path: The image file.
            tolerance: Relative slack on :attr:`LATLONG_ASPECT` -- stitched
                panoramas land a few rows off (Maya's own ``skyDome.hdr`` is
                4096x2004, 2.044).

        Returns:
            ``None`` when the size is unknown: a missing or unrecognized file,
            or an online-only cloud placeholder, which is never read (the sync
            client would download the whole image). A caller deciding what to
            list should keep an unknown.
        """
        try:
            stat = os.stat(image_path)
        except OSError:
            return None
        if FileUtils.is_cloud_placeholder(image_path):
            return None  # not cached: it sizes normally once synced
        key = os.path.normcase(os.path.normpath(str(image_path)))
        version = (stat.st_mtime_ns, stat.st_size)
        cached = cls._latlong_size_cache.get(key)
        if cached is not None and cached[0] == version:
            size = cached[1]
        else:
            size = cls.get_image_size(image_path)
            cls._latlong_size_cache[key] = (version, size)
        if not size or not size[1]:  # a header may declare a zero height
            return None
        width, height = size
        return abs(width / height - cls.LATLONG_ASPECT) <= (
            cls.LATLONG_ASPECT * tolerance
        )

    @classmethod
    def is_environment_map(
        cls,
        image_path: str,
        *,
        latlong_only: bool = True,
        skip_lightmaps: bool = True,
    ) -> bool:
        """True if *image_path* can light a scene as a dome / world environment.

        What an HDR picker lists from a folder that also holds baked lightmaps
        and EXR textures (a Maya ``sourceimages``). Two tests, each switchable:

        * *skip_lightmaps* -- the file name carries the ``lightmap`` affix of the
          shared :class:`NamingConvention` (``_Lightmap`` unless a user changed
          it), seen through tile indices and light-group tails
          (``room_Lightmap_12``, ``desk_Lightmap.LIGHT_A_areaLight``).
        * *latlong_only* -- :meth:`is_equirectangular`. An unknown size passes:
          never a false reject.
        """
        if skip_lightmaps and NamingConvention.matches(
            os.path.splitext(os.path.basename(str(image_path)))[0], "lightmap"
        ):
            return False
        return not latlong_only or cls.is_equirectangular(image_path) is not False

    @classmethod
    def get_image_info(cls, file_paths: Union[str, List[str]]) -> List[Dict[str, Any]]:
        """Get information about image files.

        Parameters:
            file_paths (str or list): Path(s) to image files.

        Returns:
            list[dict]: List of dictionaries containing image info.
        """
        if isinstance(file_paths, str):
            file_paths = [file_paths]

        info_list = []
        for path in file_paths:
            if not path:
                continue

            if not os.path.exists(path):
                cls.logger.warning(f"Image path not found: {path}")
                continue

            try:
                size_bytes = os.path.getsize(path)

                with cls.allow_large_images():
                    img = cls.ensure_image(path)
                    width, height = img.size
                    mode = img.mode
                    img_format = img.format

                info = {
                    "path": path,
                    "name": os.path.basename(path),
                    "size": size_bytes,
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "format": img_format,
                }
                info_list.append(info)
            except Exception as e:  # noqa: BLE001 -- one unreadable file, not the report
                cls.logger.warning(f"Image not read, so not reported: {path}: {e}")

        return info_list

    @classmethod
    def resize_image(
        cls, image, x, y, normal_map: bool = False, alpha_is_transparency: bool = False
    ):
        """Returns a resized copy of an image. It doesn't modify the original.

        Parameters:
            image (str/obj): An image or path to an image.
            x (int): Size in the x coordinate.
            y (int): Size in the y coordinate.
            normal_map (bool): Resample as a tangent-space normal map: in
                float, renormalized to unit length, then encoded to 8 bits. A
                plain 8-bit Lanczos clips its overshoot at hard edges, which
                bends those normals -- measured on a production 4K atlas
                halved, 0.07% of texels off by more than 3 degrees (worst
                56); renormalized, every texel stays within 0.4 degrees. Only
                an 8-bit RGB/RGBA map whose texels are outward unit vectors
                takes this path (alpha resamples as usual); anything else,
                a two-channel XY map or a mislabeled color map included,
                resizes plainly.
            alpha_is_transparency (bool): The alpha is coverage (a cutout's, a
                blended surface's), not data. The color under each hole
                (alpha 0) is never seen, but a filter reads it: resampled
                straight, the black under a cutout's holes darkens its edge.
                It is filled from the nearest visible texel first (alpha
                dilation, :meth:`fill_empty_texels`), so the edge keeps its
                color. Off, every band resamples straight, its color as
                found, as a data alpha (a packed smoothness, a mask) needs.
                ``MapRegistry.alpha_is_transparency`` says which a map type is.

        Returns:
            (obj) new image of the given size.
        """
        im = cls.ensure_image(image)
        if normal_map:
            resized = cls._resize_normal_map(im, (x, y))
            if resized is not None:
                return resized
        return cls._resize_straight(im, (x, y), alpha_is_transparency)

    @classmethod
    def _resize_straight(
        cls, im: "Image.Image", size, alpha_is_transparency: bool = False
    ) -> "Image.Image":
        """*im* resized with Lanczos, alpha kept straight. Pillow premultiplies
        RGBA and LA on every non-nearest resample, so a texel whose alpha is
        data (a packed smoothness, a mask) came back with its color scaled by
        it, and one of alpha 0 black; each band resized on its own keeps it,
        as texture tools resample straight alpha by default. With
        *alpha_is_transparency* the color under each hole is first filled
        from the nearest visible texel (:meth:`resize_image` says why)."""
        if im.mode not in ("RGBA", "LA"):
            return im.resize(size, Image.Resampling.LANCZOS)
        bands = list(im.split())
        if alpha_is_transparency:
            visible = np.asarray(bands[-1]) > 0
            if visible.any() and not visible.all():
                color = np.stack([np.asarray(band) for band in bands[:-1]], axis=-1)
                filled = cls.fill_empty_texels(color, mask=visible)
                bands[:-1] = [
                    Image.fromarray(np.ascontiguousarray(filled[..., i]))
                    for i in range(filled.shape[-1])
                ]
        return Image.merge(
            im.mode, [band.resize(size, Image.Resampling.LANCZOS) for band in bands]
        )

    @staticmethod
    def fit_within(size: Tuple[int, int], max_edge: Optional[int]) -> Tuple[int, int]:
        """*size* with its longest edge capped at *max_edge*, the other derived
        from the aspect (rounded, at least 1): the size a texture ceiling
        resizes to. *size* itself when it already fits, or when *max_edge* is
        ``0`` or ``None`` (no ceiling).

        Example:
            >>> ImgUtils.fit_within((4096, 1024), 1024)
            (1024, 256)
        """
        width, height = size
        if not max_edge or max(width, height) <= max_edge:
            return width, height
        scale = max_edge / float(max(width, height))
        return max(1, round(width * scale)), max(1, round(height * scale))

    @classmethod
    def ensure_pot(
        cls,
        image: Union[str, Image.Image],
        normal_map: bool = False,
        alpha_is_transparency: bool = False,
    ) -> Image.Image:
        """Resizes an image to the nearest Power of Two dimensions.

        Parameters:
            image (str/PIL.Image.Image): The input image.
            normal_map (bool): Resample as a normal map, renormalized
                (:meth:`resize_image`).
            alpha_is_transparency (bool): The alpha is a cutout's coverage:
                the color under its holes is filled first (:meth:`resize_image`).

        Returns:
            PIL.Image.Image: The resized image.
        """
        im = cls.ensure_image(image)
        width, height = im.size

        if width <= 0 or height <= 0:
            return im

        new_width = 2 ** round(math.log2(width))
        new_height = 2 ** round(math.log2(height))

        if (width, height) == (new_width, new_height):
            return im

        cls.logger.result(
            f"Resizing to POT: {width}x{height} -> {new_width}x{new_height}"
        )
        return cls.resize_image(
            im, new_width, new_height, normal_map, alpha_is_transparency
        )

    @classmethod
    def format_bit_depth(cls, mode_or_image) -> str:
        """Format bit depth as e.g. '24bit (8x3)' — total bits with (per-channel x channels) breakdown."""
        mode = mode_or_image.mode if hasattr(mode_or_image, "mode") else mode_or_image
        total = cls.bit_depth.get(mode, 8)
        try:
            channels = Image.getmodebands(mode) if Image else 1
        except (KeyError, ValueError):
            channels = 1
        bpc = total // channels if channels else total
        return f"{total}bit ({bpc}x{channels})"

    @classmethod
    def set_bit_depth(cls, image, map_type: str, allow_palette: bool = False) -> object:
        """Sets the bit depth and image mode of an image according to the map type.

        Parameters:
            image (PIL.Image.Image): The input image.
            map_type (str): The type of the map to determine the mode and bit depth.
            allow_palette (bool): If True, palette (P) and grayscale (L) inputs
                may be preserved when the target mode is RGB/RGBA, trading
                fidelity for smaller file size. Default False (strict) — palette
                images get fully upcast, dropping any palette-transparency info
                that would otherwise be read as alpha by Maya / FBX exporters.

        Returns:
            PIL.Image.Image: The image with the specified or recommended bit depth and mode.
        """
        # Determine the target mode based on map type. The map-type -> mode
        # table is the texture engine's taxonomy (not a general image rule),
        # so it is read from MapRegistry through a deferred import: the engine
        # imports ImgUtils at module load, and a generic ImgUtils consumer
        # should not pay for the map cluster. MapRegistry is a singleton, so
        # the lookup is cheap.
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry

        map_modes = MapRegistry().get_map_modes()
        if map_type in map_modes:
            target_mode = map_modes[map_type]
            image = cls.enforce_mode(image, target_mode, allow_compatible=allow_palette)

        # If the image is already in a standard mode, don't mess with it based on bit depth
        if image.mode in ("RGB", "RGBA", "L", "LA", "1", "P"):
            return image

        # Adjust bit depth. Map the source's total bit depth to a standard,
        # widely-convertible mode. The previous {v: k for k, v in bit_depth}
        # inversion was order-dependent and kept only the LAST mode per bit
        # count (16->'PA', 24->'HSV', 32->'I;32LS'), so exotic inputs such as
        # 'LA'/'F'/'YCbCr' converted to nonsensical targets — raising
        # ValueError ('F'->'I;32LS') or silently corrupting pixels
        # ('YCbCr'->'HSV'). A fixed canonical map avoids that.
        # A mode with alpha keeps it: PA and La are a band and its alpha, not
        # one 16-bit band.
        canonical = {1: "1", 8: "L", 16: "I;16", 24: "RGB", 32: "RGBA"}
        depth = cls.bit_depth.get(image.mode, 8)
        target = {"PA": "RGBA", "La": "LA"}.get(image.mode) or canonical.get(
            depth, "RGB"
        )

        if image.mode != target:
            try:
                # Scaled, not clipped: a float or 32-bit map keeps its values.
                image = cls.convert_mode(image, target)
            except (ValueError, OSError):
                # Not every source mode converts to every canonical target on
                # every PIL build (notably 16-bit -> 'I;16'); fall back to a
                # universally-supported color mode — never re-running the exact
                # conversion that just failed (depth>=32's target IS 'RGBA',
                # which made this fallback dead and let the error escape; the
                # same held for 24-bit's 'RGB' target).
                fallback = "RGB" if target != "RGB" else "RGBA"
                image = cls.convert_mode(image, fallback)

        return image

    @classmethod
    def invert_grayscale_image(cls, image: Union[str, Image.Image]) -> Image.Image:
        """Inverts a grayscale image. This method ensures the input is a grayscale image before inverting.

        Parameters:
            image (str/PIL.Image.Image): An image or path to an image to invert.

        Returns:
            PIL.Image.Image: The inverted grayscale image.
        """
        image = cls.ensure_image(image, "L")
        return ImageOps.invert(image)

    @classmethod
    def invert_channels(cls, image, channels="RGBA"):
        """Invert specified channels in an image.

        Parameters:
            image (str/PIL.Image.Image): An image or path to an image.
            channels (str): Specify which channels to invert, e.g., 'R', 'G', 'B', 'A' for red, green, blue, and alpha channels respectively. Case insensitive.

        Returns:
            PIL.Image.Image: The image with specified channels inverted.
        """
        return super().invert_channels(image, channels)

    @classmethod
    def swizzle_channels(cls, image, mapping):
        """Reorder, duplicate, or constant-fill an image's channels.

        A general channel-remap primitive: each destination channel pulls from
        a chosen source channel (or a constant), so it covers swaps (R↔B),
        broadcasts (red → grayscale), and alpha fills. Pairs with
        :meth:`invert_channels` for full per-channel control.

        Parameters:
            image (str/PIL.Image.Image): An image or path to an image.
            mapping (str/dict): The channel remap.
                - **str**: destination channels in ``RGBA`` order, each
                  character naming the *source* to pull into that slot — e.g.
                  ``"BGRA"`` swaps red and blue, ``"RRR"`` broadcasts red. The
                  length (1-4) sets the number of output channels
                  (1→``L``, 2→``LA``, 3→``RGB``, 4→``RGBA``).
                - **dict** ``{dest: source}``: only the listed destinations are
                  remapped; the rest keep their original channel. Output is
                  ``RGB``, gaining an ``A`` channel when the input already has
                  one *or* the mapping names an ``A`` destination — so a dict
                  can add alpha to an RGB image (a grayscale input is promoted
                  to ``RGB``).
                Sources are case-insensitive ``R``/``G``/``B``/``A`` or the
                constants ``"0"`` (black) / ``"1"`` (white). A source the input
                lacks (e.g. ``A`` on an RGB image) resolves to white.

        Returns:
            PIL.Image.Image: The remapped image.
        """
        return super().swizzle_channels(image, mapping)

    @classmethod
    @CoreUtils.listify(threading=True)
    def create_mask(
        cls, image, mask, background=(0, 0, 0, 255), foreground=(255, 255, 255, 255)
    ) -> Union[Image.Image, List[Image.Image]]:
        """Create mask(s) from the given image(s): each pixel of the mask color
        goes to *background*, every other pixel to *foreground*.

        Parameters:
            image (str/obj/list): Image(s) or path(s) to an image.
            mask (tuple/str/obj): The color to isolate, (RGB) or (RGBA); or an
                image or path to one, whose background color (its uniform
                corners, :meth:`get_background`) is used.
            background (tuple): Mask background color. (RGB) or (RGBA)
            foreground (tuple): Mask foreground color. (RGB) or (RGBA)

        Returns:
            (obj/list) 'L' mode image(s): a list when *image* is a list.
        """
        if not isinstance(mask, (tuple, list, set)):
            mask = cls.get_background(mask)

        im = cls.ensure_image(image)
        im = im.convert("RGBA")
        data = np.array(im)  # shape (height, width, 4) — rows first.

        r1, g1, b1, a1 = mask if len(mask) == 4 else tuple(mask) + (None,)

        r, g, b, a = data[:, :, 0], data[:, :, 1], data[:, :, 2], data[:, :, 3]

        matched = (
            ((r == r1) & (g == g1) & (b == b1) & (a == a1))
            if len(mask) == 4
            else ((r == r1) & (g == g1) & (b == b1))
        )

        # The data is RGBA: an RGB color is opaque.
        data[~matched] = tuple(foreground)[:4] + (255,) * (4 - len(foreground))
        data[matched] = tuple(background)[:4] + (255,) * (4 - len(background))

        return Image.fromarray(data).convert("L")

    @classmethod
    def fill_masked_area(cls, image, color, mask):
        """
        Parameters:
            image (str/obj): An image or path to an image.
            color (list): RGB or RGBA color values.
            mask () =

        Returns:
            (obj) image.
        """
        im = cls.ensure_image(image)
        mode = im.mode
        im = im.convert("RGBA")

        background = cls.create_image(mode=im.mode, size=im.size, color=color)

        return Image.composite(im, background, mask).convert(mode)

    @classmethod
    def get_background(cls, image, mode=None, average=False):
        """Sample the pixel values of each corner of an image and if they are uniform, return the result.

        Parameters:
            image (str/obj): An image or path to an image.
            mode (str): The returned image color mode. ex. 'RGBA'
                    If None is given, the original mode will be returned.
            average (bool): Average the sampled pixel values.

        Returns:
            (int)(tuple) dependant on mode. ex. 32767 for mode 'I' or (211, 211, 211, 255) for 'RGBA'
        """
        im = cls.ensure_image(image)

        if mode and not im.mode == mode:
            im = im.convert(mode)

        width, height = im.size

        tl = im.getpixel((0, 0))  # get the pixel value at top left coordinate.
        tr = im.getpixel((width - 1, 0))  #             ""   top right coordinate.
        br = im.getpixel((0, height - 1))  #            ""   bottom right coordinate.
        bl = im.getpixel((width - 1, height - 1))  #        ""   bottom left coordinate.

        if len(set([tl, tr, br, bl])) == 1:  # list of pixel values are all identical.
            return tl

        elif average:
            return tuple(int(np.mean(i)) for i in zip(*[tl, tr, br, bl]))

        else:
            return None  # non-uniform background.

    @classmethod
    def replace_color(
        cls, image, from_color=(0, 0, 0, 0), to_color=(0, 0, 0, 0), mode=None
    ):
        """
        Parameters:
            image (str/obj): An image or path to an image.
            from_color (tuple): The starting color. (RGB) or (RGBA)
            to_color (tuple): The ending color. (RGB) or (RGBA)
            mode (str): The image is converted to rgba for the operation specify the returned image mode.
                The original image mode will be returned if None is given. ex. 'RGBA' to return in rgba format.
        Returns:
            (obj) image.
        """
        im = cls.ensure_image(image)
        if mode is None:
            if len(to_color) == 4:
                mode = "RGBA"
            elif len(to_color) == 3:
                mode = "RGB"
            else:
                mode = im.mode
        im = im.convert("RGBA")
        data = np.array(im)

        r1, g1, b1, a1 = from_color if len(from_color) == 4 else from_color + (None,)

        r, g, b, a = data[:, :, 0], data[:, :, 1], data[:, :, 2], data[:, :, 3]

        mask = (
            ((r == r1) & (g == g1) & (b == b1) & (a == a1))
            if len(from_color) == 4
            else ((r == r1) & (g == g1) & (b == b1))
        )
        data[:, :, :4][mask] = to_color if len(to_color) == 4 else to_color + (255,)

        return Image.fromarray(data).convert(mode)

    #: How many pixels :meth:`swap_hues` and :meth:`swap_colors` work on at a time (a stripe of whole rows), so
    #: their working memory is a stripe's, whatever the map's size.
    SWAP_STRIPE_PIXELS = 1 << 18

    @classmethod
    def _swap_stripes(cls, rows: int, columns: int):
        """``(top, bottom)`` of each stripe of whole rows of a *rows* x *columns* map (:attr:`SWAP_STRIPE_PIXELS`),
        with a cancel checkpoint before each (an ambient ``CancelScope``)."""
        from pythontk.core_utils.cancel_scope import CancelScope

        step = max(1, int(cls.SWAP_STRIPE_PIXELS) // max(1, columns))
        for top in range(0, rows, step):
            CancelScope.check()
            yield top, min(rows, top + step)

    @classmethod
    def swap_hues(
        cls,
        image,
        swaps: Sequence[Optional[Dict[str, float]]],
        min_saturation: float = 0.15,
        softness: float = 8.0,
        progress: Optional[Callable[[int, int], Any]] = None,
        mask: Optional["np.ndarray"] = None,
    ) -> "Image.Image":
        """A color variant of a texture: each pixel whose hue lies in a band takes a new hue, its texture kept.

        A swap, not a tint: each pixel's saturation and value are its own, scaled, so the wear, grain and shading
        of a painted part survive the change (a green handle turned orange keeps every scratch). Pixels less
        saturated than *min_saturation* (grays, whites, blacks: metal, a label's white) are left as they are, and a
        band's edge blends over *softness* degrees, so no outline shows where it ends. Every band reads the
        original pixels, so one swap's result is never another's input (red to green beside green to orange).
        :meth:`replace_color` swaps one flat color for another; this moves a band of hues and keeps the texture.

        The map is worked a stripe of rows at a time (:attr:`SWAP_STRIPE_PIXELS`), so a large one costs a stripe's
        memory, and each stripe is a cancel checkpoint.

        Parameters:
            image (str/obj): An image or path to an image, 8 bits a channel (its alpha is kept).
            swaps (list): The bands, each ``{"hue": 124, "to": 26, "width": 25, "saturation": 1.0, "value": 1.0}``:
                the band's center and its new hue in degrees, its half-width in degrees (default 30), and the
                scales on a pixel's own saturation and value (default 1.0: kept), each result clamped to 1. A
                ``None`` is a band that moves nothing (:meth:`swap_colors` gives one for a From with no hue).
            min_saturation (float): Pixels below this saturation (0-1) are left as they are.
            softness (float): Degrees over which a band's edge, and the saturation floor (as a share of a
                degree's 1/100), blend into the unchanged pixel.
            progress (callable): Called ``progress(rows_done, rows)`` after each stripe; an answer of ``False``
                stops the swap, as a progress bar's update does.
            mask (np.ndarray): The part of the map the swap is limited to: an array of the image's height and
                width, each pixel's share of the swap in 0-1 (a bool array: in or out; :meth:`uv_region_mask`
                gives a mesh's). ``None``: the whole map.

        Returns:
            (PIL.Image.Image) the variant, in the image's own mode. An image with no color channels (a gray, a
            16-bit gray, a mask) has no hue and comes back as it is, a copy; a palette image comes back RGB (RGBA
            where it has transparency), since its recolored pixels need no palette.

        Raises:
            OperationCancelled: *progress* answered ``False``, or the ambient ``CancelScope`` was canceled.
            ValueError: *mask* is not the image's height and width.
        """
        from pythontk.core_utils.cancel_scope import OperationCancelled

        im = cls.ensure_image(image)
        columns, rows = im.size
        region = cls._swap_region(mask, rows, columns)
        mode = im.mode
        if mode == "P":
            mode = "RGBA" if "transparency" in im.info else "RGB"
        elif len(im.getbands()) < 3:
            return im.copy()  # no color channels: no hue to swap, and nothing to lose in an 8-bit round trip
        source = np.asarray(im.convert("RGBA"))
        out = source.copy()
        bands = [swap for swap in swaps if swap]
        for top, bottom in cls._swap_stripes(rows, columns):
            rgb = source[top:bottom, :, :3].astype(np.float64) / 255.0
            hue, saturation, high = cls._hsv_arrays(rgb)
            colored = cls._swap_colored(saturation, min_saturation, softness)
            share = cls._swap_share(region, top, bottom)
            stripe = rgb.copy()
            for swap in bands:
                weight = cls._band_weight(hue, colored, swap, softness, share)
                if not weight.any():
                    continue
                new_s = np.clip(saturation * float(swap.get("saturation", 1.0)), 0.0, 1.0)
                new_v = np.clip(high * float(swap.get("value", 1.0)), 0.0, 1.0)
                swapped = cls._hsv_to_rgb(float(swap["to"]) % 360.0, new_s, new_v)
                stripe = stripe * (1.0 - weight[..., None]) + swapped * weight[..., None]
            out[top:bottom, :, :3] = np.round(stripe * 255.0).astype(np.uint8)
            if progress is not None and progress(bottom, rows) is False:
                raise OperationCancelled("Color swap canceled")

        result = Image.fromarray(out, "RGBA")
        return result if mode == "RGBA" else result.convert(mode)

    @staticmethod
    def _swap_region(mask, rows: int, columns: int):
        """*mask* as the array a swap of a *rows* x *columns* map is limited to (``None``: the whole map)."""
        if mask is None:
            return None
        region = np.asarray(mask)
        if region.shape != (rows, columns):
            raise ValueError(f"A mask of {region.shape} can't limit a map of {(rows, columns)} (height, width).")
        return region

    @staticmethod
    def _swap_share(region, top: int, bottom: int):
        """Each pixel's share of a swap (0-1) in a stripe's rows of *region*; ``None`` with no region."""
        return None if region is None else np.clip(region[top:bottom].astype(np.float64), 0.0, 1.0)

    @staticmethod
    def _swap_colored(saturation, min_saturation: float, softness: float):
        """Saturated enough to carry a hue: from none at the floor to all a softness share above it."""
        return np.clip((saturation - min_saturation) / max(softness / 100.0, 1e-6), 0.0, 1.0)

    @staticmethod
    def _band_weight(hue, colored, swap: Dict[str, float], softness: float, share=None):
        """How much of band *swap* each pixel of a stripe takes (0-1): all of it inside the band, none a
        *softness* past its edge, scaled by how *colored* the pixel is and by its *share* of a region."""
        width = float(swap.get("width", 30.0))
        off = np.abs((hue - float(swap["hue"]) + 180.0) % 360.0 - 180.0)
        weight = np.clip((width + softness - off) / max(softness, 1e-6), 0.0, 1.0) * colored
        return weight if share is None else weight * share

    @classmethod
    def swap_weights(
        cls,
        image,
        swaps: Sequence[Optional[Dict[str, float]]],
        min_saturation: float = 0.15,
        softness: float = 8.0,
        mask: Optional["np.ndarray"] = None,
    ) -> "np.ndarray":
        """Which pixels each band takes, and how much: the selection :meth:`swap_hues` moves, as its own result.

        A selection made on a color map holds for every map of its set (they share one UV layout), so another
        map's pixels can be changed where this one's were picked.

        Parameters:
            image (str/obj): An image or path to an image.
            swaps (list): The bands, as :meth:`swap_hues` takes them (only ``hue`` and ``width`` are read).
            min_saturation / softness / mask: As :meth:`swap_hues`.

        Returns:
            (np.ndarray) ``(len(swaps), height, width)`` float32: each pixel's weight in each band, 1 where the
            band takes it whole, 0 where it leaves it. All 0 for a ``None`` band and for an image with no color.

        Raises:
            OperationCancelled: The ambient ``CancelScope`` was canceled.
            ValueError: *mask* is not the image's height and width.
        """
        im = cls.ensure_image(image)
        columns, rows = im.size
        weights = np.zeros((len(swaps), rows, columns), dtype=np.float32)
        region = cls._swap_region(mask, rows, columns)
        if len(im.getbands()) < 3 and im.mode != "P":
            return weights
        rgb = np.asarray(im.convert("RGB"))
        for top, bottom in cls._swap_stripes(rows, columns):
            hue, saturation, _high = cls._hsv_arrays(rgb[top:bottom].astype(np.float64) / 255.0)
            colored = cls._swap_colored(saturation, min_saturation, softness)
            share = cls._swap_share(region, top, bottom)
            for index, swap in enumerate(swaps):
                if swap:
                    weights[index, top:bottom] = cls._band_weight(hue, colored, swap, softness, share)
        return weights

    @classmethod
    def swap_bands(
        cls,
        image,
        swaps: Sequence[Dict[str, Any]],
        min_saturation: float = 0.15,
        mask: Optional["np.ndarray"] = None,
    ) -> List[Optional[Dict[str, float]]]:
        """Color pairs measured on *image* as :meth:`swap_hues` bands: each ``{"from": color, "to": color,
        "width": 30}`` becomes the band that moves the pixels whose hue is near *from*'s so that their average
        lands on *to*.

        It measures what those pixels are on average (their mean saturation and value within the band) and gives
        the scales that take that average to *to*'s. Colors are ``"#RRGGBB"``, ``(r, g, b)`` in 0-255, or a
        ``Color``. A *from* less saturated than *min_saturation* (a gray, a white, a black) has no hue of its own,
        so its pair moves nothing.

        Measure once and apply at any size: the bands of a preview write the full map exactly as shown
        (``swap_hues(full, swap_bands(preview, swaps))``).

        Parameters:
            image (str/obj): An image or path to an image.
            swaps (list): The pairs; *width* is the band's half-width in degrees (default 30).
            min_saturation (float): Pixels below this saturation (0-1) are not measured, as :meth:`swap_hues`
                leaves them.
            mask (np.ndarray): The part of *image* measured, as :meth:`swap_hues` takes it (at this image's
                size): a swap limited to a region lands that region's average on *to*, not the whole map's.

        Returns:
            (list) One entry a pair: its band (scales of 1 where it finds no pixel), or ``None`` for a pair that
            moves nothing (a *from* with no hue).

        Raises:
            OperationCancelled: The ambient ``CancelScope`` was canceled.
            ValueError: *mask* is not the image's height and width.
        """
        from pythontk.core_utils.color import Color

        def color(value) -> Color:
            if isinstance(value, Color):
                return value
            if isinstance(value, str):
                return Color.from_hex(value)
            return Color(*[int(round(c)) for c in list(value)[:3]])

        im = cls.ensure_image(image)
        pairs = [(color(swap["from"]).hsv, color(swap["to"]).hsv, float(swap.get("width", 30.0))) for swap in swaps]
        # What each band's pixels are in sum (saturation, value, count), a stripe at a time.
        sums = np.zeros((len(pairs), 3))
        region = cls._swap_region(mask, im.height, im.width)
        if len(im.getbands()) >= 3 or im.mode == "P":
            rgb = np.asarray(im.convert("RGB"))
            for top, bottom in cls._swap_stripes(*rgb.shape[:2]):
                hue, saturation, high = cls._hsv_arrays(rgb[top:bottom].astype(np.float64) / 255.0)
                share = cls._swap_share(region, top, bottom)
                for index, ((from_h, from_s, _v), _to, width) in enumerate(pairs):
                    if from_s < min_saturation:
                        continue
                    near = (np.abs((hue - from_h * 360.0 + 180.0) % 360.0 - 180.0) <= width) & (
                        saturation >= min_saturation
                    )
                    if share is None:
                        sums[index] += (saturation[near].sum(), high[near].sum(), np.count_nonzero(near))
                    else:  # each pixel counts by its share of the region
                        part = np.where(near, share, 0.0)
                        sums[index] += ((saturation * part).sum(), (high * part).sum(), part.sum())

        bands: List[Optional[Dict[str, float]]] = []
        for ((from_h, from_s, _v), (to_h, to_s, to_v), width), (sum_s, sum_v, count) in zip(pairs, sums):
            if from_s < min_saturation:
                bands.append(None)  # a gray has no hue: read as hue 0 it would move every red on the map
                continue
            mean_s, mean_v = (sum_s / count, sum_v / count) if count else (to_s, to_v)
            bands.append({
                "hue": from_h * 360.0,
                "to": to_h * 360.0,
                "width": width,
                "saturation": to_s / mean_s if mean_s > 0 else 1.0,
                "value": to_v / mean_v if mean_v > 0 else 1.0,
            })
        return bands

    @classmethod
    def swap_colors(
        cls,
        image,
        swaps: Sequence[Dict[str, Any]],
        min_saturation: float = 0.15,
        softness: float = 8.0,
        progress: Optional[Callable[[int, int], Any]] = None,
        mask: Optional["np.ndarray"] = None,
    ) -> Tuple["Image.Image", List[Optional[Dict[str, float]]]]:
        """:meth:`swap_hues` by color: each ``{"from": color, "to": color, "width": 30}`` moves the pixels whose
        hue is near *from*'s so that their average lands on *to*, each pixel's texture kept.

        A person picks the green on the map and the orange it should be; a worn, dark green handle then reads the
        chosen orange and keeps every scratch. The pairs are measured by :meth:`swap_bands` and applied by
        :meth:`swap_hues`, on this one image.

        Parameters:
            image (str/obj): An image or path to an image.
            swaps (list): The pairs, as :meth:`swap_bands` takes them.
            min_saturation / softness / progress / mask: As :meth:`swap_hues`; *mask* limits the measure too.

        Returns:
            ``(image, bands)``: the variant, and the bands it used (:meth:`swap_bands`).

        Raises:
            OperationCancelled / ValueError: As :meth:`swap_hues`.
        """
        im = cls.ensure_image(image)
        bands = cls.swap_bands(im, swaps, min_saturation=min_saturation, mask=mask)
        swapped = cls.swap_hues(
            im, bands, min_saturation=min_saturation, softness=softness, progress=progress, mask=mask
        )
        return swapped, bands

    @staticmethod
    def _hsv_arrays(rgb):
        """``(hue in degrees, saturation, value)`` arrays of an ``HxWx3`` float RGB array (0-1).

        In floats: Pillow's HSV mode (``Image.convert("HSV")``) is 8 bits a
        channel, whose hue steps by about 1.4 degrees, which shows as bands
        across a soft edge.
        """
        high, low = rgb.max(axis=-1), rgb.min(axis=-1)
        spread = high - low
        saturation = np.where(high > 0, spread / np.where(high > 0, high, 1.0), 0.0)
        safe = np.where(spread > 0, spread, 1.0)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        hue = np.where(
            high == r,
            ((g - b) / safe) % 6.0,
            np.where(high == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0),
        )
        return np.where(spread > 0, hue * 60.0, 0.0), saturation, high

    @staticmethod
    def _hsv_to_rgb(hue: float, saturation, value):
        """RGB arrays (0-1) of one *hue* (degrees) at per-pixel *saturation* and *value* arrays."""
        chroma = value * saturation
        sector = hue / 60.0
        x = chroma * (1.0 - abs(sector % 2.0 - 1.0))
        zero = np.zeros_like(chroma)
        r, g, b = [
            (chroma, x, zero),
            (x, chroma, zero),
            (zero, chroma, x),
            (zero, x, chroma),
            (x, zero, chroma),
            (chroma, zero, x),
        ][int(sector) % 6]
        m = value - chroma
        return np.stack([r + m, g + m, b + m], axis=-1)

    @classmethod
    def gaussian_blur(
        cls,
        image: Union[str, "Image.Image", "np.ndarray"],
        radius: float = 2.0,
        channel: Optional[str] = None,
    ) -> Union["Image.Image", "np.ndarray"]:
        """Apply a Gaussian blur to an image or 2D/3D numpy array.

        Numpy in → numpy out (same dtype / shape); PIL in → PIL out. Choose
        based on what the caller already holds; no implicit conversion.

        Parameters:
            image: File path, PIL Image, or numpy array (HxW or HxWxC, uint8/float).
            radius: Blur radius (PIL units; ~sigma in pixels). 0 returns a copy.
            channel: For RGBA inputs, optionally restrict the blur to a single
                channel (``"R"``, ``"G"``, ``"B"``, or ``"A"``) and leave the
                others untouched. Useful for softening only the alpha of a cutout.

        Returns:
            Blurred image, in the same form as the input.
        """
        return super().gaussian_blur(image, radius, channel)

    @staticmethod
    def dilate_image(
        image: "np.ndarray",
        mask: Optional["np.ndarray"] = None,
        iterations: int = -1,
        connectivity: int = 8,
        return_mask: bool = False,
    ) -> "np.ndarray":
        """Extend valid pixels outward into empty (background) regions.

        Texture "edge padding" / "dilation": fills the gutter around UV
        islands so bilinear filtering and mip generation never pull
        background color across an island seam. Pure numpy (works on HDR
        float data); no PIL/cv2 dependency.

        Each pass assigns every still-empty pixel adjacent to filled pixels
        the average of its filled neighbors, then marks it filled.
        ``iterations=-1`` repeats until fully filled.

        Parameters:
            image: HxW or HxWxC numpy array. Not modified -- a copy is returned.
            mask: HxW bool/numeric "valid" mask (truthy = keep & spread from).
                Defaults to "any channel > 0". For baked maps pass the explicit
                coverage/alpha mask -- a luminance heuristic wrongly treats
                dark-but-valid texels (shadowed contact, near-black albedo) as
                empty and overwrites them.
            iterations: Max passes (≈ gutter width in px). -1 = until filled.
            connectivity: 4 or 8 neighbor connectivity.
            return_mask: Also return the HxW bool mask of the texels that are
                valid AFTER the passes (the input mask grown by the ring), so a
                caller continuing the fill another way knows where this stopped.

        Returns:
            Image with empty regions filled; same shape and dtype as input --
            or ``(image, mask)`` with *return_mask*.
        """
        return _ImgFilterInternal.dilate_image(
            image, mask, iterations, connectivity, return_mask
        )

    @classmethod
    def denoise_image(
        cls,
        image: "np.ndarray",
        mask: Optional["np.ndarray"] = None,
        radius: int = 2,
        strength: float = 3.0,
        noise: Optional[float] = None,
        outliers: float = 5.0,
    ) -> "np.ndarray":
        """Edge-preserving denoise of a linear-light image (HDR-safe), within *mask*.

        A self-guided filter (He, Sun and Tang, *Guided Image Filtering*) in
        LOG space. Every ``(2 * radius + 1)^2`` window fits the image as a line
        ``a * G + b`` of its own log-brightness ``G`` (the channel mean, so
        RGB and BGR are alike), and the window's spread
        against the noise decides ``a``: a window no wider than the noise gets
        ``a ~ 0`` -- its mean, the noise averaged away -- and one straddling a
        step many times the noise gets ``a ~ 1``, the step kept. A LINEAR ramp
        (a light's falloff) passes through exactly at any ``a``, because a
        window's mean of a ramp is its center. Each texel then averages the
        lines of every window covering it.

        Log space, because a path tracer's noise is relative -- it scales with
        the signal it rides on -- so in log units one noise level describes a
        whole map, shadow and lit alike. O(texels) at any radius: five box
        filters and one 3x3 median in float32 through cv2 where it is present
        (every DCC Python the bakes run in ships it), integral images in numpy
        where it is not -- the same result either way.

        Only *mask* texels are read or written: every box sum is normalized by
        the count of mask texels in its window, so gutters, background and the
        texels a bake refills are never averaged in, and everything outside
        the mask comes back untouched for the caller to refill from the result.

        Lone spikes (a firefly, a sample-starved black texel) are clamped to
        their 3x3 neighborhood's median first. The filter alone keeps them:
        one texel far from its neighbors makes every window holding it look
        like an edge. The median decides, not a Laplacian, because beside a
        straight shadow edge the median stays on the texel's own side -- an
        edge texel is not a spike.

        Parameters:
            image: HxW or HxWxC linear values (``>= 0``). Not modified.
            mask: HxW truthy -- the texels that are the image's own content.
                Defaults to every texel with a channel above zero.
            radius: Window radius, in texels of *image*.
            strength: The edge threshold in noise sigmas (``eps = (strength *
                noise) ** 2``): a window whose spread stays within it is
                smoothed as noise, a step well beyond it is kept.
            noise: Per-texel noise as a log-space standard deviation. ``None``
                estimates it from the image: the robust spread (MAD) of the
                Laplacian over the mask's interior, which a smooth signal adds
                little to and an edge -- a thin line of texels -- cannot move.
            outliers: How far from its neighborhood's median, in noise sigmas,
                a texel must stand to be clamped as a spike; ``0`` disables it.

        Returns:
            The denoised image, same shape and dtype (an integer one rounded
            to nearest and saturated at its range); texels outside *mask*
            unchanged.
        """
        return super().denoise_image(image, mask, radius, strength, noise, outliers)

    @classmethod
    def fill_empty_texels(
        cls,
        image: "np.ndarray",
        mask: Optional["np.ndarray"] = None,
    ) -> "np.ndarray":
        """Fill EVERY empty texel with its nearest valid texel's color.

        The complement of :meth:`dilate_image`: dilation grows a smooth
        averaged gutter a few px wide, but anything beyond it stays
        background. Background texels are what a GPU mip chain averages into
        content at every level -- a black background reads as a dark halo
        around each island/atlas rect the moment the texture is minified
        (distant/grazing views), darkening the border of every instance that
        samples it. After this fill no texel is background, so every mip
        level averages plausible nearby lighting instead.

        Nearest-neighbor via cv2's distance transform when available (one
        O(n) pass -- flood-filling a 2048 map by iteration is hundreds of
        full-image passes). Without cv2 (Blender's Python ships none) the
        near ring is neighbor-averaged and the far field is filled from an
        image pyramid (:meth:`_fill_pyramid`) -- O(log n) passes, where the
        previous iterate-until-filled fallback paid one full-image pass per
        texel of distance.

        Parameters:
            image: HxW or HxWxC array. Not modified -- a copy is returned.
            mask: HxW truthy "valid" mask. Defaults to "any channel > 0"
                (see :meth:`dilate_image` for why baked maps should pass
                their real coverage mask instead).

        Returns:
            Image with every empty texel filled; same shape/dtype as input.
        """
        return super().fill_empty_texels(image, mask)

    @classmethod
    def extrapolate_fill(
        cls,
        image: "np.ndarray",
        mask: "np.ndarray",
        rings: int = 1,
        clamp: float = 2.0,
    ) -> Tuple["np.ndarray", "np.ndarray"]:
        """Grow *mask* by *rings* texels, continuing its content's slope.

        Each new texel is the LINEAR extrapolation of the two mask texels
        inward of it along an axis (``2 * v1 - v2``), averaged over the axes
        that have them -- so a ramp continues exactly, where
        :meth:`dilate_image`'s averaging holds the value from further in. That
        difference is a step on every edge two lightmap cells share: an
        averaged refill (or a filter window truncated at the edge) reads the
        light from inside the cell, not at its edge. Use it for the first few
        texels past real content; :meth:`dilate_image` /
        :meth:`fill_empty_texels` remain the tools for the far field.

        Each ring grows along the four axes only (a corner fills on the next
        ring), from texels at least two deep: a one-texel sliver has no slope
        and is left alone. Each extrapolated value is clamped to
        ``[v1 / clamp, v1 * clamp]`` so a shadow edge at the border cannot run
        to zero or blow up; it stays positive for positive content.

        Parameters:
            image: HxW or HxWxC array. Not modified -- a copy is returned.
            mask: HxW truthy -- the texels that are content.
            rings: How many texels to grow.
            clamp: The per-ring bound on the extrapolated value, as a factor of
                the texel it continues from.

        Returns:
            ``(image, mask)``: the filled copy (same dtype; an integer one's
            new texels rounded and saturated at its range) and the grown mask.
        """
        return super().extrapolate_fill(image, mask, rings, clamp)

    @staticmethod
    def compute_atlas_layout(
        weights: Sequence[float],
        *,
        rows: Optional[int] = None,
    ) -> List[Tuple[float, float, float, float]]:
        """Lay out N weighted items as non-overlapping rects tiling the unit square.

        Turns per-item importance *weights* into ``(scaleX, scaleY, offsetX,
        offsetY)`` rects in normalized [0, 1] texture space -- exactly the form a
        texture atlas needs, and exactly an engine's ``lightmapScaleOffset``
        convention: ``uv' = uv * (scaleX, scaleY) + (offsetX, offsetY)`` places
        an item's 0-1 UVs into its sub-rect. Each item's rect *area* is
        proportional to its weight, so a large object can be given more atlas
        texels than a small one.

        **Squarified treemap** (the default): rows are grown along the remaining
        rect's SHORTER side, admitting the next item only while that does not
        worsen the row's worst aspect ratio. This is what a resampled bake needs
        -- a rect's two axes are two independent resolutions and the cell is only
        as good as the SMALLER one, and ``bake_atlas`` renders each object AT its
        cell, so a 9:1 cell is a 9x anisotropic loss for that object.

        Neither predecessor bounds aspect. Shelf packing (the ``rows`` path
        below) balances items into shelves whose HEIGHT is a weight share, so
        one dominant item drives every other shelf thin -- and a thin shelf's
        cells are thin at any width (measured: a room of weight 200 among 30
        props of 0.5 gives each prop 341x29 px in a 2048 atlas, 11.9:1).
        Weight-balanced bisection, which replaced it, always cuts the longer
        axis -- provably optimal for TWO items -- but a two-item subtree with
        lopsided weights still hands the lighter one a sliver of the full
        extent, and when that child is a leaf the sliver is final. Measured on
        a production room scene, same bake one algorithm apart, on the
        **delivered** atlas (46 objects, 1024 px): worst cell **101x11 px
        (9.18:1) -> 145x62 (2.34:1)**, the smallest cell's short axis
        **11 px -> 29 px**, median aspect 1.42 -> 1.27, atlas area used 89.1%
        -> 89.3%. Cell-edge uniformity improved with it (the border-vs-interior
        excess halved, 0.051 -> 0.029 median) -- squarer cells are also less
        likely to run a lighting gradient the short way across a few texels.

        Exact tiling, area proportionality and input order are identical under
        all three -- only the shapes differ. Pure Python -- no numpy/PIL.

        Parameters:
            weights: One non-negative importance value per item, in caller order.
                All-zero (or empty-after-clamp) weights fall back to equal
                shares; negative values are clamped to 0.
            rows: Opt in to the legacy shelf packing with this many shelves
                (items balanced across them longest-processing-time first, each
                shelf's height its weight share). ``None`` (default) uses the
                bisection above, which needs no row count.

        Returns:
            One ``(scaleX, scaleY, offsetX, offsetY)`` tuple per input weight, in
            the same order. ``[]`` for no items; ``[(1, 1, 0, 0)]`` for one.
        """
        return _ImgAtlasInternal.compute_atlas_layout(weights, rows=rows)

    @staticmethod
    def pack_atlas_rects(
        extents: Sequence[Tuple[float, float]],
        size: Union[int, Tuple[int, int]],
        gutter: int = 2,
        min_texels: int = 4,
        align: int = 4,
    ) -> Optional[List[Tuple[float, float, float, float]]]:
        """Pack items of natural *extents* into one atlas at a uniform texel density.

        The packing alternative to :meth:`compute_atlas_layout`: where that
        tiles the whole square by bending each cell's shape, this keeps every
        item's own aspect and gives every item the SAME texels per unit of
        its extent -- the largest density at which they all fit
        (:meth:`pythontk.RectPacker.fit`). Each cell is a whole number of
        texels, at least *gutter* texels from every neighbor and from the
        atlas edge (so ``2 * gutter`` between two cells, at every resolution;
        a tiled cell's gutter shrank to nothing when the cell was small), and
        every cell's padded slot lies on whole ``align x align`` blocks, so a
        block-compressed encode never mixes two cells. Ties keep input order:
        pass items sorted by name and copies of one mesh never trade cells.
        An item longer than the atlas at the density the rest reach (a 30 m
        corridor wall in its surface's shape) is folded toward square at its
        own area, rather than lowering that density for every item.

        Parameters:
            extents: ``(width, height)`` per item in one unit (world units for
                a lightmap -- see :meth:`atlas_extent`).
            size: Atlas pixel size -- ``int`` for square, or ``(width, height)``.
            gutter: Texels kept free around every cell on every side.
            min_texels: Smallest cell, in texels per axis.
            align: Slot grid in texels (4 for BC6H / BC7 / ASTC / UASTC).

        Returns:
            One ``(scaleX, scaleY, offsetX, offsetY)`` CONTENT rect per item
            (bottom-left origin, texel-exact: :meth:`atlas_pixel_rects` maps it
            back onto its integer pixels), in input order; ``[]`` for no items;
            ``None`` when even every item at *min_texels* does not fit.
        """
        return _ImgAtlasInternal.pack_atlas_rects(
            extents, size, gutter=gutter, min_texels=min_texels, align=align
        )

    @staticmethod
    def pack_atlas_shapes(
        extents: Sequence[Optional[Tuple[float, float]]],
        areas: Sequence[float],
        size: Union[int, Tuple[int, int]],
        gutter: int = 2,
        min_texels: int = 4,
        align: int = 4,
        aspects: Sequence[float] = (1 / 3, 1 / 2, 1.0, 2.0, 3.0),
        fill: float = 0.8,
        search_max: int = 16,
    ) -> Optional[List[Tuple[float, float, float, float]]]:
        """:meth:`pack_atlas_rects` where some items take the shape that packs densest.

        Fixed shapes leave a square partly empty whatever the density (a
        production cabinet's four cells filled 54% of their atlas). An item
        whose layout will be re-laid to its cell (``None`` in *extents*) is
        sized as one covering *fill* of a cell of one of *aspects* (width
        over height) -- :meth:`atlas_extent` of its *areas* entry, widened by
        the square root of the aspect and shortened by as much -- and the
        shapes that pack the group densest win: starting square, each free
        item in turn, largest first, takes the shape that raises the least
        density of any item, until a pass changes nothing. A group of more
        than *search_max* items packs its free ones square: its many cells
        fill the atlas already.

        Parameters:
            extents: ``(width, height)`` per item as :meth:`pack_atlas_rects`
                takes them, or ``None`` for an item free to take any shape.
            areas: Each item's surface area (read for the free ones).
            size, gutter, min_texels, align: As :meth:`pack_atlas_rects`.
            aspects: The shapes a free item may take.
            fill: The coverage a re-laid layout reaches in its cell.
            search_max: The most items the shape search runs for.

        Returns:
            As :meth:`pack_atlas_rects`; a free item's rect is the cell its
            layout is to be re-laid into.
        """
        return _ImgAtlasInternal.pack_atlas_shapes(
            extents, areas, size, gutter, min_texels, align, aspects, fill, search_max
        )

    @staticmethod
    def atlas_extent(
        area: float,
        uv_area: Optional[float] = None,
        extent: Tuple[float, float] = (1.0, 1.0),
        fill: float = 0.75,
        stretch: float = 1.0,
    ) -> Tuple[float, float]:
        """An item's natural atlas extent: what keeps its texel density equal to the rest.

        A layout's islands cover *uv_area* of the *extent* box the atlas
        places, and they carry *area* of the surface (world units squared for
        a lightmap). Scaling that box by ``sqrt(area / uv_area)`` makes one
        texel cover the same surface on every item packed with
        :meth:`pack_atlas_rects` -- a sparse layout gets a bigger box, a mesh
        twice the size twice the texels. A layout not built yet (no
        *uv_area*) is assumed to cover *fill* of its box.

        *stretch* turns the box to its shape ON THE SURFACE: a layout that
        fills its square whatever the mesh's shape (a 4 x 1 panel laid over
        the whole square spans 4 units per u and 1 per v, stretch 4) would
        otherwise ship that stretch in a square cell -- texels four times
        longer one way than the other. The box is widened by
        ``sqrt(stretch)`` and shortened by as much, so its area, and the
        density, are unchanged.

        Parameters:
            area: The item's surface area.
            uv_area: Its islands' total area in UV units, or ``None``.
            extent: ``(u, v)`` size of the box the atlas places, in UV units
                -- ``(1, 1)`` for a whole layout, the crop's for a cropped one
                (:meth:`uv_crop_extent`).
            fill: Assumed island coverage when *uv_area* is unknown.
            stretch: Surface per unit u over surface per unit v -- ``su / sv``
                of :meth:`uv_axis_scale`; 1 for a layout in its mesh's own
                proportions (or one not built yet).

        Returns:
            ``(width, height)`` in the unit of ``sqrt(area)``.
        """
        return _ImgAtlasInternal.atlas_extent(area, uv_area, extent, fill, stretch)

    @staticmethod
    def atlas_layout_extent(
        area: float,
        uvs: Optional["np.ndarray"] = None,
        stretch: float = 1.0,
        max_coverage: float = 0.85,
        fill: float = 0.75,
    ) -> Tuple[float, float]:
        """:meth:`atlas_extent` read off a layout's triangles -- the lightmap bakers' one reading.

        The box the atlas places is the layout's square, or the islands' bbox
        when they leave real dead space in it (:meth:`uv_crop_extent` with
        *max_coverage*, the same test the crop takes); the coverage the
        density is measured over is the triangles' total UV area; the
        *stretch* (:meth:`uv_axis_scale`'s ``su / sv``) turns the box to its
        shape on the surface. No layout yet (no triangles) is an unwrap
        covering *fill* of a square, which a fresh unwrap leaves unstretched.

        Parameters:
            area: The item's surface area.
            uvs: ``(N, 3, 2)`` UV corners of the layout's triangles, or ``None``.
            stretch: Surface per unit u over surface per unit v.
            max_coverage: Box coverage at or above which the whole square is
                placed rather than a crop.
            fill: Assumed island coverage when there is no layout.

        Returns:
            ``(width, height)`` in the unit of ``sqrt(area)``.
        """
        return _ImgAtlasInternal.atlas_layout_extent(
            area, uvs, stretch, max_coverage, fill
        )

    @staticmethod
    def uv_axis_scale(
        points: "np.ndarray", uvs: "np.ndarray"
    ) -> Optional[Tuple[float, float]]:
        """The surface one unit of u and one unit of v span across a layout.

        Per triangle, the derivative of the surface point along each UV axis;
        its length, averaged as a geometric mean weighted by UV area (the
        texels each triangle owns) -- the scale that makes texels square on the
        surface in the least-squares sense of their log aspect, and one a
        sliver triangle (no UV area, a derivative without bound) cannot swing.
        A layout in its mesh's own proportions reads one scale on both axes
        however its islands are turned or mirrored; one stretched to fill its
        square reads its stretch -- ``su / sv`` is :meth:`atlas_extent`'s
        *stretch*.

        Parameters:
            points: ``(N, 3, D)`` surface corners of the layout's triangles
                (world space for a lightmap; any dimension D).
            uvs: ``(N, 3, 2)`` UV corners of the same triangles.

        Returns:
            ``(su, sv)`` in surface units per UV unit, or ``None`` when no
            triangle has UV area (no layout, or the arrays do not match).
        """
        return _ImgAtlasInternal.uv_axis_scale(points, uvs)

    @staticmethod
    def atlas_pixel_rects(
        rects: Sequence[Tuple[float, float, float, float]],
        size: Union[int, Tuple[int, int]],
    ) -> List[Tuple[int, int, int, int]]:
        """Convert normalized ``scaleOffset`` rects to integer pixel rects.

        The single source of truth for the UV-rect -> pixel-rect mapping,
        including the vertical flip (UV v is bottom-up, image rows are
        top-down): :meth:`assemble_atlas` places content with exactly this
        mapping, so a consumer that needs the *placed* pixel regions (e.g. to
        build a coverage mask for gutter dilation) must use this instead of
        re-deriving the rounding and inviting off-by-one drift.

        Parameters:
            rects: ``(scaleX, scaleY, offsetX, offsetY)`` rects in [0, 1] UV
                space (:meth:`compute_atlas_layout` / an engine's ``lightmapScaleOffset``).
            size: Atlas pixel size -- ``int`` for square, or ``(width, height)``.

        Returns:
            One ``(row0, row1, col0, col1)`` half-open pixel rect per input, in
            input order -- i.e. the content occupies ``image[row0:row1, col0:col1]``.
            Degenerate rects come back with zero (or negative) extent; callers
            skip those the same way :meth:`assemble_atlas` does.
        """
        return _ImgAtlasInternal.atlas_pixel_rects(rects, size)

    @staticmethod
    def flip_rect_v(rect: Sequence[float]) -> List[float]:
        """A ``[sx, sy, ox, oy]`` atlas rect, V-flipped between UV conventions.

        The scaleOffset rects this module produces are bottom-left-origin UV
        space (an engine's ``lightmapScaleOffset``); glTF texture space runs top-down
        (``v' = 1 - v``), so a rect published into a glTF texture transform
        (``KHR_texture_transform``) keeps its scales and flips only the V
        offset: ``oy' = 1 - sy - oy``. Involutory -- applying it twice returns
        the input -- so the same helper converts either direction, and being
        THE helper is the point: one V-flip authored twice is how the two
        conventions drift.
        """
        return _ImgAtlasInternal.flip_rect_v(rect)

    @staticmethod
    def compose_rect(
        outer: Optional[Sequence[float]], inner: Sequence[float]
    ) -> List[float]:
        """The one ``[sx, sy, ox, oy]`` rect that applies *inner*, then *outer*.

        ``uv' = uv * s + o`` twice over folded into one: scale ``inner_s *
        outer_s``, offset ``inner_o * outer_s + outer_o``. A rect is a UV
        transform, so a mapping already baked into a layout (UVs an old atlas
        pack squeezed into their cell, say) can move into the rect a consumer
        applies at sample time -- restore the layout, compose, and every texel
        is sampled exactly where it was. ``None`` for *outer* is the identity.

        Parameters:
            outer: The rect applied second (``None``: identity).
            inner: The rect applied first.

        Returns:
            List[float]: ``[sx, sy, ox, oy]``.
        """
        return _ImgAtlasInternal.compose_rect(outer, inner)

    @staticmethod
    def inset_atlas_rects(
        rects: Sequence[Tuple[float, float, float, float]],
        size: Union[int, Tuple[int, int]],
        gutter: int,
    ) -> List[Tuple[float, float, float, float]]:
        """Shrink each atlas rect by a pixel gutter on every side.

        :meth:`compute_atlas_layout` tiles the unit square *exactly*, which
        leaves zero spacing between neighbors -- any mip level or bilinear tap
        near a rect edge then bleeds into the next item. Insetting the content
        rects by ``gutter`` px (and later dilating the assembled atlas into the
        freed border) gives every item a bleed margin while the returned rects
        stay valid ``scaleOffset`` values for sampling the inset content.

        Small rects are protected: the per-axis inset is capped at a quarter of
        the rect's pixel extent, so content never shrinks below half its rect
        (a rect too small to inset is returned unchanged).

        Parameters:
            rects: ``(scaleX, scaleY, offsetX, offsetY)`` rects in [0, 1] UV space.
            size: Atlas pixel size -- ``int`` for square, or ``(width, height)``.
            gutter: Margin in pixels to free on each side of each rect.

        Returns:
            The inset rects, same format and order as the input.
        """
        return _ImgAtlasInternal.inset_atlas_rects(rects, size, gutter)

    @classmethod
    def snap_atlas_rects(
        cls,
        rects: Sequence[Tuple[float, float, float, float]],
        size: Union[int, Tuple[int, int]],
    ) -> List[Tuple[float, float, float, float]]:
        """Snap normalized atlas rects onto the atlas's integer texel grid.

        :meth:`compute_atlas_layout` / :meth:`inset_atlas_rects` produce
        arbitrary float rects, but :meth:`assemble_atlas` writes content at
        ROUNDED pixel edges (:meth:`atlas_pixel_rects`). Publishing the
        un-rounded float as the engine's ``scaleOffset`` therefore samples up
        to half a texel of the neighboring gutter along every rect edge --
        on instanced tiles that sliver lands on the same shared 3D edge from
        both sides and reads as a thin dark border. Snapping re-derives each
        rect FROM its integer pixel rect, so the published rect and the
        written texels agree exactly.

        Degenerate rects (zero pixel extent after rounding) are returned
        unchanged -- :meth:`assemble_atlas` skips placing those, so there is
        nothing to agree with.

        Parameters:
            rects: ``(scaleX, scaleY, offsetX, offsetY)`` rects in [0, 1] UV
                space (bottom-left origin).
            size: Atlas pixel size -- ``int`` for square, or ``(width, height)``.

        Returns:
            The snapped rects, same format and order as the input.
        """
        return super().snap_atlas_rects(rects, size)

    @staticmethod
    def inset_rects_to_texel_centers(
        rects: Sequence[Tuple[float, float, float, float]],
        size: Union[int, Tuple[int, int]],
        bboxes: Optional[Sequence[Optional[Tuple[float, float, float, float]]]] = None,
    ) -> List[Tuple[float, float, float, float]]:
        """Re-aim each rect so its content's edge UVs sample border-texel CENTERS.

        A rect whose content edge lies on a texel BOUNDARY makes every
        bilinear tap along that edge split between the content's border texel
        and the texel beyond it -- in a packed atlas that texel is gutter
        shared with whatever unrelated item landed next door, so up to half
        of an edge tap's weight reads another item's lighting. (A sampling
        defect in its own right; it is not the only thing that can put a line
        on a shared 3D edge -- an island-border falloff baked INTO the source
        map survives this entirely.) The standard lightmap convention maps the content's
        outermost UVs to the CENTER of its outermost texels instead: an edge
        tap then reads the border texel pure, and neighboring gutters only
        matter to minified mips (which dilation already covers). The sub-texel
        stretch this introduces (content spans n texels, sampling spans n-1)
        is invisible on lighting data.

        Per axis, the content span ``[edge0_px, edge1_px]`` is re-mapped to
        ``[floor(edge0_px) + 0.5, ceil(edge1_px) - 0.5]``. A rect whose
        content spans under two texels on either axis is returned unchanged
        (there is no interior to stretch across).

        Parameters:
            rects: ``(scaleX, scaleY, offsetX, offsetY)`` rects in [0, 1] UV
                space (bottom-left origin). Crop-composed rects extending past
                the unit square are fine -- only the content bbox matters.
            size: Atlas pixel size -- ``int`` for square, or ``(width, height)``.
            bboxes: Per-rect content bbox ``(u0, v0, u1, v1)`` in the rect's
                OWN uv space (the UVs the engine will sample through it).
                ``None`` -- or a ``None`` entry -- means full coverage
                ``(0, 0, 1, 1)``.

        Returns:
            The adjusted rects, same format and order as the input.
        """
        return _ImgAtlasInternal.inset_rects_to_texel_centers(rects, size, bboxes)

    @staticmethod
    def uv_crop_extent(
        bbox: Optional[Tuple[float, float, float, float]],
        max_coverage: float = 0.85,
    ) -> Tuple[float, float]:
        """The ``(u, v)`` fraction of a map :meth:`crop_to_uv_bbox` keeps.

        ``(1.0, 1.0)`` when it would take no crop: ``bbox`` ``None`` or
        degenerate, or both axes already at or above *max_coverage* (an
        auto-unwrap's few percent of margin gains nothing from a crop). A
        baker divides a tile's planned size by this so the CROPPED island,
        not the whole map, lands at the cell's density.

        Parameters:
            bbox: The island bounds ``(u0, v0, u1, v1)``; clamped to [0, 1].
            max_coverage: The per-axis coverage at or above which no crop is
                taken (on both axes).

        Returns:
            ``(u_fraction, v_fraction)``.
        """
        return _ImgAtlasInternal.uv_crop_extent(bbox, max_coverage)

    @staticmethod
    def crop_to_uv_bbox(
        img: "np.ndarray",
        bbox: Optional[Tuple[float, float, float, float]],
        cell: Sequence[float],
        max_coverage: float = 0.85,
    ) -> Tuple["np.ndarray", List[float], Tuple[float, float, float, float]]:
        """Crop a baked map to its UV island's bounds and fold the crop into its atlas rect.

        A lightmap whose islands cover only part of the unwrap (an artist's
        layout: production walls at u 0..1/3) wastes its atlas cell on dead
        space. Cropped, the island fills the cell at full density, and the
        returned rect maps ``uv`` so the engine's ``uv * scale + offset``
        still lands exactly where the texels went.

        The crop keeps exactly the texels the island TOUCHES -- no pad. A pad
        admits edge-EXTENSION texels, which are not this object's lighting: a
        point just past a wall panel's edge is coplanar with its neighbor,
        so it renders dark (a padded crop measured a 4.23% mean per-side edge
        error against 1.64%). Touched rather than fully covered texels,
        because the bounds must CONTAIN the island: cropping inside it leaves
        a sub-texel overhang that samples past the cell.

        Parameters:
            img: The map, ``(H, W[, C])``, row 0 at the TOP (v = 1).
            bbox: The island bounds ``(u0, v0, u1, v1)``, or ``None``.
            cell: The atlas cell ``(scaleX, scaleY, offsetX, offsetY)`` the
                map is placed in.
            max_coverage: See :meth:`uv_crop_extent`.

        Returns:
            ``(image, rect, bounds)``: the (possibly) cropped image, the rect
            to publish, and the uv range that maps onto the FULL cell --
            ``(0, 0, 1, 1)`` when no crop was taken. Publish through
            :meth:`inset_rects_to_texel_centers` with ``bboxes=[bounds]``, so
            the cell's edges, not the island's, land on border-texel centers.
        """
        return _ImgAtlasInternal.crop_to_uv_bbox(img, bbox, cell, max_coverage)

    @classmethod
    def resize_into_cell(
        cls,
        image: "np.ndarray",
        size: Tuple[int, int],
        coverage: Optional["np.ndarray"] = None,
        edge_centers: bool = True,
    ) -> Tuple["np.ndarray", "np.ndarray"]:
        """Resample a tile into the atlas cell it is published in.

        An exact area (box-filter) resample, with two properties a plain
        resize lacks:

        * **edge_centers** -- the source's edges land on the cell's border-
          texel CENTERS, the mapping :meth:`inset_rects_to_texel_centers`
          publishes. Resized edge to edge instead, every sample along the
          content's edge reads it from half a texel inside, so two coplanar
          tiles meeting at a 3D edge each show their lighting from further
          in than the edge. Each border texel averages the half of its box
          that lies inside the source. Ignored when the cell is under two
          texels on either axis (the inset leaves such a rect unchanged).
        * **coverage** -- a per-texel weight (an island's coverage): only
          covered texels are averaged, so a cell texel the island only
          partly covers holds the island's own value rather than one mixed
          with the gutter -- and needs no refill from the texel inside it.

        Numpy only (no cv2 -- Blender's Python ships none); float64 prefix
        sums, O(texels) at any ratio.

        Parameters:
            image: ``(H, W)`` or ``(H, W, C)`` source tile.
            size: Cell ``(width, height)`` in texels (cv2's order).
            coverage: Optional ``(H, W)`` weights in ``[0, 1]``; ``None`` is
                full coverage.
            edge_centers: Land the source edges on border-texel centers
                (default) rather than on the cell's outer boundary.

        Returns:
            ``(image, coverage)``: the resampled tile (float, the source's
            float dtype or float32) and each cell texel's covered fraction;
            a texel with no coverage is 0 in both.
        """
        return _ImgAtlasInternal.resize_into_cell(image, size, coverage, edge_centers)

    @classmethod
    def stitch_seams(
        cls,
        image: "np.ndarray",
        pairs: "np.ndarray",
        iterations: int = 64,
        hold: Optional["np.ndarray"] = None,
    ) -> "np.ndarray":
        """Make each pair of atlas positions read one value: a seam between two cells.

        Two atlas cells whose content meets at a 3D edge (two coplanar wall
        panels, two instances of one tile) are sampled from either side of that
        edge, each through its own rect, and each holds its own sampling noise
        -- so however well each cell is finished, they disagree along the edge
        and the edge reads as a step. Given the pixel positions where each side
        samples the same 3D points, this nudges ONLY the texels those bilinear
        taps read until both reads agree, meeting halfway (Jacobi iterations of
        the least-norm correction; a texel several samples share takes the mean
        of their updates). Everything else is untouched. The correspondence --
        which positions are one 3D point -- is the caller's: the image knows
        nothing about geometry.

        Parameters:
            image: ``(H, W)`` or ``(H, W, C)`` atlas.
            pairs: ``(N, 4)`` -- ``(xa, ya, xb, yb)`` pixel positions, texel
                ``i`` centered at ``i`` (``x = u * W - 0.5``,
                ``y = (1 - v) * H - 0.5``), that must read the same value.
            iterations: Solver iterations.
            hold: ``(H, W)`` bool -- texels that never change: read, never
                written. A pair's free side then moves the WHOLE way to meet
                a held one (a side partly held moves its free taps only), and
                a pair held on both sides is left as it is. What a write back
                into an existing atlas holds: the cells other objects read
                stay exactly as they were, and the re-baked cell meets them.
                ``None`` holds nothing: both sides meet halfway.

        Returns:
            The stitched copy (same dtype; an integer one rounded and
            saturated at its range).

        Raises:
            ValueError: *hold* is not the image's ``(H, W)``.
        """
        return _ImgAtlasInternal.stitch_seams(image, pairs, iterations, hold)

    @staticmethod
    def atlas_seam_pairs(
        edges: Sequence[Optional["np.ndarray"]],
        rects: Sequence[Sequence[float]],
        size: Union[int, Tuple[int, int]],
        tolerance: float = 1e-4,
        coplanar: float = 0.99,
    ) -> "np.ndarray":
        """The atlas positions where two members sample one 3D point of an edge they share.

        The correspondence :meth:`stitch_seams` takes. Atlas members that meet
        at a 3D edge in one plane -- a wall's grid of panels, a floor's tiles,
        instances of one -- are separate cells, so the edge is read twice, once
        through each member's own UVs and rect. Every open edge of one member
        that runs along an open edge of another is matched: collinear (both of
        one's endpoints within the tolerance of the other's line), overlapping
        by more than it, their faces facing the same way within *coplanar* (a
        wall meeting a floor shares an edge but not its light) and lying on
        OPPOSITE sides of the edge (a decal along a panel's border is not its
        neighbor). Each match is sampled twice per atlas texel along the
        overlap, on the finer side, each sample the same 3D point read through
        both members; a T-junction (one long edge against two short ones)
        matches piecewise. Edges are compared in x-sorted blocks against only
        the edges whose bounds meet the block's, so a large group costs its
        neighborhoods, not every pair.

        Parameters:
            edges: Per member, its OPEN mesh edges as ``(E, 16)`` rows
                ``p0(3) p1(3) uv0(2) uv1(2) normal(3) inward(3)``: the world-space
                ends, the member's own lightmap UV at each end, its face's normal
                and a vector from the edge into the face, in the face's plane
                (neither need be unit length). ``None`` or empty for a member
                with none.
            rects: Per member, its published ``(scale_u, scale_v, offset_u,
                offset_v)`` rect -- where the engine reads its UVs in the atlas.
            size: Atlas size in texels: ``int`` (square) or ``(width, height)``.
            tolerance: How close two edges must lie to be one, as a fraction of
                the members' extent -- and never more than a thousandth of the
                median edge length, so float noise in an instance's transform
                passes and a strip standing ~1 cm in front of a wall's edge does
                not.
            coplanar: The least cosine between two matched faces' normals.

        Returns:
            ``(N, 4)`` float ``(xa, ya, xb, yb)`` pixel positions in
            :meth:`stitch_seams`' convention; empty when nothing is shared.

        Raises:
            ValueError: *edges* and *rects* differ in length.
        """
        return _ImgAtlasInternal.atlas_seam_pairs(
            edges, rects, size, tolerance, coplanar
        )

    @classmethod
    def assemble_atlas(
        cls,
        images: Sequence["np.ndarray"],
        rects: Sequence[Tuple[float, float, float, float]],
        size: Union[int, Tuple[int, int]],
        *,
        background: float = 0.0,
        canvas: Optional["np.ndarray"] = None,
    ) -> "np.ndarray":
        """Composite per-item images into one atlas at normalized ``scaleOffset`` rects.

        Pairs each image with its ``(scaleX, scaleY, offsetX, offsetY)`` rect (from
        :meth:`compute_atlas_layout`) and resizes it into that sub-rectangle of a
        single atlas canvas. The rect is in UV space (origin bottom-left -- the
        convention :meth:`compute_atlas_layout` and an engine's ``lightmapScaleOffset``
        use), so placement applies the standard vertical flip into image-row space
        (row 0 == top == v 1): an item later bound with the *same* scaleOffset
        samples exactly the pixels written here.

        HDR-safe (works in float32, returns the input dtype -- an integer one
        rounded and saturated at its range). Requires cv2 for the resize --
        guard call sites / tests with ``cv2`` availability.

        Parameters:
            images: One HxW or HxWxC array per item; all must share channel count.
                The atlas inherits the first image's channels and dtype.
            rects: One ``(sx, sy, ox, oy)`` per image -- same order and length.
            size: Atlas pixel size -- ``int`` for square, or ``(width, height)``.
            background: Fill for any uncovered atlas texels (default 0).
            canvas: An existing atlas to place onto instead of a *background*
                fill -- a write back into cells of a map already shipped.
                Every texel no rect covers keeps its value exactly; the canvas
                itself is never modified. Its ``(H, W)`` must be *size*; its
                channels and dtype are the atlas's. With a canvas, *images*
                may be empty (a copy comes back).

        Returns:
            The atlas as an HxWxC (or HxW) array, dtype matching ``images[0]``
            (the *canvas*'s, when given).

        Raises:
            ValueError: *images* and *rects* differ in length, there is
                neither an image nor a canvas, or the canvas is another size.
        """
        return super().assemble_atlas(
            images, rects, size, background=background, canvas=canvas
        )

    @staticmethod
    def radial_gradient(
        size: Tuple[int, int],
        center: Tuple[float, float] = (0.5, 0.5),
        max_radius: Optional[float] = None,
        falloff_power: float = 1.0,
        invert: bool = False,
        dtype: type = None,
    ) -> "np.ndarray":
        """Generate a normalized radial gradient as a 2D numpy array.

        At the center the value is 1.0 and it falls toward 0.0 at ``max_radius``
        (or further). Useful for shadow/vignette opacity masks where a single
        contact point should be the brightest part and falloff increases with
        distance.

        Parameters:
            size: ``(width, height)`` in pixels.
            center: Origin of the gradient in *normalized* image coords
                ``(u, v)`` where ``(0,0)`` is top-left and ``(1,1)`` is
                bottom-right. ``(0.5, 1.0)`` = bottom-center (common for
                ground-contact shadows).
            max_radius: Distance (in pixels) at which the gradient hits 0.
                ``None`` → image diagonal (full coverage).
            falloff_power: Exponent applied to the normalized distance before
                inverting. ``1.0`` = linear; ``<1`` = sharper falloff near the
                center; ``>1`` = softer, lingers longer.
            invert: If True, return ``1 - result`` (center dark, edges bright).
            dtype: Output dtype. ``None`` → ``float32``. Pass ``np.uint8`` to
                get a 0-255 mask ready to use as an alpha channel.

        Returns:
            2D numpy array shape ``(height, width)`` with values in ``[0, 1]``
            (or ``[0, 255]`` for uint8).
        """
        return _ImgRasterizeInternal.radial_gradient(
            size, center, max_radius, falloff_power, invert, dtype
        )

    @classmethod
    def rasterize_uv_triangles(
        cls,
        triangles,
        size: Union[int, Tuple[int, int]] = 512,
        supersample: int = 4,
    ) -> "np.ndarray":
        """Rasterize filled UV-space triangles into a single-channel coverage image.

        General polygon-coverage primitive (region masks, UV-shell fills,
        coverage checks): the caller supplies triangles in normalized UV
        space, this fills them at ``supersample``× resolution and box-filters
        down, so edges carry the same anti-aliased falloff a baked texture
        has. V is flipped to image coordinates ((0,0) = top-left) to match
        how UV-mapped textures are stored on disk.

        The value is an exact coverage fraction to within the sampling rate,
        so ``== 255`` means "every sample in this texel fell inside the
        geometry" and can be thresholded on as such (what a lightmap bake
        needs to tell an island's own texels from the ones it merely
        overlaps). ``supersample`` sets that rate: 4 resolves coverage to
        1/16 and costs ``(size * 4)²`` bytes of scratch, plus up to ~0.2 GB of
        working buffers whatever the triangles' summed height.

        Parameters:
            triangles: (N, 3, 2) array-like of UV coordinates (V up, usually
                in [0,1] — geometry outside the unit square is cropped).
            size: Output resolution in pixels: one number (square) or
                ``(height, width)``, a map's own shape (a printed label's map
                is as wide as its print).
            supersample: Coverage oversampling factor (1 = hard edges).

        Returns:
            (height, width) uint8 coverage array (0 outside, 255 fully inside,
            anti-aliased edges between).
        """
        return super().rasterize_uv_triangles(triangles, size, supersample)

    #: The most tiles along an axis one UV triangle may reach (:meth:`uv_region_mask` refuses a longer one,
    #: unless a face holds a whole tile): it reads lines of texels all over the map, at a copy a tile.
    TILE_REACH = 256

    @classmethod
    def uv_region_mask(
        cls,
        triangles,
        size: Union[int, Tuple[int, int]] = 512,
        others=None,
        padding: Optional[int] = None,
        return_shared: bool = False,
    ) -> "np.ndarray":
        """The texels of a map that part of a UV layout owns: what a change limited to a mesh, or to some of its
        faces, may touch.

        :meth:`rasterize_uv_triangles` gives a footprint's coverage, partial along its edge and none past it.
        A change weighted by that half-changes the border texels and leaves the texture's padding (the color
        bled past each shell, which filtering and mip levels read) as it was. This is the footprint made whole:
        every texel it touches, and the padding around it out to *padding* texels. Where *others* are given (the
        faces that read the map and are not part of it), a texel both touch goes to the side covering more of
        it (the part's, where they cover it alike), and the gutter between two shells is shared, each taking the
        texels nearer it (the others', where it is as near both), so neither's padding is changed with the other.
        Every texel a face overlaps is its own, a face thinner than a texel included (the texels its edges pass
        through, where coverage samples miss them); a texel it touches only at a border or a corner is not.

        A shell in another UV tile, or across a tile's border, counts where a repeating map samples it; a face
        that holds a whole tile reads the whole map.

        Parameters:
            triangles: (N, 3, 2) array-like of the part's UV triangles (V up).
            size: The map's size in pixels: one number (square) or ``(height, width)``.
            others: (M, 3, 2) array-like of the UV triangles of every other face reading the map; ``None``: no
                other face, so nothing stops the padding.
            padding: Texels of padding the part takes around its footprint. ``None``: a 256th of the map's
                longer side (16 at 4096), 2 at least.
            return_shared: Also return how much of the part *others* lie over (0-1 of the texels it covers
                whole): UVs laid over each other read the same texels, which no mask can part, so a change
                limited to the part reaches those faces too.

        Returns:
            (height, width) bool array: True on the part's own texels. All False with no triangles. With
            *return_shared*: ``(mask, shared)``.

        Raises:
            ValueError: a triangle reaches more than :attr:`TILE_REACH` tiles along an axis, and none holds a
                whole tile (a UV point thrown far out): it reads lines of texels all over the map. A triangle
                whose UVs are not numbers is left out.
        """
        return super().uv_region_mask(triangles, size, others, padding, return_shared)

    @classmethod
    def rasterize_silhouette(
        cls,
        meshes,
        size=512,
        axis="auto",
        *,
        uniform_alpha=False,
        falloff_source=None,
        falloff_power=0.8,
        vertical_weight=0.3,
        blur_amount=1.5,
    ):
        """Rasterize a flattened-silhouette RGBA alpha from world-space mesh triangles.

        DCC-agnostic core of the projected-shadow tools (mayatk / blendertk ``ShadowRig``): the DCC
        supplies world geometry, this projects → fills → composes the contact-falloff alpha. Reuses
        :meth:`gaussian_blur` and :meth:`radial_gradient`; pure numpy triangle fill (no OpenCV/PIL),
        and returns the array rather than writing a file — the caller persists it via its own image
        API (Blender via ``bpy``'s image API, Maya via PIL), keeping this layer dependency-clean.

        Parameters:
            meshes: iterable of ``(points, tris)`` — ``points`` an ``(N,3)`` world-space float array,
                ``tris`` an ``(M,3)`` int array of vertex indices into it.
            size: square texture resolution.
            axis: projection axis ``'x'`` / ``'y'`` / ``'z'`` / ``'auto'`` (perpendicular to the
                widest XZ span — matches mayatk's auto rule).
            uniform_alpha: flat silhouette (no contact falloff).
            falloff_source: override contact origin in saved-PNG coords ((0,0)=top-left); else auto.
            falloff_power / vertical_weight: contact-falloff shaping. blur_amount: edge Gaussian blur.

        Returns:
            ``(size, size, 4)`` uint8 RGBA array (silhouette in alpha; V flipped for bottom-left UV).
        """
        return super().rasterize_silhouette(
            meshes,
            size,
            axis,
            uniform_alpha=uniform_alpha,
            falloff_source=falloff_source,
            falloff_power=falloff_power,
            vertical_weight=vertical_weight,
            blur_amount=blur_amount,
        )

    @classmethod
    def rasterize_height_fields(
        cls,
        meshes,
        *,
        up: int = 1,
        size: int = 64,
        ground: float = 0.0,
        bounds=None,
        padding: float = 0.02,
    ):
        """Top and bottom height fields of world meshes over their footprint.

        A z-buffer pair: per footprint pixel the highest and the lowest
        surface height above *ground* (a solid column is ``[z_bot, z_top]``,
        the hull a horizon-map bake reads — :mod:`pythontk.geo_utils.shadow_horizon`).
        Rows run along the second horizontal axis and columns along the first
        (:meth:`ShadowProjection.horizontal_axes`), with no image flip: this is
        data, indexed ``field[ib, ia]``. Triangles are area-filled at pixel
        centers and their edges are splatted at half-pixel steps, so a member
        thinner than a pixel (a chair leg, a diagonal brace) still registers
        as a one-pixel line instead of vanishing.

        Parameters:
            meshes: Iterable of ``(points, tris)`` — ``(N, 3)`` points,
                ``(M, 3)`` vertex-index triangles.
            up: Vertical axis index.
            size: Pixels per side over the footprint.
            ground: Height of the ground plane along *up*; heights are
                relative to it and clamped at 0 (a surface below the ground
                cannot block a ground texel).
            bounds: ``(a0, a1, b0, b1)`` horizontal extent to rasterize; None
                fits the geometry with *padding*.
            padding: Margin as a fraction of the larger extent when fitting.

        Returns:
            ``(z_top, z_bot, mask, bounds)`` — two ``(size, size)`` float32
            fields (0 where empty), a bool coverage mask, and the bounds used.
        """
        return super().rasterize_height_fields(
            meshes, up=up, size=size, ground=ground, bounds=bounds, padding=padding
        )

    @classmethod
    def rasterize_height_spans(
        cls,
        meshes,
        *,
        up: int = 1,
        size: int = 64,
        ground: float = 0.0,
        bounds=None,
        padding: float = 0.02,
        spans: int = 1,
        merge_gap: float = 1e-9,
    ):
        """The solid vertical spans of world meshes per footprint pixel: a
        depth-peeled :meth:`rasterize_height_fields`.

        Per pixel the surface crossings at its center (every triangle the
        center falls in, at the triangle's height there) are sorted and
        paired into solid spans -- a closed mesh enters and leaves -- and the
        *spans* thickest are kept, the rest merged into their nearest
        neighbor by gap so nothing solid is ever dropped (``spans=1`` is the
        hull ``rasterize_height_fields`` returns). Triangle edges are splatted
        at half-pixel steps as one hull span where the fill missed, so a
        member thinner than a pixel still registers. A seat over a stretcher
        keeps daylight between them; a plain height field fills it.

        Parameters:
            meshes, up, size, ground, bounds, padding: As :meth:`rasterize_height_fields`.
            spans: Solid spans kept per pixel, ``K``.
            merge_gap: Two spans of a pixel closer than this (a gap of no
                more, in height units) are one: two parts meeting where one's
                top is the other's bottom, rounded apart in float.

        Returns:
            ``(lo, hi, bounds)`` -- two ``(K, size, size)`` float32 arrays,
            ``NaN`` where a pixel has no span at that index, spans sorted by
            height per pixel, and the bounds used.
        """
        return super().rasterize_height_spans(
            meshes,
            up=up,
            size=size,
            ground=ground,
            bounds=bounds,
            padding=padding,
            spans=spans,
            merge_gap=merge_gap,
        )

    @classmethod
    def rasterize_shadow(
        cls,
        meshes,
        light=None,
        ground=0.0,
        size=512,
        *,
        up=1,
        direction=None,
        source_size=0.0,
        max_stretch=None,
        canvas=None,
        contact=None,
        radius=None,
        height=None,
        padding=0.04,
        uniform_alpha=True,
        falloff_power=0.8,
        vertical_weight=0.3,
        blur_amount=1.0,
    ):
        """Rasterize the shadow world-space meshes cast onto the ground plane.

        The physically projected successor of :meth:`rasterize_silhouette`: every
        triangle is mapped onto the ground through the source
        (:meth:`ShadowProjection.project` — perspective from a position, parallel
        along a direction) and filled where it lands, so an overhead source
        draws the footprint, a low one the long stretched shape, and a near one
        the perspective-grown head. A source with a size draws a penumbra that
        widens with each point's height above the ground — sharp at the contact,
        soft at the tip — as a variable-radius blur.

        The texture covers a canvas rectangle in the shadow's ``(u, w)`` frame
        (``u`` along the bearing away from the light, ``w`` across it; see
        :class:`ShadowProjection`): rows run from the light-side edge at the
        top of the saved image to the far edge at the bottom, columns along
        ``w``. Returned with the :class:`ShadowRaster` that says exactly where
        that canvas sits, so the caller places its plane on it.

        Parameters:
            meshes: iterable of ``(points, tris)`` — ``(N,3)`` world points and
                ``(M,3)`` vertex-index triangles.
            light: World position of a positional source (ignored with
                *direction*).
            ground: Height of the ground plane along the up axis.
            size: Square texture resolution.
            up: Index of the vertical axis (Maya 1, Blender 2).
            direction: Unit direction a directional source shines along.
            source_size: A positional source's diameter (world units), or a
                directional source's angular diameter (radians); 0 = a point
                source, sharp everywhere.
            max_stretch: Reach cap in object heights
                (:attr:`ShadowProjection.DEFAULT_MAX_STRETCH`).
            canvas: ``(u_lo, u_hi, w_lo, w_hi)`` to draw into a given canvas
                (a baked plane keeps its rect); None fits the canvas to the
                projected shadow plus its penumbra and *padding*.
            contact / radius / height: The model's inputs — the base center,
                footprint radius and height of the occluder's bounding
                cylinder. Pass the values the live expression reads (its
                contact handle, its stamped constants) so the canvas
                fractions are measured in the frame that will place the
                plane; None derives them from the meshes' bounds.
            padding: Margin around a fitted canvas, as a fraction of its
                larger extent.
            uniform_alpha: Physically flat shadow (the default). False adds the
                stylised contact falloff (alpha fading from the footprint to
                the tip, shaped by *falloff_power* / *vertical_weight*).
            blur_amount: Edge anti-aliasing blur (pixels) applied before the
                penumbra.

        Returns:
            ``(rgba, raster)`` — a ``(size, size, 4)`` uint8 array (black RGB,
            shadow in alpha) and the :class:`ShadowRaster` it was drawn into.
        """
        return super().rasterize_shadow(
            meshes,
            light,
            ground,
            size,
            up=up,
            direction=direction,
            source_size=source_size,
            max_stretch=max_stretch,
            canvas=canvas,
            contact=contact,
            radius=radius,
            height=height,
            padding=padding,
            uniform_alpha=uniform_alpha,
            falloff_power=falloff_power,
            vertical_weight=vertical_weight,
            blur_amount=blur_amount,
        )

    @staticmethod
    def kelvin_to_linear_rgb(
        kelvin: float, normalize: bool = True
    ) -> Tuple[float, float, float]:
        """Blackbody color temperature -> LINEAR RGB, normalized to max 1.0.

        Sits with the other color-space conversions here rather than on the
        ``Color`` value type: it CONVERTS into a color, it does not describe
        one. Deliberately pure stdlib -- no numpy, no Pillow -- so it still
        answers when this module's optional imports degraded to ``None``.

        For authoring light color, where the value a renderer wants is linear
        and the number an artist thinks in is Kelvin -- 2700K domestic warm,
        3000K halogen, 3500-4100K office troffer, 5600K daylight, 6500K
        neutral white. Returned linear, not display-referred: a light color
        picker's "warm white" is an sRGB-encoded value, and feeding that to a
        light makes it markedly too pale.

        Tanner Helland's piecewise fit to the Planckian locus (valid ~1000K to
        40000K, within a few percent over the range that matters here),
        converted from its sRGB output to linear. An **approximation**: hosts
        with their own blackbody conversion -- Blender's ``use_temperature``,
        for one -- will differ slightly, so a scene light authored at 5000K
        here and a host-side light set to 5000K are close but not identical.

        Parameters:
            kelvin: Color temperature.
            normalize: Scale so the largest channel is 1.0 (the usual want:
                temperature sets the HUE and a separate intensity sets the
                level). ``False`` keeps the fit's own relative magnitudes.

        Returns:
            ``(r, g, b)`` linear floats.
        """
        return _ImgColorSpaceInternal.kelvin_to_linear_rgb(kelvin, normalize)

    @classmethod
    def kelvin_tint(cls, kelvin: Optional[float]) -> Tuple[float, float, float]:
        """A light's color at *kelvin*: linear Rec.709 with unit luminance.

        Unit luminance keeps level and hue apart: changing a light's color
        temperature changes its color, never how much light it gives (where
        :meth:`kelvin_to_linear_rgb` normalizes the brightest channel to 1, a
        warm light there gives less light than a neutral one of the same
        intensity).

        Parameters:
            kelvin: Color temperature; ``None`` or 0 is white.

        Returns:
            ``(r, g, b)`` linear floats whose :meth:`luminance` is 1.
        """
        return super().kelvin_tint(kelvin)

    @staticmethod
    def blackbody_rgb(kelvin: float) -> Tuple[float, float, float]:
        """USD's reference blackbody at *kelvin*: linear Rec.709 with unit luminance.

        What a light statement's ``colorTemperature`` means
        (``ptk.LightStatement``): UsdLux's own ``BlackbodyTemperatureAsRgb``,
        a Catmull-Rom spline through John Walker's table (1000 K to 10000 K
        in 500 K steps, Rec.709 primaries), normalized to the luminance of
        white. Pure stdlib, no USD library: a vendored copy of
        ``pxr/usd/usdLux/blackbody.cpp`` (OpenUSD), held to USD's own
        function by a test wherever ``pxr`` imports.

        Parameters:
            kelvin: Color temperature; outside 1000 K to 10000 K it is the
                table's end, as in USD.

        Returns:
            ``(r, g, b)`` linear Rec.709 floats whose :meth:`luminance` is 1.
        """
        return _ImgColorSpaceInternal.blackbody_rgb(kelvin)

    @classmethod
    def luminance(cls, linear) -> "np.ndarray":
        """Relative luminance of linear Rec.709 light (ITU-R BT.709 weights).

        Parameters:
            linear: Linear RGB values, any shape ending in 3 or more channels
                (the first three are read).

        Returns:
            float64, the input's shape without its channel axis.
        """
        return super().luminance(linear)

    @classmethod
    def convert_i_to_l(cls, image):
        """Convert a high-bit-depth grayscale image to 8-bit 'L'.

        Scaled at the source's full scale, never truncated: a 16-bit mode
        (``I;16`` and its byte orders) is 0..65535 (÷257) whatever its values;
        a 32-bit integer one (``I``, which also holds what an older Pillow
        read a 16-bit file as) is read by its values -- 0..255 as they are,
        up to 65535 as 16-bit, above that as 32-bit (0..2**31-1, or 2**32-1
        unsigned). A float source is handed to :meth:`convert_f_to_l`, whose
        0..1 full scale this rule would flatten.

        Parameters:
            image (str/obj): An image or path to an image.

        Returns:
            (PIL.Image.Image) image in "L" mode.
        """
        im = cls.ensure_image(image)
        data = np.asarray(im)

        # Float data is the twin's job, and taking this name literally would
        # destroy it: 0..1 never exceeds 255, so it would skip the rescale and
        # round straight to 0/1. Dispatch on the dtype rather than trusting the
        # caller to have picked the matching entry point.
        if np.issubdtype(data.dtype, np.floating):
            return cls.convert_f_to_l(im)

        if data.dtype != np.uint8:
            full = cls._full_scale(im.mode, data)
            data = np.clip(data.astype(np.float64), 0, full) * (255.0 / full)
            data = np.clip(np.round(data), 0, 255).astype(np.uint8)

        return Image.fromarray(data, mode="L")

    @classmethod
    def convert_f_to_l(cls, image):
        """Convert a float grayscale image to 8-bit 'L', rescaling the unit range.

        The float twin of :meth:`convert_i_to_l`, and the same trap: Pillow
        implements "F" -> "L" as a truncation, so a map whose data lives in
        0..1 -- the float convention, and what an EXR/float-TIFF height or
        displacement map carries -- collapses to two values, everything below
        1.0 becoming 0. 0..1 is that convention's full scale exactly as
        0..65535 is the 16-bit one, so it maps onto the whole 0..255.

        Out-of-range data is CLAMPED, not normalized: dividing by the actual
        maximum would silently tonemap, changing every texel's meaning to make
        one bright one fit. A genuine HDR image that needs its range preserved
        wants :meth:`encode_hdr_for_web` (which keeps the scalar so a viewer
        can multiply it back), not an 8-bit delivery map.

        An integer source is handed to :meth:`convert_i_to_l`, whose full scale
        the 0..1 clamp here would drive to white.

        Parameters:
            image (str/obj): An image or path to an image.

        Returns:
            (PIL.Image.Image) image in "L" mode.
        """
        im = cls.ensure_image(image)
        data = np.asarray(im)

        # Integer data is the twin's job, and taking this name literally would
        # destroy it: the 0..1 clamp below sends every value >= 1 to white.
        # Dispatch on the dtype rather than trusting the caller to have picked
        # the matching entry point.
        if not np.issubdtype(data.dtype, np.floating):
            return cls.convert_i_to_l(im)

        return Image.fromarray(
            np.round(np.clip(data, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L"
        )

    @classmethod
    def pack_channels(
        cls,
        channel_files: dict[str, str | Image.Image],
        channels: list[str] = None,
        out_mode: str = None,
        fill_values: dict[str, int] = None,
        output_path: str = None,
        output_format: str = "PNG",
        grayscale_to_rgb: bool = False,
        invert_channels: list[str] = None,
        **kwargs,
    ) -> str | Image.Image:
        """Packs up to 4 grayscale images into R, G, B, A channels of a single image.

        Parameters:
            channel_files (dict): {"R": image, "G": image, "B": image, "A": image} (values can be None).
            channels (list): Channel order, default ["R","G","B","A"].
            out_mode (str): "RGB" or "RGBA". If None, uses "RGBA" if "A" present, else "RGB".
            fill_values (dict): The value each channel with no image stores,
                default 0 for RGB, 255 for A -- a map type's absent value is
                ``MapRegistry.absent_fills``.
            output_path (str): If given, saves image and returns path.
            output_format (str): The container for an *output_path* with no
                extension (``"png"``, ``"tga"``), appended to it; a path's own
                extension picks the container, as :meth:`save_image` does.
            grayscale_to_rgb (bool): If True and only one RGB channel is assigned,
                                    its image will be duplicated across R, G, B.
            invert_channels (list): Channels whose image is inverted (e.g.
                ["A"]); a fill is stored as given, never inverted.
            **kwargs: Additional arguments passed to PIL.Image.save (e.g., optimize=True).

        Returns:
            str | Image.Image: Output path if saving, else the PIL image object.
        """
        return super().pack_channels(
            channel_files,
            channels,
            out_mode,
            fill_values,
            output_path,
            output_format,
            grayscale_to_rgb,
            invert_channels,
            **kwargs,
        )

    @classmethod
    def pack_channel_into_alpha(
        cls,
        image: Union[str, Image.Image],
        alpha: Union[str, Image.Image],
        output_path: Optional[str] = None,
        invert_alpha: bool = False,
        resize_alpha: bool = True,
        preserve_existing_alpha: bool = False,
    ) -> str | Image.Image:
        """Packs a channel from the alpha source image into the alpha channel of the base image.

        Parameters:
            image (str | Image.Image): Base texture (albedo).
            alpha (str | Image.Image): Transparency map to pack into the alpha channel.
            output_path (str, optional): Output path. If None, returns the PIL Image object.
            invert_alpha (bool): Invert the alpha source before packing.
            resize_alpha (bool): Resize the alpha to match the base if needed.
            preserve_existing_alpha (bool): If True, multiply existing alpha with the new alpha.

        Returns:
            str | Image.Image: Path to the saved image or the PIL Image object.
        """
        return super().pack_channel_into_alpha(
            image,
            alpha,
            output_path,
            invert_alpha,
            resize_alpha,
            preserve_existing_alpha,
        )

    @classmethod
    def srgb_to_linear(cls, data):
        """Friendly wrapper: accepts PIL Image, numpy array, or list/tuple.

        - If Image: returns Image in the same mode (8-bit), converted to linear.
        - Otherwise: converts input to numpy, its scale read from its type
          (integers at full scale: uint16 0-65535, others 0-255; floats 0-1),
          applies sRGB->linear, returns numpy array float32 in [0,1].
        """
        return super().srgb_to_linear(data)

    @classmethod
    def linear_to_srgb(cls, data):
        """Friendly wrapper: accepts PIL Image, numpy array, or list/tuple.

        - If Image: returns Image in the same mode (8-bit), converted to sRGB.
        - Otherwise: expects data in [0,1], returns numpy array float32 in [0,1].
        """
        return super().linear_to_srgb(data)

    @classmethod
    def tonemap(
        cls, linear, operator: str = "aces_filmic", exposure: float = 1.0
    ) -> "np.ndarray":
        """Scene-linear light -> display-linear 0..1, as a viewer's tone map computes it.

        The result is linear display light, before the transfer function: pass
        it through :meth:`linear_to_srgb` for the encoded value a screen shows.

        Parameters:
            linear: Scene-linear Rec.709 values, any shape ending in 3 channels.
            operator: ``"aces_filmic"`` -- three.js ``ACESFilmicToneMapping``,
                the WebXR viewer's (Stephen Hill's fit of the ACES RRT + ODT,
                with three.js's ``/ 0.6`` exposure bias); ``"linear"`` -- a
                clip, no curve.
            exposure: Multiplies the input first (the renderer's
                ``toneMappingExposure``).

        Returns:
            float32 array of the input's shape, clipped to 0..1.

        Raises:
            ValueError: an unknown *operator*.
        """
        return super().tonemap(linear, operator, exposure)

    @classmethod
    def linear_to_oklab(cls, linear) -> "np.ndarray":
        """Linear sRGB -> OKLab (L lightness 0..1, a green-red, b blue-yellow).

        Bjorn Ottosson's perceptual space: distances and hue angles track what
        the eye sees, which is what a comparison of two renders' color wants.
        Chroma is ``hypot(a, b)``, hue ``atan2(b, a)``.

        Parameters:
            linear: Linear sRGB values, any shape ending in 3 channels.

        Returns:
            float32 array of the input's shape.
        """
        return super().linear_to_oklab(linear)

    @classmethod
    def resample_area(cls, array, size) -> "np.ndarray":
        """Resize float data by exact area averaging (a box filter by overlap).

        Each output cell is the overlap-weighted mean of the input cells it
        covers, so the image mean is kept and nothing rings: the right
        reduction for linear light (average the light, then display it).
        Meant for shrinking; enlarging repeats cells. A cell that a NaN or an
        infinite value is part of is NaN, and no other.

        Built, not adopted: Pillow's ``BOX`` filter matches it at a whole-number
        reduction but not at another (100x70 to 33x23: cells off by up to
        0.125 and the mean moved, measured), and it takes one float band at a
        time.

        Parameters:
            array: HxW or HxWxC numeric array (any channel count).
            size: ``(width, height)`` of the result.

        Returns:
            float32 array ``(height, width[, C])``.
        """
        return super().resample_area(array, size)

    @classmethod
    def sample_bilinear(cls, array, px, py) -> "np.ndarray":
        """*array* sampled at fractional pixel coordinates, bilinearly, edges clamped.

        Coordinates are pixel CENTERS: ``(0, 0)`` reads the first pixel exactly,
        ``(0.5, 0)`` halfway to its right neighbor.

        Parameters:
            array: HxW or HxWxC numeric array.
            px, py: Same-shaped arrays of x (column) and y (row) coordinates.

        Returns:
            The samples, *px*'s shape (plus C for a channeled array).

        Built, not adopted: SciPy's ``map_coordinates`` (order 1) does this, and
        SciPy is not a dependency of this package; numpy does it in a dozen
        lines.
        """
        return super().sample_bilinear(array, px, py)

    @classmethod
    def warp_quad(cls, array, corners, size, supersample=None) -> "np.ndarray":
        """Resample a quadrilateral of an image onto a rectangle (perspective rectify).

        Parameters:
            array: HxW or HxWxC numeric array.
            corners: The quad's corners -- top-left, top-right, bottom-right,
                bottom-left -- as ``(x, y)`` in pixel-edge coordinates ((0, 0) is
                the top-left corner of the top-left pixel).
            size: ``(width, height)`` of the result.
            supersample: Samples per output cell along each axis, averaged;
                ``None`` takes about one per input pixel the quad covers, so a
                large quad shrinks without aliasing.

        Returns:
            float32 array ``(height, width[, C])``; bilinear, edges clamped.

        Built, not adopted: Pillow's perspective ``transform`` samples one point
        per output pixel, so a shrinking warp aliases (a one-pixel checker taken
        from 512 to 30 pixels came out spread 0.17 around its 0.5 mean, against
        0.0005 here, measured), and it takes one float band at a time.
        """
        return super().warp_quad(array, corners, size, supersample)

    @classmethod
    def convert_scene_linear(
        cls, image, src, dst="scene-linear Rec.709-sRGB", bgr=False
    ):
        """Re-express linear light from one color space's primaries in another's.

        For renders made in a wide-gamut working space -- Maya renders in ACEScg
        by default, and so does what ``arnoldRenderToTexture`` writes -- whose
        consumers read linear Rec.709 (game engines, glTF viewers): left as is,
        an ACEScg pure red reads as (0.61, 0.07, 0.02) and every tint as less
        saturated than it is. White stays white in every space here.

        The spaces are Maya's default OCIO config's scene-linear ones, by their
        matrices to ACES2065-1 there: ``ACEScg``, ``ACES2065-1``,
        ``scene-linear Rec.709-sRGB``, ``scene-linear DCI-P3 D65``,
        ``scene-linear Rec.2020`` -- also under the names the ACES / OCIO v2
        configs give the same spaces (``ACES - ACEScg``, ``Utility - Linear -
        sRGB``, ``Linear Rec.709 (sRGB)``, ...) and every name and alias
        Blender 5.1's config does (``Linear Rec.709``, ``Linear DCI-P3 D65``,
        ``lin_rec709_srgb``, ``Linear ACEScg``, ...), case-insensitive. Nothing
        is clipped: a color outside *dst*'s gamut comes back with a negative
        component (ACEScg's pure red is (1.71, -0.13, -0.02) in Rec.709).

        Parameters:
            image: ``(..., C)`` array, ``C >= 3``; channels past the third
                (alpha) ride through untouched.
            src: The color space *image* is in.
            dst: The one to return it in. Default linear Rec.709 / sRGB primaries.
            bgr: The first three channels are B, G, R (OpenCV's order).

        Returns:
            A float copy in *dst* -- or *image* itself when the two spaces are
            the same one.

        Raises:
            KeyError: *src* or *dst* is not a known scene-linear space (a log or
                display encoding is not a matrix away from linear light).
        """
        return super().convert_scene_linear(image, src, dst, bgr)

    @classmethod
    def quantize_8bit(cls, unit):
        """Quantize values in 0..1 to uint8 by stochastic rounding.

        ``floor(v * 255 + r)`` with one uniform ``r`` per texel, shared by its
        channels and drawn from a fixed seed: unbiased, so a smooth gradient
        keeps its mean instead of terracing into contour bands; a value already
        on a code stays exactly on it; the grain left is at most half a code
        and has no color; and the same input always gives the same bytes.
        Measured on a production room's lightmaps at 2K, rounding to nearest
        terraced the walls' gradients into contour bands 0.5-1% apart.

        Parameters:
            unit: ``(..., C)`` values in 0..1, channels last (an ``(H, W, C)``
                image or a flat ``(N, C)`` pixel buffer).

        Returns:
            uint8 array of the same shape.
        """
        return super().quantize_8bit(unit)

    #: The floor of an HDR image's 8-bit web divisor, as a percentile of its lit
    #: values: the divisor is the image's peak, never below this percentile and
    #: never above :attr:`HDR_WEB_HEADROOM` times it. blendertk's
    #: ``encode_for_web`` encodes through the same :meth:`encode_hdr_pixels_for_web`
    #: (Blender ships no cv2, so only the file I/O is its own).
    HDR_WEB_PERCENTILE = 99.5

    #: How far above :attr:`HDR_WEB_PERCENTILE` an HDR image's web divisor may
    #: reach for its peak. A lit pool keeps its highlight exactly; one wild texel
    #: (a firefly) cannot stretch the divisor and coarsen every mid-tone -- at 4x
    #: the mid-tones keep about 2.5 screen codes per lightmap code, dithered
    #: (measured on production rooms, 2026-10-17).
    HDR_WEB_HEADROOM = 4.0

    @classmethod
    def encode_hdr_pixels_for_web(cls, rgb, percentile=None):
        """Encode linear HDR pixels as 8-bit sRGB codes for the web, and their scalar.

        The divisor is the pixels' peak, held between :attr:`HDR_WEB_PERCENTILE`
        of their lit values and :attr:`HDR_WEB_HEADROOM` times that: a lit pool
        keeps its highlight exactly, and one wild texel cannot stretch the
        divisor and coarsen every mid-tone. Measured on production rooms,
        dividing by the percentile itself clipped the backsplash and floor
        pools flat (58-68 screen codes off); the peak brings every highlight
        within 2 codes and the PNGs come out 1-11% smaller. A texel still past
        full scale is scaled down whole, so its hue survives. The scalar is
        returned so a viewer multiplies it back (the ``lightmaps``
        manifest's per-material ``intensity``: decoded sRGB times the scalar).

        The 8-bit step is stochastic rounding (:meth:`quantize_8bit`): unbiased,
        so a smooth wall keeps its gradient instead of terracing into contour
        bands. Non-finite texels (a renderer's fireflies) encode as 0.

        The pixel half of :meth:`encode_hdr_for_web`, for a host that reads and
        writes images itself (Blender has no cv2).

        Parameters:
            rgb: ``(..., 3)`` linear float pixels, channels last (an ``(H, W, 3)``
                image or a flat ``(N, 3)`` buffer; extra channels are dropped).
                The channels are treated alike, so BGR works as well as RGB.
            percentile: Divide by this percentile of the lit values instead
                (the encode before 2026-10-17). Default: the peak, as above.

        Returns:
            ``(codes, scalar)`` -- uint8 ``(..., 3)``, and the value to multiply
            the decoded color by to recover linear intensity.
        """
        return super().encode_hdr_pixels_for_web(rgb, percentile)

    @classmethod
    def encode_hdr_for_web(cls, path, percentile=None):
        """Encode a linear-float HDR image (EXR/HDR) as sRGB PNG bytes for the web.

        The pixels go through :meth:`encode_hdr_pixels_for_web` (the divisor,
        the clip, the dither); this reads and writes them with cv2.

        Reads with :meth:`cv2_read` (any path), NOT :meth:`load_image` -- that path
        clips to 0-1 and quantizes to 8-bit (its docstring says so), which would
        destroy exactly the range this normalization exists to keep.

        Parameters:
            path: An EXR/HDR file (any float image cv2 can read works).
            percentile: See :meth:`encode_hdr_pixels_for_web` (default: the peak).

        Returns:
            ``(png_bytes, scalar)`` -- multiply the decoded color by ``scalar`` to
            recover linear intensity.

        Raises:
            ImportError: cv2 unavailable (it is the only float-image reader here).
            ValueError: the file could not be read as an image.
        """
        return super().encode_hdr_for_web(path, percentile)

    @classmethod
    def encode_hdr_radiance(cls, path) -> bytes:
        """Encode a linear-float HDR image (EXR/HDR) as Radiance ``.hdr`` bytes.

        The lossless-in-range sibling of :meth:`encode_hdr_for_web`, for an
        image whose whole range is the point -- an environment map, where a
        light is fifty times its walls and an 8-bit encode would clip exactly
        what a reflection shows. RGBE: three 8-bit mantissas over a shared
        exponent, run-length encoded, which three.js' ``RGBELoader`` and every
        HDR tool read. Values stay as stored (linear; whatever color space
        and unit the file is in); alpha is dropped, as are non-finite values
        and negatives, which RGBE cannot express.

        Parameters:
            path: An EXR/HDR file (any float image cv2 can read works).

        Returns:
            The Radiance file's bytes.

        Raises:
            ImportError: cv2 unavailable (it is the only float-image reader here).
            ValueError: the file could not be read or encoded.
        """
        return super().encode_hdr_radiance(path)

    @classmethod
    def encode_hdr_radiance_pixels(cls, rgb) -> bytes:
        """Encode linear-float RGB pixels as Radiance ``.hdr`` bytes.

        The in-memory form of :meth:`encode_hdr_radiance`, for an image a
        process made rather than read (a reflection probe's highlight layer).

        Parameters:
            rgb: ``(height, width, 3)`` (or ``(height, width)``) linear floats,
                RGB, rows top-down.

        Returns:
            The Radiance file's bytes.

        Raises:
            ImportError: cv2 unavailable (its Radiance codec writes the bytes).
            ValueError: the pixels could not be encoded.
        """
        return super().encode_hdr_radiance_pixels(rgb)

    #: The largest finite half float: OpenEXR's 16-bit pixel type holds no
    #: more, and writes a value past it as infinity (the bakers'
    #: ``LightmapBaker.HALF_FLOAT_MAX``, which clamp a lightmap to it).
    HALF_FLOAT_MAX = 65504.0

    @classmethod
    def sound_texels(
        cls, image: "np.ndarray", mask: Optional["np.ndarray"] = None
    ) -> "np.ndarray":
        """Bool mask of the texels of a light map that hold light a map can keep.

        A renderer answers a point it cannot shade (a sliver's edge, the inside
        of another surface) with infinity, no number, or one of 1e38. That is no
        light: a map's clean-up fills such a texel from its neighbors, as one
        nothing was rendered on. Where more texels are past the ceiling
        (:attr:`HALF_FLOAT_MAX`) than under it, the light itself is too strong:
        those are kept, for the caller to tell.

        Parameters:
            image: HxWxC float array, linear.
            mask: HxW truthy mask of the texels to answer for. Default: all.
        """
        import numpy as np

        values = np.asarray(image)
        finite = np.isfinite(values).all(axis=-1)
        within = finite if mask is None else finite & np.asarray(mask).astype(bool)
        sound = within & (values < cls.HALF_FLOAT_MAX).all(axis=-1)
        return sound if 2 * int(sound.sum()) >= int(within.sum()) else within

    @classmethod
    def encode_hdr_exr(cls, path) -> bytes:
        """Encode a linear-float HDR image (EXR/HDR) as OpenEXR bytes.

        The form an environment map ships in: an image whose whole range is
        the point, where a light is fifty times its walls and an 8-bit encode
        (:meth:`encode_hdr_for_web`) would clip exactly what a reflection
        shows. One flavor whatever wrote the source: RGB, half float (a value
        past 65504 is held there), scanlines, ZIP -- the flavor every OpenEXR
        reader takes, and the one HDR image a ``.usdz`` package takes. Values
        stay as stored (linear; whatever color
        space and unit the file is in); alpha is dropped, and non-finite and
        negative values, which are no radiance, become zero.

        Parameters:
            path: An EXR/HDR file (any float image cv2 can read works).

        Returns:
            The OpenEXR file's bytes.

        Raises:
            ImportError: cv2 unavailable (it is the only float-image codec here).
            ValueError: the file could not be read or encoded.
        """
        return super().encode_hdr_exr(path)

    @classmethod
    def encode_hdr_exr_pixels(cls, rgb) -> bytes:
        """Encode linear-float RGB pixels as OpenEXR bytes.

        The in-memory form of :meth:`encode_hdr_exr`, for an image a process
        made rather than read (a reflection probe with its lights drawn in).

        Parameters:
            rgb: ``(height, width, 3)`` (or ``(height, width)``) linear floats,
                RGB, rows top-down.

        Returns:
            The OpenEXR file's bytes.

        Raises:
            ImportError: cv2 unavailable (its OpenEXR codec writes the bytes).
            ValueError: the pixels could not be encoded.
        """
        return super().encode_hdr_exr_pixels(rgb)

    @classmethod
    def generate_mipmaps(
        cls,
        image: Union[str, Image.Image],
        normal_map: bool = False,
        alpha_is_transparency: bool = False,
    ) -> List[Image.Image]:
        """Generate a mipmap chain for an image.

        Note: PIL's writers (including DDS) cannot embed mip chains in a file;
        this returns the chain for callers that hand the levels to an external
        codec (see :meth:`register_dds_codec`).

        Parameters:
            image (str | PIL.Image.Image): The input image.
            normal_map (bool): Each level is resampled as a normal map,
                renormalized (:meth:`resize_image`).
            alpha_is_transparency (bool): The alpha is a cutout's coverage:
                each level fills the color under its holes first
                (:meth:`resize_image`).

        Returns:
            list[PIL.Image.Image]: ``[base, half, quarter, …]`` down to 1px on
            the shorter side. The base level is a copy of the input.
        """
        base = cls.ensure_image(image).copy()
        chain = [base]

        while min(base.size) > 1:
            base = cls.resize_image(
                base,
                max(base.size[0] // 2, 1),
                max(base.size[1] // 2, 1),
                normal_map,
                alpha_is_transparency,
            )
            chain.append(base)

        return chain

    @classmethod
    def depalettize_image(cls, image: Image.Image) -> Image.Image:
        """Converts a paletted image (Mode P) to RGB or RGBA.

        Parameters:
            image (PIL.Image.Image): The input image.

        Returns:
            PIL.Image.Image: The converted image (RGB or RGBA).
        """
        if image.mode == "P":
            # Check if the palette has transparency
            if "transparency" in image.info:
                return image.convert("RGBA")
            else:
                return image.convert("RGB")
        elif image.mode == "PA":
            return image.convert("RGBA")
        return image

    @classmethod
    def is_image_constant(
        cls, image: Union[str, PILImage.Image], tolerance: int = 0
    ) -> Tuple[bool, Optional[Tuple[int, ...]]]:
        """Check if an image is constant color.

        Parameters:
            image: Path to image or PIL Image object.
            tolerance: Max difference between min/max values per channel (0-255).

        Returns:
            Tuple of (is_constant, color_value).
            color_value is a tuple of channel values (e.g. (255, 0, 0) for red).

        Raises:
            Whatever :meth:`ensure_image` raises for an image it cannot read.
        """
        img = cls.ensure_image(image)
        extrema = img.getextrema()

        # Handle single channel (L) vs multi-channel (RGB/RGBA)
        # Single channel returns (min, max)
        # Multi-channel returns [(min, max), (min, max), ...]
        if extrema and isinstance(extrema[0], (int, float)):
            extrema = [extrema]

        color = []
        for min_val, max_val in extrema:
            if (max_val - min_val) > tolerance:
                return False, None
            color.append(int((min_val + max_val) / 2))
        return True, tuple(color)

    @classmethod
    def get_base_texture_name(
        cls,
        filepath_or_filename: str,
        prefix: str = "",
        suffix: str = "",
    ) -> str:
        """Extracts the base texture name from a filename or path,
        removing known suffixes (e.g., _normal, _roughness).

        A facade over :meth:`MapFactory.get_base_texture_name`, which owns the
        implementation: what counts as a map suffix is the texture engine's
        taxonomy, not a general image rule. Kept here because callers reach it
        on ``ImgUtils`` (and subclasses of it). They were twins once, and
        drifted: only the factory dropped the UDIM/UV-tile token first, so a
        tiled filename produced two base names depending on the entry point.

        Logic: ``MapRegistry.split_map_suffix`` (which composes the tile split
        with ``get_suffix_strip_pattern`` — the SSoT) decides what a suffix is:
        - Delimited suffixes (``MapRegistry.SEPARATORS``): case-insensitive at
          any length (``_ao``, ``-ao``, ``.ao``).
        - Attached suffixes: must start with a capital letter preceded by a
          lowercase one (``brickAO``, ``mat_SpecularGloss``), at EVERY alias
          length — so ordinary words and model numbers aren't misread as maps.

        Parameters:
            filepath_or_filename (str): A texture path or name.
            prefix (str): Optional user-defined prefix to strip from the resolved base
                (case-insensitive). Lets callers safely re-apply it without producing
                e.g. ``Mat_Mat_brick`` when the source filename already had ``Mat_``.
            suffix (str): Optional user-defined suffix to strip from the resolved base.

        Returns:
            str: The base name without map-type suffix, with any configured user prefix/suffix removed.
        """
        # Deferred, and one of the two upward edges left here: the texture engine
        # imports ImgUtils at module load, so a top-level import would be a
        # cycle, and a generic ImgUtils consumer should not pay for the map
        # taxonomy.
        from pythontk.core_utils.engines.textures.map_factory import MapFactory

        return MapFactory.get_base_texture_name(
            filepath_or_filename, prefix=prefix, suffix=suffix
        )

    @classmethod
    def extract_channels(
        cls,
        image_path: Union[str, "Image.Image"],
        channel_config: Dict[str, Dict[str, Any]],
        output_dir: str = None,
        base_name: str = None,
        save: bool = True,
        **kwargs,
    ) -> Dict[str, Union[str, "Image.Image"]]:
        """Generic channel extraction utility.

        Extracts specific channels (or combinations like 'RGB') from an image,
        optionally processes them (invert), and saves them.

        Parameters:
            image_path (str | Image.Image): Source image path or object.
            channel_config (dict): Mapping of source channel to configuration.
                Keys: 'R', 'G', 'B', 'A', 'RGB', 'L'.
                Values (dict):
                    - 'suffix' (str): Output filename suffix (e.g. '_AO').
                    - 'invert' (bool, optional): Whether to invert the result.
                    - 'default' (int, optional): Default value (0-255) if channel missing.
            output_dir (str, optional): Output directory. If None, uses source directory
                (an in-memory image has none: pass one, or ``save=False``).
            base_name (str, optional): Base name for output files. If None, derived from image path.
            save (bool): Whether to save to disk. Defaults to True.
            **kwargs: Additional arguments for Image.save().
                - ext (str): The extension, which picks the container
                  (default: *output_format*, else "png").
                - output_format (str): The container when *ext* is not given.

        Returns:
            Dict[str, str | Image.Image]: Dictionary mapping source channel keys to
            the resulting file path (if save=True) or PIL Image object (if save=False).

        Raises:
            ValueError: An in-memory image to save with no ``output_dir`` (never
                the process's current directory).
        """
        return super().extract_channels(
            image_path, channel_config, output_dir, base_name, save, **kwargs
        )

    @classmethod
    def detect_normal_map_format(
        cls,
        image: Union[str, "Image.Image"],
        threshold: float = 0.25,
        min_gradient_std: float = 1.0,
    ) -> Optional[str]:
        """Detects if a normal map is OpenGL (Y+) or DirectX (Y-) based on surface integrability.

        Theory:
        If a normal map represents a continuous height field H over image
        coordinates (x = column, y = row, row increasing DOWNWARD):
        Red channel   R ~ -dH/dx              (both formats)
        Green channel G ~ +dH/dy (OpenGL)     (image top = V max, so the
                      Y-up green component equals the row-down derivative)
                      G ~ -dH/dy (DirectX)

        Cross derivatives of a real height field are equal
        (d²H/dxdy = d²H/dydx), therefore:
        corr(dR/dy, dG/dx) < 0  -> OpenGL
        corr(dR/dy, dG/dx) > 0  -> DirectX
        (Verified against a labeled real-world OpenGL map: r = -0.19.)

        Measured behavior (synthetic height fields x {clean, JPEG q40-70,
        quarter-res}, 42 cases): 40 correct, 2 indeterminate, 0 wrong-sign.
        Non-normal inputs (photographs, random noise, flat fills, OBJECT-space
        normals) all fall below the threshold and return None rather than
        guessing.

        How strong the evidence is varies far more by map than "|r| ~ 0.64-0.95"
        once suggested here: measured across four real production OpenGL bakes,
        |r| ranges 0.19 to 0.77. Deep, high-contrast relief lands near the top
        (a turret bake: 0.77); shallow relief over a large neutral field lands
        near the bottom (a 4096 hook/pin bake: 0.19) and legitimately abstains
        at the default threshold. The SIGN was correct in all four, which is
        what the statistic is really good for -- it is much better at "not
        backwards" than at "confident".

        Known blind spot: the statistic measures the RELATIVE handedness of the
        two channels, so it cannot tell "G is inverted" from "R is inverted". A
        map whose RED channel was flipped (an X- bake, or a mirrored-UV export)
        reports the opposite convention with full confidence. So a caller that
        must name a map's ABSOLUTE convention ranks filename evidence first
        (:meth:`MapFactory.detect_normal_map_format`'s normal handler), while
        one that needs only the relative handedness -- the UV transfer, which
        turns X and Y with each island -- ranks this first
        (:meth:`UvTransfer.normal_convention`).

        Parameters:
            image (str | PIL.Image.Image): Input normal map.
            threshold (float): Correlation magnitude required to call a format.
                0.25 is empirically conservative — small biases on near-flat
                inputs (e.g. baked maps with large neutral backgrounds) can
                still produce |r| around 0.1, so anything looser is noise.
            min_gradient_std (float): Per-channel gradient std-dev floor
                (8-bit units). When both dR/dy and dG/dx are below this floor
                the image is effectively flat and correlation is meaningless;
                returns None rather than emitting a confident-looking guess.

        Returns:
            str | None: "OpenGL", "DirectX", or None if indeterminate.
        """
        return super().detect_normal_map_format(image, threshold, min_gradient_std)


# --------------------------------------------------------------------------------------------

if __name__ == "__main__":
    pass

# --------------------------------------------------------------------------------------------
# Notes
# --------------------------------------------------------------------------------------------

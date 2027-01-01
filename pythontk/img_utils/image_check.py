# !/usr/bin/python
# coding=utf-8
"""``ImageCheck``: whether two pictures are the same for a purpose, where not, and by how much.

A bake made again, a texture converted or packed, a panel drawn by another build: each asks the same
question of its result, and this is the one place it is answered.

A difference is read at three sizes: the pixel alone, a spot 5 across and an area 15 across (and along
lines 15 long, where seams lie), each by the mean of what it holds, so that grain, dither and an
encoder's ripple cancel while a wrong label, a lost shadow or a faint wash of color stays. The wider it
is, the less it may be off: a limit of 3 allows 15 on one pixel, 3 over a spot and 1 over an area, as
the eye weighs small and wide (Piper's law) and as grain averages out. So one number, 0 to 100 (black
against white), is the whole tolerance (:class:`ImageLimits`).

What is wrong everywhere for one reason (blank, turned over, moved, channels swapped, encoded twice,
brighter) is one issue, and what is left once that is undone is judged as usual. Each other place is one
spot of the report.

What it does not say: whether two renderers light a scene alike, which is a question of areas, not of
pixels. Nor does it see banding (each band averages out), or something both small and faint: a one-pixel
edge a tenth lighter. :meth:`ImageLimits.exact` misses nothing.

Built, not adopted: on 400 pairs of a known answer FLIP, SSIM, pixelmatch and a limit by pixel (OpenImageIO's
``idiff``) told harmless from wrong less well, each at the limit that suits it best, and none names a place or
a reason; CIEDE2000 is no space, so an area's differences cannot be averaged in it.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.img_utils._image_causes import Change, ImageCauses
from pythontk.img_utils._image_places import ImagePlaces
from pythontk.img_utils._img_utils import ImgUtils
from pythontk.img_utils.image_report import ImageLimits, ImageReport

Picture = Union[str, "os.PathLike[str]", "Image.Image", np.ndarray]


class ImageCheck(HelpMixin):
    """A picture, read once, to hold any number of changed ones to (:meth:`compare`).

    Parameters:
        original: A file, a Pillow image or an array (rows, columns, channels), read by
            :meth:`ImgUtils.read_values`: integers at their type's full scale, floats as they are.
        by: ``"eye"``: as a person sees it (OKLab). ``"number"``: the stored values, each channel for
            itself: normal, packed and height maps, a round trip.
        linear: The values are light, not a screen's: a bake, a render before its display transform.
            ``None``: an EXR or HDR file is (:meth:`ImgUtils.holds_light`).
        white: With *linear*, the light that shows as white. ``None``: the original's 99.5th percentile.
        mask: The pixels that count (rows, columns), those not 0: a lightmap's covered texels. A
            picture's alpha is no part of it.
        alpha_is_transparency: The alpha says how much of the color shows. Off, it is one more channel,
            and color counts wherever it lies.

    Raises:
        ValueError: No picture, a mask of another size, a *white* of 0 or less, or floats past 1 to be read
            by eye with *linear* unsaid.

    Example:
        >>> black = np.zeros((32, 32, 3), np.uint8)
        >>> spot = black.copy(); spot[8:12, 8:12] = 255
        >>> print(ImageCheck(black).compare(spot).issues[0].location)
        (6, 6)
    """

    READINGS = ("eye", "number")
    #: The light a screen's black gives off in the room, sRGB's own viewing glare. OKLab alone calls one
    #: 8-bit step at black a difference of 6.7; with it a step of gray is 0.25 to 0.43 everywhere.
    GLARE = np.float32(0.01)
    #: What makes black against white 100, by eye.
    SCALE = np.float32(100 / (np.cbrt(1.01) - np.cbrt(0.01)))
    #: The width a limit is stated for, in pixels, and how many of those the widest area read is across.
    SPOT, WIDE = 5, 3
    #: What a line one pixel wide counts beside a square of as many: an encoder's ripple runs along edges.
    LINE = np.float32(0.5)
    #: The least part of what lies past the limit that a cause must explain, the least of the picture, in
    #: percent, that must lie past it before one is looked for, and the fewest pixels that say anything of a whole.
    EXPLAINS, SPREAD, ENOUGH = 0.8, 2.0, 64
    #: Rows judged at a time, for memory's sake, and how many such strips at once.
    ROWS, THREADS = 128, min(8, os.cpu_count() or 1)
    #: What a picture of a difference shows where one of the two is no number.
    NO_NUMBER = (255, 0, 255)

    def __init__(
        self,
        original: Picture,
        by: str = "eye",
        linear: Optional[bool] = None,
        white: Optional[float] = None,
        mask: Optional[Picture] = None,
        alpha_is_transparency: bool = False,
    ):
        if by not in self.READINGS:
            raise ValueError(f"A picture is read by {' or by '.join(self.READINGS)}, not by {by!r}.")
        if white is not None and not white > 0:
            raise ValueError(f"A white of {white:g} shows nothing.")
        self.by, self.alpha_is_transparency, self._told = by, alpha_is_transparency, linear
        self.values = ImgUtils.read_values(original)
        self.linear = self._is_light(original, self.values, "The original", linear)
        self.mask = None if mask is None else self._mask(mask)
        self.white = 1.0
        if self.linear:
            self.white = self._brightest() if white is None else float(white)

    # ---------------------------------------------------------------- what is read
    def _is_light(self, source: Picture, values: np.ndarray, who: str, linear: Optional[bool]) -> bool:
        """By number any value is read as it is, so none has to be one a screen shows."""
        return ImgUtils.holds_light(source, values if self.by == "eye" else None, linear, who)

    def _mask(self, mask: Picture) -> np.ndarray:
        values = ImgUtils.read_values(mask)
        held = (values[..., : 3 if values.shape[2] >= 3 else 1] != 0).any(axis=2)
        if held.shape != self.values.shape[:2]:
            (h, w), (rows, cols) = held.shape, self.values.shape[:2]
            raise ValueError(f"The mask is {w} x {h}, the original {cols} x {rows}.")
        return held

    def _brightest(self) -> float:
        light = ImgUtils.luminance(self._colors(self.values, 3))
        light = light[np.isfinite(light) if self.mask is None else self.mask & np.isfinite(light)]
        light = np.maximum(light, 0)
        if not light.any():
            return 1.0
        white = float(np.percentile(light, ImgUtils.HDR_WEB_PERCENTILE))
        lit = light[light > white]
        # Where all up to there is under a thousandth of the light, that is the noise of a map lit in a few places.
        if (lit.size >= self.ENOUGH or not white) and light.sum() - lit.sum() < 1e-3 * light.sum():
            white = float(np.percentile(lit, ImgUtils.HDR_WEB_PERCENTILE))
        return white

    @staticmethod
    def _colors(values: np.ndarray, channels: int) -> np.ndarray:
        """The color of *values* without its alpha, a gray one repeated to *channels*."""
        return values[..., :3] if values.shape[2] >= 3 else values[..., :1].repeat(channels, axis=2)

    @classmethod
    def seen(cls, light: np.ndarray) -> np.ndarray:
        """Linear light, white at 1, as a person sees it on a screen: how light, how red (or green) and how
        yellow (or blue). The distance between two is how different they look: black and white are 100 apart."""
        return ImgUtils.linear_to_oklab(np.asarray(light, np.float32) + cls.GLARE) * cls.SCALE

    def _coordinates(self, values: np.ndarray, channels: int, alpha: bool) -> np.ndarray:
        """*values* as numbers whose distance is the difference, 0 to 100."""
        color = self._colors(values, channels)
        if self.by == "eye":
            out = self.seen(color / np.float32(self.white) if self.linear else self._light(color))
        else:
            out = color * np.float32(100 / self.white)
        if not alpha:
            return out
        shown = values[..., -1:] if values.shape[2] in (2, 4) else np.ones(values.shape[:2] + (1,), np.float32)
        return np.concatenate([out * shown if self.alpha_is_transparency else out, shown * 100], axis=2)

    @staticmethod
    def _light(color: np.ndarray) -> np.ndarray:
        """A screen's values as light. Those past its black and white go on as they are, never cut off."""
        light, shown = ImgUtils.srgb_to_linear(color), np.clip(color, 0, 1)
        return light if np.array_equal(shown, color) else light + (color - shown)

    # ---------------------------------------------------------------- the difference
    def _length(self, d: np.ndarray) -> np.ndarray:
        """By eye the distance; by number the worst channel."""
        return np.sqrt(np.einsum("ijk,ijk->ij", d, d)) if self.by == "eye" else np.abs(d).max(axis=2)

    @staticmethod
    def _sums(a: np.ndarray, reach: int, step: int = 1, axes: Tuple[int, ...] = (0, 1)) -> np.ndarray:
        """The sum over each pixel and its *reach* neighbors to either side, *step* apart, along each of *axes*."""
        for axis in axes:
            n, out = a.shape[axis], a.copy()
            for k in range(step, min(reach * step, n - 1) + 1, step):
                low, high = [slice(None)] * a.ndim, [slice(None)] * a.ndim
                low[axis], high[axis] = slice(0, n - k), slice(k, n)
                out[tuple(low)] += a[tuple(high)]
                out[tuple(high)] += a[tuple(low)]
            a = out
        return a

    def _off(self, d: np.ndarray, held: np.ndarray, exact: bool) -> np.ndarray:
        """How far off each pixel is, below 0 where it is darker: the most that it alone, its spot, a line
        or an area says of it.

        A sum over n pixels counts as ``|sum| / sqrt(n)``: the mean, times the width. A line or an area
        counts for no more at a pixel than the five about it show, so a fault keeps its outline.
        """
        d = d if held.all() else d * held[..., None]
        out, total = self._length(d), d
        if not exact:
            count, near, wide = held.astype(np.float32), self.SPOT // 2, self.WIDE // 2

            def far(total, n, axes, weight):
                mean = self._length(total) / np.maximum(n, 1)
                over = np.maximum(self._sums(n, wide, self.SPOT, axes), 1)
                whole = self._length(self._sums(total, wide, self.SPOT, axes)) / over
                np.maximum(out, np.minimum(whole, mean) * np.sqrt(over) * weight, out=out)

            for axis in (0, 1):
                total, n = self._sums(d, near, axes=(axis,)), self._sums(count, near, axes=(axis,))
                far(total, n, (axis,), self.LINE)
            total, n = self._sums(total, near, axes=(0,)), self._sums(n, near, axes=(0,))
            np.maximum(out, self._length(total) / np.sqrt(np.maximum(n, 1)), out=out)
            far(total, n, (0, 1), 1.0)
            out /= self.SPOT
        lighter = total[..., 0] if self.by == "eye" else total.sum(axis=2)
        return np.copysign(np.minimum(out, 100.0) * held, lighter)

    def _map(
        self, original: np.ndarray, changed: np.ndarray, recolored: Change, held: np.ndarray, limit: float, most: float
    ) -> Optional[np.ndarray]:
        """:meth:`_off` over the whole picture, some strips at a time, and only where the two differ; ``None``
        once more than *most* pixels lie past *limit*."""
        rows, cols = original.shape[:2]
        exact = limit == 0
        edge = 0 if exact else self.SPOT * self.WIDE // 2
        both = (original, changed)
        alpha = any(v.shape[2] in (2, 4) and v[..., -1].min() < 1 for v in both)
        channels = 3 if self.by == "eye" or max(v.shape[2] for v in both) >= 3 else 1
        out, past = np.zeros((rows, cols), np.float32), [0]

        def read(top: int) -> None:
            if sum(past) > most:
                return
            end = min(rows, top + self.ROWS)
            strip = slice(max(0, top - edge), min(rows, end + edge))
            a, b = recolored(original[strip]), changed[strip]
            apart = np.flatnonzero((a != b).any(axis=(0, 2))) if a.shape == b.shape else np.arange(cols)
            if not apart.size:
                return
            reach = 2 * edge  # as far as a difference shows, and as far about there as is read
            part = slice(max(0, int(apart[0]) - reach), int(apart[-1]) + 1 + reach)
            a, b = (self._coordinates(v[:, part], channels, alpha) for v in (a, b))
            off = self._off(b - a, held[strip, part], exact)[top - strip.start :][: end - top]
            out[top:end, part] = off
            past.append(int((np.abs(off) > limit).sum()))

        tops = range(0, rows, self.ROWS)
        with ThreadPoolExecutor(self.THREADS) as pool:  # from all over it: a reason that does not hold is dropped early
            list(pool.map(read, [top for first in range(4) for top in tops[first::4]]))
        return None if sum(past) > most else out

    # ---------------------------------------------------------------- the answer
    def compare(self, changed: Picture, limits: Optional[ImageLimits] = None, reason: bool = True) -> ImageReport:
        """Whether *changed* is the same picture as the original.

        Parameters:
            changed: Read as the original is.
            limits: What may be off by how much; :class:`ImageLimits` by default.
            reason: Look for the one reason for all of it. Off, it is told by its places alone, in about half
                the time.

        Raises:
            ValueError: One is light and the other a screen's values, or as the class says.
        """
        limits, values, told = limits or ImageLimits(), ImgUtils.read_values(changed), self._told
        if told is None and self.linear and not isinstance(changed, (str, os.PathLike)):
            told = True  # an array has no format of its own to say so
        if self._is_light(changed, values, "The changed picture", told) != self.linear:
            kinds = ("light", "a screen's values")[:: 1 if self.linear else -1]
            raise ValueError(
                f"The original holds {kinds[0]}, the changed picture {kinds[1]}: make them one kind, or say what "
                "both are (linear=True or False)."
            )
        original, mask = self.values, self.mask
        sizes = (original.shape[1::-1], values.shape[1::-1])
        report = ImageReport(limits, sizes, 0, 0, 0, None, None, None, [], None)
        if not report.alike:
            turned = reason and sizes[0] == sizes[1][::-1]  # and only that makes them one
            return (turned and self._explained(original, values, mask, report)) or report
        small = tuple(map(min, *sizes))
        original, values = self._shrunk(original, small), self._shrunk(values, small)
        if mask is not None and mask.shape[1::-1] != small:
            mask = self._shrunk(mask[..., None].astype(np.float32), small)[..., 0] > 0.999
        report = self._judged(original, values, mask, limits)._replace(sizes=sizes)
        allowed = 100.0 if limits.share is None else limits.share
        if reason and report.compared >= self.ENOUGH and (report.share or 0) > max(allowed, self.SPREAD):
            report = self._explained(original, values, mask, report) or report
        return report._replace(spots=ImagePlaces.placed(report.spots, small, sizes[1]))

    @staticmethod
    def _shrunk(values: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        return values if values.shape[1::-1] == tuple(size) else ImgUtils.resample_area(values, size)

    def _explained(self, original, values, mask, before: ImageReport) -> Optional[ImageReport]:
        """*before* with the one cause of most of it, and the places left once that is undone."""
        limits = before.limits
        if limits.off is None or limits.off >= 100:  # nothing lies past it, whatever is undone
            return None
        causes = ImageCauses(self.by, self.linear, self.white)
        blank = causes.blank(original, values, mask) if before.compared else None
        if blank:
            return before._replace(cause=blank, spots=[])
        most = (1 - self.EXPLAINS) * (100.0 if before.share is None else before.share)
        for cause, placed, recolored, held in causes.likely(original, values, mask):
            if self._hopeless(placed, values, recolored, held, limits.off, most):
                continue
            after = self._judged(placed, values, held, limits, most, recolored)
            if after is None or not after.compared:
                continue
            if not before.compared:
                before = after._replace(sizes=before.sizes, off=None, share=None, map=None)
            return before._replace(cause=cause, spots=after.spots)
        return None

    def _hopeless(self, original, values, recolored: Change, held, limit: float, most: float) -> bool:
        """Whether clearly more than *most* percent lies past *limit*, by some pixels from all over: one that
        alone is off by the width of a spot times the limit does, whatever lies about it."""
        step = max(1, max(held.shape) // 256) | 1  # odd, so that it falls in step with no pattern of 2, 4 or 8
        few = (slice(None, None, step),) * 2
        a, b, held = recolored(original[few]), values[few], held[few]
        if a.shape != b.shape or not held.any():
            return False
        with np.errstate(invalid="ignore"):  # what is no number is not past it
            a, b = (self._coordinates(v, 3, self.alpha_is_transparency) for v in (a, b))
            return 100.0 * float((self._length(b - a)[held] > self.SPOT * limit).mean()) > most + 2

    def _judged(
        self, original, values, mask, limits: ImageLimits, most: float = 100.0, recolored: Change = lambda v: v
    ) -> Optional[ImageReport]:
        """What two pictures of one size differ by, the *original* first *recolored*; ``None`` where more than
        *most* percent of it does."""
        known, told = self._real(original), self._real(values)
        counted = np.ones(known.shape, bool) if mask is None else mask
        held, lost = known & told & counted, (known != told) & counted
        if not (known.all() and told.all()):
            original, values = (np.nan_to_num(v, nan=0, posinf=0, neginf=0) for v in (original, values))
        size, compared, torn = original.shape[1::-1], int(held.sum()), bool(lost.any())
        broken, unknown = (int((lost & v).sum()) if torn else 0 for v in (known, told))
        signed = np.zeros(known.shape, np.float32) if torn else None
        off, share, spots = None, None, []
        if limits.off is not None and compared:
            signed = self._map(original, values, recolored, held, limits.off, most / 100 * compared)
            if signed is None:
                return None
            by = np.abs(signed)
            past = by > limits.off
            off, share = float(by.max()), 100.0 * float(past.sum()) / compared
            if share:
                reach = 0 if limits.off == 0 else self.SPOT // 2
                spots = ImagePlaces.of(by, past, original, values, recolored, held, reach)
        if torn:
            signed[lost] = np.nan
        return ImageReport(limits, (size, size), compared, broken, unknown, off, share, None, spots, signed)

    @staticmethod
    def _real(values: np.ndarray) -> np.ndarray:
        """The pixels that are a finite number in every channel."""
        if np.isfinite(values.sum()):  # so all are, and quickly told
            return np.ones(values.shape[:2], bool)
        return np.isfinite(values).all(axis=2)

    # ---------------------------------------------------------------- the picture
    def picture(self, report: ImageReport, places: int = 20) -> "Image.Image":
        """The original gray and dim, what is past the limit over it, and the worst *places* of the report
        boxed: from yellow (at the limit) to red (five times it) where the changed picture is lighter or of
        another color, from cyan to blue where it is darker, magenta where one of the two is no number."""
        values = self.values if report.map is None else self._shrunk(self.values, report.map.shape[1::-1])
        drawn = np.empty(values.shape[:2] + (3,), np.uint8)
        for top in range(0, len(drawn), self.ROWS):
            rows = slice(top, top + self.ROWS)
            off = None if report.map is None else report.map[rows]
            drawn[rows] = self._drawn(values[rows], off, report.limits.off or 0.0)
        image = Image.fromarray(drawn)
        draw = ImageDraw.Draw(image)
        placed = report.cause is None or report.cause.code not in ("flipped", "turned")  # else they lie elsewhere
        for spot in ImagePlaces.placed(report.spots[: places if placed else 0], report.sizes[1], image.size):
            x0, y0, x1, y1 = spot.box
            draw.rectangle((x0 - 4, y0 - 4, x1 + 3, y1 + 3), outline=(255, 255, 255), width=max(1, max(image.size) // 1000))
        return image

    def _drawn(self, values: np.ndarray, off: Optional[np.ndarray], limit: float) -> np.ndarray:
        """Some rows of :meth:`picture`, *off* what its map holds of them."""
        color = np.nan_to_num(self._colors(values, 3), nan=0, posinf=0, neginf=0)
        color = ImgUtils.linear_to_srgb(color / self.white) if self.linear else color
        gray = (np.clip(ImgUtils.luminance(color), 0, 1) * 0.45 + 0.05).astype(np.float32)
        out = np.repeat(gray[..., None], 3, axis=2)
        if off is not None:
            past = np.abs(off) > limit
            heat = np.clip((np.abs(off[past]) - limit) / max(4 * limit, 1.0), 0, 1)
            lit = (~np.signbit(off[past])).astype(np.float32)
            out[past] = np.stack([lit, 0.85 * (1 - heat), 1 - lit], axis=-1)
            out[np.isnan(off)] = np.float32(self.NO_NUMBER) / 255
        return (out * 255 + 0.5).astype(np.uint8)

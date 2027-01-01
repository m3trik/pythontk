# !/usr/bin/python
# coding=utf-8
"""What can be wrong with a whole picture for one reason, and which of it a changed picture shows:
the half of :class:`~pythontk.img_utils.image_check.ImageCheck` that names a cause."""

from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np

from pythontk.img_utils._img_utils import ImgUtils
from pythontk.img_utils.image_report import ImageCause, _ImageReportInternal

Change = Callable[[np.ndarray], np.ndarray]


class ImageCauses:
    """The changes of a whole picture that are tried on an original.

    Parameters:
        by: ``"eye"`` or ``"number"``, as the check reads.
        linear: The values are light, not a screen's.
        white: The light that shows as white.
    """

    #: The most pixels a ratio is read from: of a larger picture, some of each row and column.
    ENOUGH = 2**18

    def __init__(self, by: str, linear: bool, white: float):
        self.by, self.linear, self.white = by, linear, white

    def likely(
        self, original: np.ndarray, changed: np.ndarray, mask: Optional[np.ndarray], most: int = 2
    ) -> Iterator[Tuple[ImageCause, np.ndarray, Change, np.ndarray]]:
        """The *most* changes that bring *original* nearest to *changed*, the nearest first: what each is
        called, the original with its pixels where it puts them, what it does to their color, and the pixels
        it still speaks for."""
        whole = np.ones(original.shape[:2], bool) if mask is None else mask
        colors = min(original.shape[2], changed.shape[2], 3)
        step = max(1, max(changed.shape[:2]) // 256)
        few = (slice(None, None, step),) * 2
        found = []
        for cause, place, color in self._changes(original, changed, mask):
            moved, held = place(original), place(whole)
            if moved.shape[:2] != changed.shape[:2] or not held[few].any():
                continue
            gap = np.abs(color(moved[few])[..., :colors] - changed[few][..., :colors]).mean(axis=2)[held[few]]
            found.append((float(np.nan_to_num(gap, nan=0, posinf=0, neginf=0).mean()), len(found), cause, place, color))
        for _, _, cause, place, color in sorted(found, key=lambda entry: entry[:2])[:most]:
            yield cause, place(original), color, place(whole)

    @staticmethod
    def blank(original: np.ndarray, changed: np.ndarray, mask: Optional[np.ndarray]) -> Optional[ImageCause]:
        """The cause, where *changed* is one color and *original* is not."""

        def even(values: np.ndarray) -> bool:
            for step in (max(1, max(values.shape[:2]) // 64), 1):  # a few first: most are not
                few = (slice(None, None, step),) * 2
                held = values[few].reshape(-1, values.shape[2]) if mask is None else values[few][mask[few]]
                if len(held) and (held != held[0]).any():
                    return False
            return True

        if not even(changed) or even(original):
            return None
        shown = changed[0, 0] if mask is None else changed[mask][0]
        return ImageCause("blank", f"It is blank, all {_ImageReportInternal.color(shown)}; the original is not.")

    def _changes(self, a: np.ndarray, b: np.ndarray, mask) -> Iterator[Tuple[ImageCause, Change, Change]]:
        """Each change tried: its name, and what it does to where an original's pixels are and to their color."""
        level = a.shape[:2] == b.shape[:2]
        if level:
            yield ImageCause("flipped", "It is upside down."), lambda v: v[::-1], self._same
            yield ImageCause("flipped", "It is mirrored left to right."), lambda v: v[:, ::-1], self._same
            yield ImageCause("turned", "It is turned half way round."), lambda v: v[::-1, ::-1], self._same
        yield ImageCause("turned", "It is turned a quarter to the left."), lambda v: np.rot90(v, 1), self._same
        yield ImageCause("turned", "It is turned a quarter to the right."), lambda v: np.rot90(v, -1), self._same
        if not level:
            return
        dx, dy = self._offset(a, b)
        if dx or dy:
            ways = ((dx, "right" if dx > 0 else "left"), (dy, "down" if dy > 0 else "up"))
            said = " and ".join(f"{abs(n)} pixel{'' if abs(n) == 1 else 's'} {way}" for n, way in ways if n)
            yield ImageCause("moved", f"All of it is moved {said}."), lambda v: self._moved(v, dx, dy), self._same
        for cause, change in self._recolored(a, b, mask):
            yield cause, self._same, self._on_color(change)

    @staticmethod
    def _same(values: np.ndarray) -> np.ndarray:
        return values

    @staticmethod
    def _on_color(change: Change) -> Change:
        """*change* on a picture's color, its alpha left alone."""

        def changed(v):
            n = 3 if v.shape[2] >= 3 else 1
            return np.concatenate([change(v[..., :n]), v[..., n:]], axis=2).astype(np.float32, copy=False)

        return changed

    def _recolored(self, a: np.ndarray, b: np.ndarray, mask) -> Iterator[Tuple[ImageCause, Change]]:
        if min(a.shape[2], b.shape[2]) >= 3:
            for order in ((2, 1, 0), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1)):
                held = ", ".join("RGB"[i] for i in order)
                said = f"Its channels are in another order: red, green and blue hold the original's {held}."
                yield ImageCause("channels", said), lambda v, o=order: v[..., list(o)]
            for name, turn in zip(("red", "green", "blue"), np.eye(3, dtype=np.float32)[: 0 if self.linear else 3]):
                other = " (a normal map of the other convention)" if name == "green" else ""
                said = f"Its {name} channel is inverted{other}."
                yield ImageCause("inverted", said), lambda v, t=turn: v * (1 - 2 * t) + t
        if not self.linear:
            yield ImageCause("inverted", "It is a negative of the original."), lambda v: 1 - v
        once_more = "It holds the original's values encoded for a screen once more (linear read as sRGB)."
        yield ImageCause("encoded", once_more), ImgUtils.linear_to_srgb
        taken_off = "It holds the original's values with the screen's encoding taken off (sRGB read as linear)."
        yield ImageCause("encoded", taken_off), ImgUtils.srgb_to_linear
        number, ratio = _ImageReportInternal.number, self._ratio(a, b, mask)
        if ratio is None:
            return
        if ratio.max() / ratio.min() < 1.02:
            ratio = np.median(ratio, keepdims=True)
            said = f"{number(ratio[0])} times " + ("the original's values" if self.by == "number" else "as bright")
            cause = ImageCause("brightness", f"All of it is {said}.")
        else:
            said = ", ".join(map(number, ratio))
            cause = ImageCause("tint", f"All of it is tinted: red, green and blue are {said} times the original's.")
        if self._as_light:
            yield cause, lambda v: ImgUtils.linear_to_srgb(ImgUtils.srgb_to_linear(v) * ratio)
        else:
            yield cause, lambda v: v * ratio

    @property
    def _as_light(self) -> bool:
        """Whether a screen's values are multiplied as the light they show."""
        return self.by == "eye" and not self.linear

    def _ratio(self, a: np.ndarray, b: np.ndarray, mask) -> Optional[np.ndarray]:
        """How many times the original's light (by number: its values) each channel holds."""
        n = 3 if min(a.shape[2], b.shape[2]) >= 3 else 1
        few = (slice(None, None, max(1, int((a.shape[0] * a.shape[1] / self.ENOUGH) ** 0.5))),) * 2
        a, b, mask = a[few], b[few], None if mask is None else mask[few]
        out = []
        for i in range(n):
            x, y = a[..., i], b[..., i]
            if self._as_light:
                x, y = ImgUtils.srgb_to_linear(x), ImgUtils.srgb_to_linear(y)
            told = np.isfinite(x) & np.isfinite(y) & (x > 0.02 * self.white) & (y > 0)
            if not self.linear:
                told &= (x < 0.98) & (y < 0.98)
            if mask is not None:
                told &= mask
            if told.sum() < 16:
                return None
            out.append(float(np.median(y[told] / x[told])))
        return np.asarray(out, np.float32)

    @staticmethod
    def _moved(v: np.ndarray, dx: int, dy: int) -> np.ndarray:
        """*v* moved by whole pixels, 0 where nothing came."""
        out, (h, w) = np.zeros_like(v), v.shape[:2]
        came = v[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
        out[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)] = came
        return out

    @staticmethod
    def _offset(a: np.ndarray, b: np.ndarray) -> Tuple[int, int]:
        """How far *b* is moved from *a*, in whole pixels: phase correlation of both made small, then of the
        moves that could give its answer the one that fits best."""
        gray = (v[..., :3] @ np.full(min(v.shape[2], 3), 1 / min(v.shape[2], 3), np.float32) for v in (a, b))
        x, y = (v if np.isfinite(v.sum()) else np.nan_to_num(v, nan=0, posinf=0, neginf=0) for v in gray)
        h, w = x.shape
        f = max(1, -(-max(h, w) // 1024))
        rows, cols = h // f, w // f
        if min(rows, cols) < 8:
            return 0, 0
        u, v = (c[: rows * f, : cols * f].reshape(rows, f, cols, f).mean(axis=(1, 3)) for c in (x, y))
        cross = np.fft.rfft2(v - v.mean()) * np.conj(np.fft.rfft2(u - u.mean()))
        peaks = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-12), s=u.shape)
        down, across = (int(p - n if p > n // 2 else p) for p, n in zip(divmod(int(peaks.argmax()), cols), (rows, cols)))
        fits: List[Tuple[float, int, int, int]] = []
        for dy in range(down * f - f + 1, down * f + f):
            for dx in range(across * f - f + 1, across * f + f):
                if abs(dy) < h // 2 and abs(dx) < w // 2:
                    p = x[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)][::f, ::f]
                    q = y[max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)][::f, ::f]
                    fits.append((float(np.abs(p - q).mean()), abs(dx) + abs(dy), dx, dy))
        return min(fits)[2:] if fits else (0, 0)

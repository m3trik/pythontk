# !/usr/bin/python
# coding=utf-8
"""Where two pictures differ, as places: the half of :class:`~pythontk.img_utils.image_check.ImageCheck`
that turns the pixels past a limit into spots a person can look at."""

import math
from typing import List, Tuple

import numpy as np

from pythontk.img_utils._image_causes import Change
from pythontk.img_utils.image_report import ImageSpot


class ImagePlaces:
    """The pixels past a limit, near ones as one place, on a grid of at most 256 cells a side."""

    @staticmethod
    def _numbered(filled: np.ndarray) -> np.ndarray:
        """Each filled cell's place, by number: cells within two of each other are one place."""
        number = np.full([n + 4 for n in filled.shape], filled.size)
        inner, place = number[2:-2, 2:-2], np.arange(int(filled.sum()))
        while True:  # each takes the lowest number near it, and that one's own, until none changes
            inner[filled] = place
            low = number
            for axis in (0, 1):
                low = np.minimum.reduce([np.roll(low, k, axis) for k in range(-2, 3)])
            lower = low[2:-2, 2:-2][filled]
            lower = lower[lower]
            if (lower == place).all():
                return np.unique(place, return_inverse=True)[1]
            place = lower

    @classmethod
    def of(cls, off, past, original, values, recolored: Change, held, reach: int) -> List[ImageSpot]:
        """The places, the worst first.

        Parameters:
            off: How far off each pixel is.
            past: Which of them count.
            original, values: The two pictures, for the colors a place is told by.
            recolored: What the original's color is changed by first.
            held: The pixels compared.
            reach: How far about a place's worst pixel its color is read.
        """
        h, w = past.shape
        cell = max(1, -(-max(h, w) // 256))
        rows, cols = -(-h // cell), -(-w // cell)
        if (rows * cell, cols * cell) != (h, w):
            past, off = (np.pad(v, ((0, rows * cell - h), (0, cols * cell - w))) for v in (past, off))
        cells = past.reshape(rows, cell, cols, cell)
        count = cells.sum(axis=(1, 3))
        y, x = np.nonzero(count)
        place = cls._numbered(count > 0)
        down, across = cells.any(axis=3)[y, :, x], cells.any(axis=1)[y, x]
        box = np.array([[w, h, 0, 0]] * (int(place.max()) + 1))
        np.minimum.at(box[:, 0], place, x * cell + across.argmax(1))
        np.minimum.at(box[:, 1], place, y * cell + down.argmax(1))
        np.maximum.at(box[:, 2], place, (x + 1) * cell - across[:, ::-1].argmax(1))
        np.maximum.at(box[:, 3], place, (y + 1) * cell - down[:, ::-1].argmax(1))
        pixels = np.bincount(place, count[y, x])
        peaks = off.reshape(rows, cell, cols, cell).max(axis=(1, 3))[y, x]
        order = np.lexsort((-peaks, place))
        out = []
        for top in order[np.flatnonzero(np.r_[True, np.diff(place[order]) != 0])]:  # each place's worst cell
            top_y, top_x, n = y[top] * cell, x[top] * cell, place[top]
            dy, dx = divmod(int(off[top_y : top_y + cell, top_x : top_x + cell].argmax()), cell)
            at_y, at_x = int(top_y + dy), int(top_x + dx)
            near = tuple(slice(max(0, v - reach), v + reach + 1) for v in (at_y, at_x))
            colors = (v[held[near]].mean(axis=0) for v in (recolored(original[near]), values[near]))
            was, now = (tuple(round(float(c), 4) for c in color) for color in colors)
            out.append(ImageSpot(tuple(map(int, box[n])), (at_x, at_y), float(peaks[top]), int(pixels[n]), was, now))
        return sorted(out, key=lambda spot: -spot.off)

    @staticmethod
    def placed(spots: List[ImageSpot], size: Tuple[int, int], other: Tuple[int, int]) -> List[ImageSpot]:
        """*spots* of a picture of *size* where they lie on one of *other* size."""
        if size == other:
            return spots
        x, y = (large / small for large, small in zip(other, size))
        out = []
        for spot in spots:
            (x0, y0, x1, y1), (across, down) = spot.box, spot.at
            box = (int(x0 * x), int(y0 * y), math.ceil(x1 * x), math.ceil(y1 * y))
            out.append(spot._replace(box=box, at=(int((across + 0.5) * x), int((down + 0.5) * y))))
        return out

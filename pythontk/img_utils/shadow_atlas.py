# !/usr/bin/python
# coding=utf-8
"""One atlas per shadow-rig type: equal cells, a tile rewritten in place.

The lightmap baker packs maps of *varying* size by area (a squarified treemap,
:meth:`ImgUtils.compute_atlas_layout`); shadow tiles are fixed squares — the
projected rig's canvas is absorbed by the plane's scale and a horizon map's
block is a fixed grid — so a plain grid of equal cells is both optimal and
stable: adding a rig appends a cell, and recalculating one rewrites its texels
without moving anyone else's rect. Rects follow the lightmap convention
(``[scaleX, scaleY, offsetX, offsetY]``, bottom-left origin) and reuse the
same inset / snap helpers, so an engine applies them exactly as it applies a
lightmap's ``scaleOffset``. Pure numpy: both DCC twins (one of them without
PIL) composite with it.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.file_dependencies import FileDependencies
from pythontk.str_utils._str_utils import StrUtils

__all__ = ["ShadowAtlas", "ShadowTileKind"]

Rect = Tuple[float, float, float, float]
PixelRect = Tuple[int, int, int, int]  # (row0, row1, col0, col1), half-open, top-down
#: A host's read of one stamp of a plane: ``read(name, default)``, the default
#: where the plane does not carry it.
StampReader = Callable[..., Any]


class ShadowTileKind(NamedTuple):
    """One kind of image a shadow plane packs, and the stamps the plane
    carries it under. The names are saved data: a scene holds them, so none is
    ever renamed."""

    #: What a message calls the image.
    label: str
    #: What its own file is named past its rig's base (:meth:`file_name`).
    suffix: str
    #: The atlas's file name, where it is free.
    file: str
    #: Stamp: the plane's own image, by file name.
    texture: str
    #: Stamp: the atlas the plane samples, by file name; empty while unpacked.
    atlas: str
    #: Stamps: the tile's published rect (``scaleX, scaleY, offsetX, offsetY``).
    rect: Tuple[str, str, str, str]
    #: Stamps: the tile's texels (``row0, row1, col0, col1``), which a redrawn
    #: image is written back into with no repack.
    pixels: Tuple[str, str, str, str]
    #: A reader fetches this image by TEXEL, never filtered, so its rect is
    #: never inset: the gutter that protects a filtered read's taps would
    #: shift every address.
    exact: bool = False

    def file_name(self, base: str) -> str:
        """The file name of the image of a rig named *base*
        (``ShadowRecord.rig_base``), what no file name can hold replaced: a
        ``:`` silently wrote the image into a stream of another file."""
        name = f"{base}{self.suffix}.png".replace("/", "_").replace("\\", "_")
        return StrUtils.to_legal_filename(name, "_")

    @property
    def ends(self) -> Tuple[str, str]:
        """How the names of its files end, less the extension: a plane's own
        image, and an atlas. A reader knows a map by it, so it stays last."""
        return self.suffix, f"_{os.path.splitext(self.file)[0].rpartition('_')[2]}"

    def is_atlas(self, path: Optional[str]) -> bool:
        """Whether *path* is called as an atlas of this kind is, one that took a
        number included (:meth:`ShadowAtlas.unnumbered`)."""
        return ShadowAtlas.unnumbered(path or "").lower() == self.file

    def pack(
        self, tiles: Dict[str, np.ndarray], gutter: Optional[int] = None
    ) -> Tuple[np.ndarray, Dict[str, Rect], Dict[str, PixelRect]]:
        """:meth:`ShadowAtlas.pack` of *tiles* of this kind, in their order;
        *gutter* (:attr:`ShadowAtlas.GUTTER` when None) counts only where the
        image is filtered (:attr:`exact`)."""
        gutter = ShadowAtlas.GUTTER if gutter is None else int(gutter)
        return ShadowAtlas.pack(
            tiles, gutter=0 if self.exact else gutter, order=list(tiles)
        )

    def atlas_of(self, read: StampReader) -> str:
        """The file name of the atlas the plane *read* reads samples; ``""``
        while it is not packed."""
        return str(read(self.atlas, "") or "")

    def rect_of(self, read: StampReader) -> List[float]:
        """The plane's published rect, the whole image when unstamped."""
        return [
            round(float(read(name, default)), 6)
            for name, default in zip(self.rect, ShadowAtlas.WHOLE)
        ]

    def pixels_of(self, read: StampReader) -> PixelRect:
        """The texels the plane's tile was packed into, zeros when unstamped."""
        return tuple(int(read(name, 0) or 0) for name in self.pixels)

    def atlas_size(self, read: StampReader) -> Tuple[int, int]:
        """``(width, height)`` of the atlas the plane was packed into, which its
        rect and its texels state between them, whatever the gutter was."""
        row0, row1, col0, col1 = self.pixels_of(read)
        scale_x, scale_y, offset_x, offset_y = self.rect_of(read)
        width = (col1 + col0) / (scale_x + 2 * offset_x)
        height = (row1 + row0) / (2 - scale_y - 2 * offset_y)
        return round(width), round(height)

    def size_of(self, read: StampReader) -> Optional[int]:
        """The width in texels a packed plane's image has to keep, since it is
        written back into its rect with no repack; None while unpacked."""
        _row0, _row1, col0, col1 = self.pixels_of(read)
        return (col1 - col0) or None if self.atlas_of(read) else None

    def packed(self, texture: str, atlas: str, rect: Rect, pixels: PixelRect) -> Dict[str, Any]:
        """The stamps of a plane whose image *texture* sits in *atlas* (paths
        or file names) at *rect* / *pixels* (:meth:`pack`), by name."""
        return {
            self.texture: FileDependencies.file_name(texture),
            self.atlas: FileDependencies.file_name(atlas),
            **{name: float(value) for name, value in zip(self.rect, rect)},
            **{name: int(value) for name, value in zip(self.pixels, pixels)},
        }

    def cleared(self) -> Dict[str, Any]:
        """The stamps of a plane taken out of the atlas: its own image, whole."""
        return {self.atlas: "", **dict(zip(self.rect, ShadowAtlas.WHOLE))}


class ShadowAtlas:
    """Grid-pack equal shadow tiles into one RGBA atlas (module doc)."""

    #: Texels of gutter inset on every side of a published rect.
    GUTTER = 2
    #: The rect of a tile that is its whole image.
    WHOLE: Rect = (1.0, 1.0, 0.0, 0.0)
    #: What a plane packs, by the rig type that draws it
    #: (``ShadowRecord.RIG_TYPES``): its silhouette, and its horizon map.
    KINDS: Dict[str, ShadowTileKind] = {
        "projected": ShadowTileKind(
            label="silhouette",
            suffix="_shadow",
            file="shadow_atlas_projected.png",
            texture="silhouetteTexture",
            atlas="atlasTexture",
            rect=("atlasScaleX", "atlasScaleY", "atlasOffsetX", "atlasOffsetY"),
            pixels=("atlasRow0", "atlasRow1", "atlasCol0", "atlasCol1"),
        ),
        "horizon": ShadowTileKind(
            label="horizon map",
            suffix="_horizon",
            file="shadow_atlas_horizon.png",
            texture="horizonTexture",
            atlas="horizonAtlas",
            rect=("horizonScaleX", "horizonScaleY", "horizonOffsetX", "horizonOffsetY"),
            pixels=("horizonRow0", "horizonRow1", "horizonCol0", "horizonCol1"),
            exact=True,
        ),
    }

    @classmethod
    def _parts(cls, path: str) -> List[str]:
        """The file name of *path* as ``[stem, number, end, number behind it,
        extension]``, each ``""`` where it has none."""
        ends = "|".join(dict.fromkeys(end for tile in cls.KINDS.values() for end in tile.ends))
        spelled = rf"(.*?)(_\d+)?(?:({ends})(_\d+)?)?(\.\w+)?"
        found = re.fullmatch(spelled, FileDependencies.file_name(path), re.IGNORECASE | re.DOTALL)
        return [part or "" for part in found.groups()]

    @classmethod
    def end_of(cls, path: str) -> str:
        """The end the file name of *path* tells its kind by
        (:attr:`ShadowTileKind.ends`), ``""`` for one that has none: a number the
        name takes goes before it."""
        _stem, _number, end, behind, _extension = cls._parts(path)
        return "" if behind else end

    @classmethod
    def unnumbered(cls, path: str) -> str:
        """The file name of *path* less the ``_<k>`` it took
        (``FileDependencies.free_path``): before its end, or behind it, where
        released versions put one."""
        stem, number, end, behind, extension = cls._parts(path)
        return "".join((stem, number if behind else "", end, extension))

    @classmethod
    def stamp_of(cls, path: str) -> str:
        """The stamp a plane names the image called as *path* is by: of an atlas
        (:attr:`ShadowTileKind.atlas`) or of an image of its own
        (:attr:`ShadowTileKind.texture`); ``""`` where the name tells neither."""
        for tile in cls.KINDS.values():
            if tile.is_atlas(path):
                return tile.atlas
            if cls.end_of(path).lower() == tile.suffix:
                return tile.texture
        return ""

    @classmethod
    def sampled(cls, read: StampReader) -> Dict[str, str]:
        """``{kind: atlas file name}`` of the atlases a plane samples now."""
        names = {kind: tile.atlas_of(read) for kind, tile in cls.KINDS.items()}
        return {kind: name for kind, name in names.items() if name}

    @staticmethod
    def grid(count: int, cell: Sequence[int]) -> Tuple[int, int, Tuple[int, int]]:
        """``(cols, rows, (width, height))`` of the atlas holding *count*
        cells of ``cell = (w, h)`` texels, as square a grid as the count
        allows."""
        n = max(int(count), 1)
        cols = int(math.ceil(math.sqrt(n)))
        rows = int(math.ceil(n / cols))
        w, h = int(cell[0]), int(cell[1])
        return cols, rows, (cols * w, rows * h)

    @classmethod
    def cell_pixel_rect(
        cls, index: int, cols: int, cell: Sequence[int], tile: Sequence[int]
    ) -> PixelRect:
        """Pixel rect of the tile ``tile = (w, h)`` sitting at the top-left of
        cell *index* in a *cols*-wide grid of ``cell``-sized cells."""
        c, r = int(index) % int(cols), int(index) // int(cols)
        cw, ch = int(cell[0]), int(cell[1])
        tw, th = int(tile[0]), int(tile[1])
        return r * ch, r * ch + th, c * cw, c * cw + tw

    @staticmethod
    def uv_rect(pixel_rect: PixelRect, atlas_size: Sequence[int]) -> Rect:
        """The bottom-left ``scaleOffset`` of a top-down pixel rect — the
        same arithmetic :meth:`ImgUtils.snap_atlas_rects` publishes."""
        row0, row1, col0, col1 = pixel_rect
        w, h = float(atlas_size[0]), float(atlas_size[1])
        return ((col1 - col0) / w, (row1 - row0) / h, col0 / w, 1.0 - row1 / h)

    @classmethod
    def pack(
        cls,
        tiles: Dict[str, np.ndarray],
        *,
        gutter: int = GUTTER,
        cell: Optional[Sequence[int]] = None,
        order: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Rect], Dict[str, PixelRect]]:
        """Composite *tiles* into one atlas.

        Parameters:
            tiles: ``{name: (h, w, 4) uint8}``; tiles may differ in size, the
                cell is the largest (or *cell*).
            gutter: Texels inset on every side of the published rect so
                bilinear taps and mips never read a neighbor.
            cell: ``(w, h)`` cell size override.
            order: Cell order; sorted names when None, so the same set packs
                the same way every time.

        Returns:
            ``(atlas, rects, pixel_rects)`` — the ``uint8`` RGBA atlas, the
            published (inset) ``scaleOffset`` per name, and each tile's
            placement rect for :meth:`write_tile`.
        """
        from pythontk.img_utils._img_utils import ImgUtils

        if not tiles:
            raise ValueError("ShadowAtlas.pack: no tiles.")
        names = list(order) if order is not None else sorted(tiles)
        arrays = {n: cls._rgba(tiles[n]) for n in names}
        if cell is None:
            cell = (
                max(a.shape[1] for a in arrays.values()),
                max(a.shape[0] for a in arrays.values()),
            )
        cols, rows, size = cls.grid(len(names), cell)
        atlas = cls.blank(size)
        rects: Dict[str, Rect] = {}
        pixel_rects: Dict[str, PixelRect] = {}
        for i, name in enumerate(names):
            tile = arrays[name]
            # The rect below is sized from the TILE but placed at the CELL's
            # origin, so a tile wider or taller than the cell silently writes
            # over its neighbors' cells and publishes a rect spanning them.
            # write_tile's own size guard cannot catch that: the rect it
            # checks against was just derived from this tile's shape. Only an
            # explicit `cell=` can get here -- the computed default is the max.
            if tile.shape[1] > cell[0] or tile.shape[0] > cell[1]:
                raise ValueError(
                    f"ShadowAtlas.pack: tile {name!r} is "
                    f"{tile.shape[1]}x{tile.shape[0]}, larger than the cell "
                    f"{cell[0]}x{cell[1]}."
                )
            prect = cls.cell_pixel_rect(i, cols, cell, (tile.shape[1], tile.shape[0]))
            cls.write_tile(atlas, prect, tile)
            pixel_rects[name] = prect
            rects[name] = ImgUtils.inset_atlas_rects(
                [cls.uv_rect(prect, size)], size, gutter
            )[0]
        return atlas, rects, pixel_rects

    @staticmethod
    def blank(size: Sequence[int]) -> np.ndarray:
        """An empty atlas of *size* (``(width, height)``)."""
        return np.zeros((int(size[1]), int(size[0]), 4), dtype=np.uint8)

    @staticmethod
    def write_tile(atlas: np.ndarray, pixel_rect: PixelRect, tile: np.ndarray) -> None:
        """Rewrite one tile in place (Recalculate): the tile must match the
        rect it was packed into."""
        row0, row1, col0, col1 = pixel_rect
        t = ShadowAtlas._rgba(tile)
        if t.shape[0] != row1 - row0 or t.shape[1] != col1 - col0:
            raise ValueError(
                f"ShadowAtlas.write_tile: tile {t.shape[1]}×{t.shape[0]} does not fit "
                f"its rect {col1 - col0}×{row1 - row0}."
            )
        atlas[row0:row1, col0:col1] = t

    @staticmethod
    def _rgba(tile: np.ndarray) -> np.ndarray:
        arr = np.asarray(tile)
        if arr.ndim == 2:
            arr = np.dstack([np.zeros_like(arr)] * 3 + [arr])
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise ValueError(
                "ShadowAtlas: tiles must be (h, w, 4) RGBA or (h, w) alpha."
            )
        if arr.size == 0:
            # Checked before the reduction below: arr.max() on an empty array
            # raises numpy's "zero-size array to reduction" instead of the
            # clear error this helper's contract promises.
            raise ValueError(
                f"ShadowAtlas: tile is empty ({arr.shape[1]}x{arr.shape[0]})."
            )
        if arr.dtype != np.uint8:
            # The observed peak picks the range; the DTYPE only picks the
            # divisor once the values are provably wider than 8-bit. Reducing
            # from the dtype unconditionally would take an int64 tile holding
            # 0-255 -- what `np.zeros(..., dtype=int)` gives a caller building
            # one from plain Python ints -- straight to black.
            peak = float(arr.max())
            if peak <= 1.0:
                scale = 255.0  # normalized floats, and boolean masks
            elif peak > 255.0 and np.issubdtype(arr.dtype, np.integer):
                # Genuinely wide: divide by the dtype's range, not by the
                # peak, or a DIM 16-bit tile is wrongly brightened to full.
                # This is the case that used to scale by 1.0 and clip, so a
                # uint16 tile came out pure white.
                scale = 255.0 / float(np.iinfo(arr.dtype).max)
            else:
                scale = 1.0  # already 8-bit valued, whatever the container
            arr = np.clip(np.rint(np.asarray(arr, dtype=float) * scale), 0, 255).astype(
                np.uint8
            )
        return arr

    @classmethod
    def uv_corners(cls, rect: Rect) -> List[Tuple[float, float]]:
        """The four UV corners ``(u, v)`` of a plane whose unit UVs are
        remapped into *rect*: ``(0,0), (1,0), (1,1), (0,1)`` → ``uv * scale +
        offset``."""
        sx, sy, ox, oy = rect
        return [(ox, oy), (ox + sx, oy), (ox + sx, oy + sy), (ox, oy + sy)]

    @staticmethod
    def remap_uv(uv: Sequence[float], old: Rect, new: Rect) -> Tuple[float, float]:
        """A corner *uv* of a plane whose unit UVs were remapped into *old*,
        remapped into *new* instead (:meth:`uv_corners`): moved between two
        atlases, or back to its own whole image, with no drift, since a corner
        is snapped to the unit square on the way."""
        unit = (
            round((float(uv[i]) - old[2 + i]) / old[i]) if old[i] else 0 for i in range(2)
        )
        return tuple(float(new[2 + i] + u * new[i]) for i, u in enumerate(unit))

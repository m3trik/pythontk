# !/usr/bin/python
# coding=utf-8
"""Whose the image files of a scene's shadow rigs are, asked in one place.

A shadow rig draws PNGs into a texture folder every scene of a project shares,
and a plane may read one another scene drew (a Save As copy, an import, a
reference) or one another plane reads too (a copied rig). :class:`ShadowImages`
is the only way a rig's image is written over or deleted: where
:meth:`~ShadowImages.may_write` says no, what has to be drawn goes to a new file
the plane then reads (:meth:`~ShadowImages.take_in`).
"""

import functools
import os
from typing import Any, Callable, Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple, Type

from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.file_dependencies import FileDependencies
from pythontk.file_utils.pending_files import PendingFiles
from pythontk.img_utils.shadow_atlas import PixelRect, ShadowAtlas
from pythontk.str_utils._str_utils import StrUtils

__all__ = ["ShadowImages"]

_KINDS = tuple(ShadowAtlas.KINDS)


class _Moves:
    """The copies a :meth:`ShadowImages.take_in` makes and which planes read them.

    Parameters:
        over: The stamps naming the images that are drawn over, which no two
            planes share.
        planes: The planes, by key, that leave an image of another folder.
    """

    def __init__(self, over: Iterable[str], planes: Iterable[Hashable]) -> None:
        self.over, self.planes = set(over), set(planes)
        #: ``{plane: {stamp: the copy it reads}}``.
        self.reads: Dict[Hashable, Dict[str, str]] = {}
        #: The copies, by plane, of an image that held what was drawn for it.
        self.drawn: Set[Tuple[Hashable, str]] = set()
        #: ``{(held, image): [(a copy of it, the texels taken in that copy)]}``.
        self.copies: Dict[Tuple[bool, str], List[Tuple[str, List[Optional[PixelRect]]]]] = {}

    @property
    def made(self) -> List[str]:
        """Every copy, each once."""
        return [copy for copies in self.copies.values() for copy, _taken in copies]


class ShadowImages:
    """The images the shadow planes of a scene read, as they stand when an action
    begins, and which of them it may write over or delete.

    Parameters:
        rigs: The host's ``ShadowRig`` class (a ``ShadowRigBase``).
    """

    def __init__(self, rigs: Type[Any]) -> None:
        self.rigs, self.host, self.written = rigs, rigs.HOST, rigs._written()
        self.placed = self.written.located
        #: The scene's texture folder, or the error that says it has none.
        self.folder, self.homeless = "", None
        try:
            self.folder = self.host.texture_dir().replace("\\", "/")
        except ValueError as error:
            self.homeless = error
        self.planes: Dict[Hashable, Any] = {}
        #: ``{plane: {the stamp that names an image: its path}}``.
        self.reads: Dict[Hashable, Dict[str, str]] = {}
        # ``{image: {(plane, stamp): the texels it shows}}``.
        self._readers: Dict[str, Dict[Tuple[Hashable, str], Optional[PixelRect]]] = {}
        for plane in rigs._planes():
            self.reread(plane)

    def reread(self, plane: Any) -> None:
        """Read again what *plane* reads, as its stamps and material say now."""
        key, reads, shown = self.host.key(plane), self.rigs._reads(plane), self.rigs._shown(plane)
        self.planes[key] = plane
        if shown and self.placed(shown) not in map(self.placed, reads.values()):
            reads[""] = shown  # an atlas it left, which its material still shows
        self._enter(key, reads)

    def _enter(self, key: Hashable, reads: Dict[str, str]) -> None:
        """Note that the plane *key* reads *reads*, by the stamp naming each."""
        for name, path in self.reads.get(key, {}).items():
            self._readers[self.placed(path)].pop((key, name), None)
        self.reads[key] = reads
        for name, path in reads.items():
            self._readers.setdefault(self.placed(path), {})[key, name] = self._tile(key, name)

    def _tile(self, key: Hashable, name: str) -> Optional[PixelRect]:
        """The texels of the atlas *name* that the plane *key* shows; ``None``
        where the image is its own, whole."""
        kind = next((k for k in ShadowAtlas.KINDS.values() if k.atlas == name), None)
        return kind.pixels_of(self.rigs._stamps(self.planes[key])) if kind else None

    @functools.cached_property
    def others(self) -> List[str]:
        """The images anything but a shadow plane reads."""
        return [path for path in self.host.other_images() if path]

    # --------------------------------------------------------------- the one door
    def at_home(self, path: str) -> bool:
        """Whether the image at *path* lies in the scene's texture folder."""
        return bool(self.folder) and self.placed(os.path.dirname(path)) == self.placed(self.folder)

    def mine(self, path: str) -> bool:
        """Whether the image at *path* is this scene's: it lies in its texture
        folder, as this scene wrote it (``WriterRecord.wrote``)."""
        return self.at_home(path) and self.written.wrote(path)

    def read_elsewhere(
        self, path: str, planes: Iterable[Any] = (), tile: Optional[PixelRect] = None
    ) -> bool:
        """Whether anything here but *planes* reads the image at *path*, or of an
        atlas the texels *tile*."""
        at, keys = self.placed(path), set(map(self.host.key, planes))
        return any(
            key not in keys and self._crowds(tile, [theirs])
            for (key, _name), theirs in self._readers.get(at, {}).items()
        ) or any(self.placed(other) == at for other in self.others)

    @staticmethod
    def _crowds(tile: Optional[PixelRect], taken: Iterable[Optional[PixelRect]]) -> bool:
        """Whether *tile* shares texels with any of *taken*, a whole image
        (``None``) with all."""
        return any(
            not (tile and other)
            or all(tile[i] < other[i + 1] and other[i] < tile[i + 1] for i in (0, 2))
            for other in taken
        )

    def may_write(
        self, path: str, planes: Iterable[Any] = (), tile: Optional[PixelRect] = None
    ) -> bool:
        """Whether the image at *path* may be drawn over, or deleted, for
        *planes*: this scene wrote it, the file still holds what was written, and
        nothing else here reads it. Of an atlas, *tile* asks for those texels
        alone."""
        return self.mine(path) and not self.read_elsewhere(path, planes, tile)

    def writable_for(self, plane: Any, name: str) -> bool:
        """:meth:`may_write` of what *plane* reads by the stamp *name*: its own
        image, or its tile of an atlas."""
        key = self.host.key(plane)
        return self.may_write(self.reads[key][name], [plane], self._tile(key, name))

    def check(self, plane: Any = None, kinds: Iterable[str] = _KINDS) -> None:
        """See that an image can be written now, before anything of a rig changes.

        Parameters:
            plane: The plane whose images of *kinds* are written over, if any.
            kinds: The kinds of map.

        Raises:
            ValueError: The scene has no project to keep an image in.
            OSError: The texture folder takes no file, or an image that is written
                over is held by another program or read-only.
        """
        if self.homeless:
            raise self.homeless
        if self._refused:
            raise OSError(f"{self.folder}: {self._refused}")
        reads = self.reads.get(self.host.key(plane), {}) if plane is not None else {}
        for name, path in reads.items():
            if name in self._names(kinds) and self.mine(path) and FileUtils.is_locked(path):
                raise OSError(f"{path} is {FileUtils.describe_lock(path)}")

    @functools.cached_property
    def _refused(self) -> str:
        """Why the texture folder takes no new file; ``""`` where it does."""
        return FileUtils.describe_unwritable(f"{self.folder}/.shadow")

    @staticmethod
    def _names(kinds: Iterable[str]) -> List[str]:
        """The stamps naming the images of *kinds*, a plane's own and the atlas."""
        tiles = [ShadowAtlas.KINDS[kind] for kind in kinds]
        return [name for tile in tiles for name in (tile.texture, tile.atlas)]

    # -------------------------------------------------------------------- files
    def free_path(self, file_name: str, owners: Iterable[Any] = ()) -> str:
        """``<texture folder>/<file_name>``, or the first name with a number that a
        new image may take, the number before the end that tells its kind
        (``Box_1_horizon.png``: an engine knows a map by that end): never a name
        anything else here reads, in whatever folder (an export ships them all in
        one), nor a file on disk that this scene did not write. One it wrote and no
        longer reads is written over until it is saved with it
        (``PendingFiles.is_new``): from then on a scene that imported the rig may
        read it. The rule is ``FileDependencies.free_path``.

        An image this write replaces is written over, whatever it is called: a plane
        reads one of a kind (``ShadowAtlas.stamp_of``), and under another name it
        would be deleted from beneath the scene as it is saved.

        Parameters:
            file_name: The name it takes when free (``Box_shadow.png``).
            owners: The planes whose image of this kind the write replaces, before
                that of a rig that is built again: a name only they read is theirs
                to take.

        Raises:
            ValueError: The scene has no project to keep an image in.
        """
        if self.homeless:
            raise self.homeless
        replaced = {self.host.key(owner): owner for owner in owners}
        kind = ShadowAtlas.stamp_of(file_name)
        if kind:
            read = (self.reads.get(key, {}).get(kind) for key in replaced)
            own = [path for path in read if path and self.may_write(path, replaced.values())]
            own += [images[kind] for images in self.rigs._REPLACED.values() if kind in images]
            if own:
                return own[0]
        claims = [*self.others, *self.rigs._aside_maps()]
        theirs = {self.placed(p) for key in replaced for p in self.reads.get(key, {}).values()}
        for key, reads in self.reads.items():
            claims.extend(reads.values() if key not in replaced else ())

        def free(name: str) -> bool:
            path = f"{self.folder}/{name}"
            unread = self.placed(path) in theirs or PendingFiles.session().is_new(path)
            return unread and self.written.wrote(path)

        return self._free(self.folder, file_name, claims, free)

    @staticmethod
    def _free(
        folder: str,
        file_name: str,
        claims: Iterable[str],
        wrote: Optional[Callable[[str], bool]] = None,
    ) -> str:
        """``FileDependencies.free_path`` among the images at *claims*, a number
        before the end that tells the kind."""
        return FileDependencies.free_path(
            folder,
            file_name,
            [("", path) for path in claims],
            wrote=wrote,
            last=ShadowAtlas.end_of(file_name),
        )

    def name_aside(self, plane: Any) -> str:
        """What a map of *plane* that only a write holds is called
        (``<base>_export_horizon.png``): as no image here is, and as no such map
        of another plane is, whichever planes the write ships."""
        claims = [*self.others, *(path for reads in self.reads.values() for path in reads.values())]
        wanted = self._name_aside(plane)
        for other in self.planes.values():
            if self._name_aside(other).lower() == wanted.lower():
                claims.append(self._free("", wanted, claims))
                if self.host.key(other) == self.host.key(plane):
                    break
        return claims[-1]

    def _name_aside(self, plane: Any) -> str:
        return ShadowAtlas.KINDS["horizon"].file_name(f"{self._base(plane)}_export")

    def _base(self, plane: Any) -> str:
        """What the images of *plane* start with."""
        return self.host.name(plane).removesuffix(ShadowAtlas.KINDS["projected"].suffix)

    @staticmethod
    def signed(data: bytes, author: str) -> bytes:
        """The PNG file *data* stating its *author* (``WriterRecord.author``), so no
        two scenes write the same bytes: the digest a scene keeps of an image it
        wrote is then its own wherever the scene or the image comes to stand."""
        from pythontk.img_utils._img_utils import ImgUtils

        return ImgUtils.png_with_text(data, "Scene", author) if author else data

    def remove(self, paths: Iterable[str]) -> List[str]:
        """Delete those of the images at *paths* that may go (:meth:`may_write`),
        and answer them. One in use by another program stays, warned."""
        unread = [path for path in dict.fromkeys(paths) if not self.read_elsewhere(path)]
        gone = FileUtils.remove_files(
            [path for path in unread if self.may_write(path)], warn=self.rigs.logger.warning
        )
        if gone:
            self.written.forget(gone)
        self.release(unread)
        return gone

    def release(self, paths: Iterable[str]) -> None:
        """Let go of what the scene holds of those of the images at *paths* that
        nothing here reads."""
        for path in dict.fromkeys(paths):
            if not self.read_elsewhere(path):
                self.host.release_map(path)

    def note_left(self, paths: Iterable[str], then: str = "") -> None:
        """Name those of the images at *paths* that are on disk and stay as they
        are because they are not this scene's, and what comes of it (*then*)."""
        left = [p for p in dict.fromkeys(paths) if os.path.isfile(p) and not self.mine(p)]
        if left:
            self.rigs.logger.warning(
                "Left as they are, not written by this scene or changed since: "
                f"{StrUtils.listed(left)}.{then}"
            )

    # ------------------------------------------------------------------- copies
    def take_in(self, planes: Sequence[Any], kinds: Iterable[str] = _KINDS) -> None:
        """See that what is about to be drawn over of *planes* may be, before any
        of it is.

        An image that may not be written over is copied to the scene's texture
        folder under a free name, which the plane then reads: a packed plane its
        tile in a copy of the atlas, where it was. An atlas another scene packed
        is left by every plane of the scene at once, so they go on sharing one.
        The images left behind are named in one warning.

        Parameters:
            planes: The planes.
            kinds: The kinds of map that are drawn over. One only read may be
                another scene's, as long as it lies in the texture folder.

        Raises:
            ValueError: The scene has no project to keep an image in.
            OSError: An image cannot be copied. Nothing of the scene was changed.
        """
        if not planes:
            return
        if self.homeless:
            raise self.homeless
        moves, left = _Moves(self._names(kinds), map(self.host.key, planes)), []
        try:
            for plane in sorted(planes, key=self._called_after):
                key = self.host.key(plane)
                for name, path in list(self.reads[key].items()):
                    if name and (
                        not self.at_home(path)
                        or (name in moves.over and not self.writable_for(plane, name))
                    ):
                        left.append(path)
                        self._move(key, name, moves)
        except OSError:
            self.written.forget(FileUtils.remove_files(moves.made))
            raise
        if moves.reads:
            self._read_copies(moves)
            self.note_left(
                left, f" This scene reads its own copies: {StrUtils.listed(moves.made)}."
            )

    def _called_after(self, plane: Any) -> bool:
        """Whether the silhouette of *plane* is called as the plane is: of two that
        share one, that plane keeps it."""
        path = self.reads.get(self.host.key(plane), {}).get(ShadowAtlas.KINDS["projected"].texture, "")
        return os.path.basename(path).lower() in self._own_names(plane)

    def _own_names(self, plane: Any) -> List[str]:
        """What the images of *plane* are called after it, in lower case."""
        return [tile.file_name(self._base(plane)).lower() for tile in ShadowAtlas.KINDS.values()]

    def _move(self, key: Hashable, name: str, moves: _Moves) -> None:
        """Plan for the plane *key* to read a copy of its image *name*, made here,
        and for what has to go along: the images of one plane lie in one folder,
        and an atlas another scene packed goes whole."""
        if name in moves.reads.get(key, {}):
            return
        host, path, shared = self.host, self.reads[key][name], name not in moves.over
        held = bool(host.locked(self.planes[key]))
        company = [(key, self._tile(key, name))]
        if company[0][1] and not self.mine(path):
            company += [
                (other, tile)
                for (other, named), tile in self._readers[self.placed(path)].items()
                if named == name
                and other != key
                and bool(host.locked(self.planes[other])) == held
                and not host.fixed(self.planes[other])
            ]
        made = moves.copies.setdefault((held, self.placed(path)), [])
        copy, taken = next(
            (each for each in made if shared or not self._crowds(company[0][1], each[1])),
            (None, []),
        )
        if copy is None:
            movers = {other for other, _tile in company}
            if not self.at_home(path):  # all of them leave it, and its name with it
                movers |= moves.planes & {other for other, _n in self._readers[self.placed(path)]}
            copy = self._copied(path, [self.planes[other] for other in movers])
            made.append((copy, taken))
        for other, tile in company:
            if self._crowds(tile, taken) and not shared:
                continue  # a copy of a packed plane shows the same tile: it stays
            taken.append(tile)
            moves.reads.setdefault(other, {})[name] = copy
            if self.rigs._as_drawn(self.planes[other], self.reads[other][name]):
                moves.drawn.add((other, copy))
            self._enter(other, {**self.reads[other], name: copy})
            for each, theirs in list(self.reads[other].items()):
                if each and not self.at_home(theirs):
                    self._move(other, each, moves)

    def _copied(self, path: str, movers: Sequence[Any]) -> str:
        """A copy of the image at *path*, this scene's, under a free name for
        *movers*. Though its file is gone: what is drawn next is written there."""
        name = os.path.basename(path)
        own = [each for plane in movers for each in self._own_names(plane)]
        if not any(each.endswith(name.lower()) for each in own):
            # Less the number it took, or a line of scene versions counts _1_1_1.
            name = ShadowAtlas.unnumbered(name)
        copy = self.free_path(name, movers)
        if os.path.isfile(path):
            with self.written.writing(copy):
                os.makedirs(self.folder, exist_ok=True)
                with open(path, "rb") as source:
                    data = self.signed(source.read(), self.written.author)
                with open(copy, "wb") as file:
                    file.write(data)
        return copy

    def _read_copies(self, moves: _Moves) -> None:
        """Have each plane of *moves* read its copies. One of an image that was
        written over since it was drawn is no truer for being copied."""
        host, tile = self.host, ShadowAtlas.KINDS["projected"]
        movers = [self.planes[key] for key in moves.reads]
        # What wears a held plane's material would show its new image.
        borrowers = self.rigs.own_planes() if any(map(host.locked, movers)) else []
        self.separate([*movers, *borrowers])
        previewed = [plane for plane in movers if host.previewed(plane)]
        for key, read in moves.reads.items():
            plane = self.planes[key]
            shown = read.get(tile.atlas if tile.atlas in self.reads[key] else tile.texture)
            host.stamp(
                plane, {n: os.path.basename(p) for n, p in read.items() if host.read(plane, n, "")}
            )
            if shown:
                self.rigs._show(plane, shown)
            self.rigs._note_drawn(plane, read.values(), lambda p: (key, p) in moves.drawn)
        for plane in previewed:
            self.rigs._reattach_preview(plane)

    def separate(self, planes: Iterable[Any]) -> None:
        """Give each of *planes* that shares its mesh or its material with another
        object ones of its own, which show the same. Of two that share them, the
        one they were made for keeps them (:meth:`_called_after`)."""
        for plane in sorted(planes, key=self._called_after):
            if self.host.borrows(plane):
                previewed = self.host.previewed(plane)
                self.host.give_own(plane)
                if previewed:
                    self.rigs._reattach_preview(plane)

    # -------------------------------------------------------------------- atlas
    def write_tiles(self, tiles: Iterable[Tuple[Any, str]]) -> None:
        """Write the images of planes into the atlases they are packed in, each
        atlas once: no rect and no UV changes. An atlas that is not as its planes'
        stamps say (an undo took the scene back, never the file) is drawn whole
        again. A tile whose image is gone or does not fit is not drawn, and an
        atlas that cannot be written is out of date, each warned.

        Parameters:
            tiles: ``(plane, kind)`` for each tile; a plane not packed is skipped.
        """
        packed: Dict[Tuple[str, str], Dict[Hashable, Any]] = {}
        for plane, kind in tiles:
            path = self.reads[self.host.key(plane)].get(ShadowAtlas.KINDS[kind].atlas)
            if path:
                packed.setdefault((kind, path), {})[self.host.key(plane)] = plane
        for (kind, path), planes in packed.items():
            atlas = ShadowAtlas.KINDS[kind].atlas
            readers = {
                key: self.planes[key]
                for key, name in self._readers[self.placed(path)]
                if name == atlas and not self.host.fixed(self.planes[key])
            }
            written = True
            try:
                self._write_atlas(kind, path, planes, readers)
            except (OSError, RuntimeError) as error:
                written = False
                self.rigs.logger.warning(f"The shadow atlas was not written: {error}")
            for plane in readers.values():
                self.rigs._note_drawn(plane, [path], lambda _path: written)

    def _write_atlas(
        self, kind: str, path: str, planes: Dict[Hashable, Any], readers: Dict[Hashable, Any]
    ) -> None:
        """Write the tiles of *planes* into the atlas at *path*, or those of all its
        *readers* where it does not hold what one of them was packed as."""
        host, rigs, tile = self.host, self.rigs, ShadowAtlas.KINDS[kind]
        stamps = {key: rigs._stamps(plane) for key, plane in planes.items()}
        width, height = tile.atlas_size(next(iter(stamps.values())))
        current = all(rigs._as_drawn(plane, path) for plane in readers.values())
        pixels = host.read_png(path) if current else None
        if pixels is None or pixels.shape[:2] != (height, width):
            pixels, planes = ShadowAtlas.blank((width, height)), readers
            stamps = {key: rigs._stamps(plane) for key, plane in planes.items()}
        missing = []
        for key, plane in planes.items():
            own = self.reads[key].get(tile.texture)
            image = host.read_png(own) if own else None
            try:
                ShadowAtlas.write_tile(pixels, tile.pixels_of(stamps[key]), image)
            except ValueError:  # none, or drawn at another size since
                missing.append(f"{host.name(plane)} ({own or tile.label})")
        if missing:
            rigs.logger.warning(
                "Packed tiles not drawn, their images missing or of another size: "
                f"{StrUtils.listed(missing)}. Recalculate Silhouette draws them."
            )
        image = rigs._save_atlas(kind, pixels, path)
        for plane in planes.values() if kind == "projected" else ():
            rigs._show(plane, image)

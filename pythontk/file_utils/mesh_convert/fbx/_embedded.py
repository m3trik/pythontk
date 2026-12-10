# !/usr/bin/python
# coding=utf-8
"""The files an FBX embeds: its images, its sounds and what its records name.

A part of :class:`~pythontk.file_utils.mesh_convert.fbx_media.FbxMedia`,
which documents each public call; the container itself is ``_codec``.
"""

from __future__ import annotations

import io
import json
import logging
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.file_utils.mesh_convert.fbx_file import FBX_MAGIC, FbxFile
from pythontk.file_utils.mesh_convert.fbx._codec import LOG_NAME, _Record

logger = logging.getLogger(LOG_NAME)


class _Embedded:
    """The files an FBX embeds: its images, its sounds and what its records name."""

    #: Containers rewritten in place. Anything else (DDS, TGA, EXR, ...) is
    #: left as found: the point is to shrink what the converter will read and
    #: re-embed, and those it either ignores or cannot decode.
    REWRITABLE_FORMATS = ("PNG", "JPEG")

    #: Pixel modes resized as they are; every other mode is converted to RGB
    #: or RGBA first (palette, bilevel), or skipped (16-bit, float) so a depth
    #: the FBX carried is never silently halved here.
    RESIZABLE_MODES = ("L", "LA", "RGB", "RGBA")

    #: Pixel modes a PNG or JPEG decodes to with no green or blue channel --
    #: what :meth:`FbxMedia.expand_grayscale` rewrites. A palette image is not
    #: one: it decodes to RGB(A).
    GRAYSCALE_MODES = ("1", "L", "LA", "I;16", "I;16B", "I;16L")

    def __init__(self, fm):
        self._fm = fm

    def _video_records(
        self, roots: Iterable[_Record], wired_only: bool = False
    ) -> List[Tuple[str, _Record]]:
        """``(basename, Content record)`` for every embedded ``Video`` object.

        *wired_only* keeps only the media something is connected under -- a
        material's texture. What nothing references is a file the scene
        records name (:meth:`FbxMedia.embed_dependencies`), which no
        converter reads as a texture.
        """
        roots = list(roots)
        wired = self._fm._wired_ids(roots) if wired_only else None
        found: List[Tuple[str, _Record]] = []
        for root in roots:
            if root.name != b"Objects":
                continue
            for obj in root.children:
                if obj.name != b"Video":
                    continue
                if wired is not None:
                    head = self._fm._scalars(obj)
                    if not head or head[0] not in wired:
                        continue
                content = None
                for child in obj.children:
                    if child.name == b"Content" and child.prop_count:
                        content = child
                if content is not None and bytes(content.props[:1]) == b"R":
                    found.append((self._fm._video_name(obj), content))
        return found

    def _sound_records(self, roots: Iterable[_Record]) -> List[Tuple[str, _Record]]:
        """``(basename, Content record)`` for every ``Audio`` object holding
        its sound's bytes: a sound's first clip holds them, the rest an empty
        ``Content`` (the FBX SDK's rule, :meth:`_add_sounds`)."""
        found: List[Tuple[str, _Record]] = []
        for root in roots:
            for obj in root.children if root.name == b"Objects" else ():
                if obj.name != b"Audio":
                    continue
                content = self._fm._audio_content(obj)
                if content is not None and len(content.payload) > 5:
                    found.append((self._fm._audio_name(obj), content))
        return found

    def _media_records(self, roots: Iterable[_Record]) -> List[Tuple[str, _Record]]:
        """``(basename, Content record)`` for every file the FBX embeds: its
        images and what else its ``Video`` objects hold, then its sounds."""
        roots = list(roots)
        return self._video_records(roots) + self._sound_records(roots)

    def _media_record(self, oid: int, name: str, data: bytes, hlen: int) -> _Record:
        """A ``Video`` holding *data* as *name*, wired to nothing.

        The fields an SDK writes for embedded media, every path the bare file
        name: the deliverable names no folder, and the name is what an engine's
        texture extraction writes the bytes back under.
        """
        text = name.encode("utf-8")
        s = self._fm._pack_string

        def record(tag: bytes, *props: bytes, children=()) -> _Record:
            return self._fm._new_record(tag, props, children, hlen)

        def path(key: bytes) -> _Record:
            return record(b"P", s(key), s(b"KString"), s(b"XRefUrl"), s(b""), s(text))

        return record(
            b"Video",
            self._fm._pack_long(oid),
            s(text + b"\x00\x01Video"),
            s(b"Clip"),
            children=(
                record(b"Type", s(b"Clip")),
                record(b"Properties70", children=(path(b"Path"), path(b"RelPath"))),
                record(b"UseMipMap", self._fm._pack_int(0)),
                record(b"Filename", s(text)),
                record(b"RelativeFilename", s(text)),
                record(b"Content", self._fm._pack_raw(data)),
            ),
        )

    def _add_media(
        self,
        sections: Dict[bytes, _Record],
        entries: Sequence[Tuple[str, str]],
        hlen: int,
    ) -> Dict[str, Any]:
        """Append a :meth:`_media_record` per ``(name, path)`` in *entries*,
        a sound as FBX's own audio (:meth:`_add_sounds`).

        Each file goes in under *name* -- the spelling its record joins on,
        which a case-insensitive file system may have found under another. A
        name the file already embeds -- joined as a reader joins a record's
        name (``GlbMedia.fold``) -- is reported ``present`` and left; so is a
        repeat in *entries*. The ``Definitions`` count each added object,
        declaring a type the file had none of.

        Raises:
            ValueError: The file has no ``Objects`` section.
            OSError: A file in *entries* cannot be read.
        """
        from pythontk.audio_utils._audio_utils import AudioUtils

        report: Dict[str, Any] = {"embedded": [], "present": [], "bytes": 0}
        objects = sections.get(b"Objects")
        if objects is None:
            raise ValueError("FBX has no Objects section")
        roots = list(sections.values())
        fold = SceneRecords.GLB_MEDIA.fold
        have = {fold(name) for name, _record in self._media_records(roots)}
        taken = self._fm._taken_ids(roots, objects)
        sounds: Dict[str, bytes] = {}
        videos = 0
        for name, path in entries:
            if not name:
                continue
            if fold(name) in have:
                report["present"].append(name)
                continue
            with open(path, "rb") as fh:
                data = fh.read()
            have.add(fold(name))
            report["embedded"].append(name)
            report["bytes"] += len(data)
            if AudioUtils.is_supported_source_extension(name):
                sounds[name] = data
                continue
            oid = self._fm._media_id(name, taken)
            taken.add(oid)
            objects.children.append(self._media_record(oid, name, data, hlen))
            videos += 1
        self._fm._shift_definitions(sections, {b"Video": videos}, hlen)
        if sounds:
            self._add_sounds(sections, sounds, hlen)
        return report

    def _add_sounds(
        self, sections: Dict[bytes, _Record], sounds: Mapping[str, bytes], hlen: int
    ) -> None:
        """Add *sounds* ``{file name: bytes}`` as FBX states a sound: an
        ``Audio`` clip for each cue of the file's ``audio`` record that plays
        it, on an ``AudioLayer`` of the cue's take, from ``ClipIn`` to
        ``ClipOut`` on the file's timeline (the take's start plus the cue's
        seconds), ``Offset`` into the sound.

        The form the FBX SDK writes for a timeline's sounds (measured on Maya
        2025's export, 2026-12-06): a sound's bytes are in its first clip's
        ``Content`` and each further clip has an empty one under the same
        ``Path``, so a sound is in the file once, and the SDK's reader gives
        every clip the file it extracts. Without the empty ``Content`` it
        loads the first clip alone. Cues heard at once lie on layers of their
        own, since a track holds one sound at a time. A sound no take of the
        file plays (a still write has none) is one clip on no layer.
        """
        roots = list(sections.values())
        objects, connections = sections[b"Objects"], sections.get(b"Connections")
        taken = self._fm._taken_ids(roots, objects)
        records = {}
        for record in objects.children:
            if record.name == b"AnimationStack":
                records[self._fm._scalars(record)[0]] = record
        stacks: Dict[str, int] = {}
        for uid, name in self._fm._stacks(sections).items():
            stacks.setdefault(name, uid)
        folded = {name.lower(): name for name in stacks}
        by_name = {name.lower(): name for name in sounds}
        applied = self._fm._applied_channel(roots, SceneRecords.AUDIO.key)
        payload = (
            applied[1]
            if applied is not None and SceneRecords.AUDIO.is_current(applied[1])
            else {}
        )
        ticks = FbxFile.TICKS_PER_SECOND
        plays: Dict[str, List[Tuple[int, int, int, str]]] = {}
        for cue in payload.get("cues") or () if connections is not None else ():
            sound = by_name.get(str(cue.get("sound") or "").lower())
            clip = str(cue.get("clip") or "")
            take = clip if clip in stacks else folded.get(clip.lower())
            if not clip and len(stacks) == 1:
                take = next(iter(stacks))
            if sound is None or take is None:
                continue
            start = self._fm._named_times(records[stacks[take]]).get(b"LocalStart", 0)
            times = [
                round(float(cue.get(key) or 0.0) * ticks)
                for key in ("time", "stop", "offset")
            ]
            plays.setdefault(take, []).append(
                (start + times[0], start + times[1], times[2], sound)
            )

        s, long = self._fm._pack_string, self._fm._pack_long
        added = {b"AudioLayer": 0, b"Audio": 0}
        held: set = set()

        def row(name: bytes, kind: bytes, label: bytes, value: bytes) -> _Record:
            return self._fm._new_record(
                b"P", [s(name), s(kind), s(label), s(b""), value], (), hlen
            )

        def add(
            kind: bytes,
            key: str,
            label: str,
            subclass: bytes,
            children: Sequence[_Record],
        ) -> int:
            uid = self._fm._media_id(f"{kind.decode()}:{key}", taken)
            taken.add(uid)
            text = label.encode("utf-8") + b"\x00\x01" + kind
            record = self._fm._new_record(
                kind, [long(uid), s(text), s(subclass)], children, hlen
            )
            record.tail = record.tail or b"\0" * (hlen + 1)
            objects.children.append(record)
            added[kind] += 1
            return uid

        def clip_of(sound: str, key: str, times: Sequence[Tuple[bytes, int]]) -> int:
            path = s(sound.encode("utf-8"))
            rows = [
                row(name, b"KString", b"XRefUrl", path) for name in self._fm._VIDEO_ROWS
            ]
            rows += [
                row(name, b"KTime", b"Time", long(value))
                for name, value in times
                if value
            ]
            first = sound not in held
            held.add(sound)
            content = self._fm._new_record(
                b"Content",
                [self._fm._pack_raw(sounds[sound])] if first else [],
                (),
                hlen,
            )
            block = self._fm._new_record(b"Properties70", (), rows, hlen)
            return add(
                b"Audio", key, os.path.splitext(sound)[0], b"Clip", [block, content]
            )

        for take in stacks:
            lanes: List[Tuple[int, int]] = []  # (layer id, when its last clip ends)
            for index, (start, stop, offset, sound) in enumerate(
                sorted(plays.get(take, ()))
            ):
                lane = next(
                    (i for i, (_uid, end) in enumerate(lanes) if end <= start),
                    len(lanes),
                )
                if lane == len(lanes):
                    label = f"{take} sounds" + (f" {lane + 1}" if lane else "")
                    uid = add(b"AudioLayer", f"{take}:{lane}", label, b"", ())
                    connections.children.append(
                        self._fm._connection(uid, stacks[take], None, hlen)
                    )
                    lanes.append((uid, stop))
                lanes[lane] = (lanes[lane][0], stop)
                times = [(b"ClipIn", start), (b"ClipOut", stop), (b"Offset", offset)]
                uid = clip_of(sound, f"{take}:{index}:{sound}", times)
                connections.children.append(
                    self._fm._connection(uid, lanes[lane][0], None, hlen)
                )
        for sound in sounds:
            if sound not in held:
                clip_of(sound, sound, ())
        self._fm._shift_definitions(sections, added, hlen)

    def _rewrite_images(
        self,
        src: str,
        dst: Optional[str],
        edit: Callable[[str, Any], Any],
        *,
        count_key: str,
        workers: Optional[int],
        png_compress_level: int,
        jpeg_quality: int,
        smaller_only: bool = False,
    ) -> Dict[str, Any]:
        """Re-encode each embedded PNG/JPEG that *edit* returns a new image for.

        *edit* gets the image's basename and its opened Pillow image (header
        read, pixels not yet loaded) and returns the replacement, or ``None``
        to keep the embedded bytes. A replacement keeps its container, so the
        ``Filename`` the SDK extracts it under still describes the bytes; one
        that fails to decode or encode keeps its bytes, with a warning.
        *smaller_only* keeps them too when the re-encode is not smaller.

        Only media a material's texture references is read: the files the
        scene records name (:meth:`FbxMedia.embed_dependencies`) are wired to
        nothing and read by no converter -- a horizon map is data a resize
        destroys, and a lightmap EXR no image Pillow opens.

        Returns:
            ``{"images", <count_key>, "before", "after"}`` -- embedded image
            count, how many were replaced, and the embedded bytes before and
            after. When nothing was replaced the file is not written at all.
        """
        from PIL import Image

        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            videos = self._video_records(roots, wired_only=True)
            report = {
                "images": len(videos),
                count_key: 0,
                # The record length, not a copy of every payload just to size it.
                "before": sum(len(r.props) - 5 for _n, r in videos),
                "after": 0,
            }

            def rewrite(item: Tuple[str, _Record]) -> Optional[bytes]:
                name, record = item
                data = self._fm._raw(record)
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        fmt = image.format
                        if fmt not in self._fm.REWRITABLE_FORMATS:
                            return None
                        replacement = edit(name, image)
                        if replacement is None:
                            return None
                        out = io.BytesIO()
                        if fmt == "PNG":
                            replacement.save(
                                out, format="PNG", compress_level=png_compress_level
                            )
                        else:
                            if replacement.mode == "RGBA":
                                replacement = replacement.convert("RGB")
                            replacement.save(out, format="JPEG", quality=jpeg_quality)
                except Exception as error:  # noqa: BLE001 -- keep the authored bytes
                    logger.warning("FbxMedia: %s left as found: %s", name, error)
                    return None
                encoded = out.getvalue()
                if smaller_only and len(encoded) >= len(data):
                    return None
                return encoded

            from pythontk.img_utils._img_utils import ImgUtils

            count = max(1, min(ImgUtils.encode_workers(workers), len(videos) or 1))
            with ThreadPoolExecutor(
                max_workers=count, thread_name_prefix="ptk-fbx-media"
            ) as pool:
                results = list(pool.map(rewrite, videos))
            for (_name, record), encoded in zip(videos, results):
                if encoded is not None:
                    record.replaced = self._fm._pack_raw(encoded)
                    report[count_key] += 1
            report["after"] = sum(len(r.payload) - 5 for _n, r in videos)
            if not report[count_key]:
                return report

            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        # After the mmap closes: Windows refuses to replace a mapped file, and
        # `target` is `src` for an in-place run.
        self._fm._promote(part, target)
        return report

    def embedded(self, path: str) -> List[Dict[str, Any]]:
        """What :meth:`FbxMedia.embedded` documents."""
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = self._fm._load(buf)
            rows: List[Dict[str, Any]] = []
            try:
                from PIL import Image
            except ImportError:  # the byte counts are still an answer
                Image = None
            for name, record in self._media_records(roots):
                data = self._fm._raw(record)
                fmt = size = None
                try:
                    if Image is None:
                        raise ValueError("Pillow unavailable")
                    with Image.open(io.BytesIO(data)) as image:
                        fmt, size = image.format, image.size
                except Exception:  # noqa: BLE001 -- undecodable is a valid answer
                    pass
                rows.append(
                    {"name": name, "format": fmt, "size": size, "bytes": len(data)}
                )
        return rows

    def downsize(
        self,
        src: str,
        dst: Optional[str] = None,
        *,
        max_size: int,
        exempt: Iterable[str] = (),
        png_compress_level: int = 1,
        jpeg_quality: int = 90,
        workers: Optional[int] = None,
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.downsize` documents."""
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry
        from pythontk.img_utils._img_utils import ImgUtils

        exempt = {os.path.basename(str(name)) for name in exempt}
        registry = MapRegistry()

        def shrink(name: str, image: Any) -> Any:
            if not max_size or name in exempt or max(image.size) <= max_size:
                return None
            image.load()
            if image.mode in ("P", "1"):
                image = image.convert("RGBA" if "transparency" in image.info else "RGB")
            if image.mode not in self._fm.RESIZABLE_MODES:
                logger.debug(
                    "FbxMedia: %s left at %s (mode %s)", name, image.size, image.mode
                )
                return None
            target = ImgUtils.fit_within(image.size, max_size)
            # Only a filename here, no material slot: the registry classifies
            # it, and resize_image still declines a map whose texels are not
            # unit normals, so a misnamed one only costs the probe. A cutout
            # is a type whose layout puts Opacity in its alpha.
            map_type = registry.resolve_type_from_path(name)
            return ImgUtils.resize_image(
                image,
                *target,
                normal_map=map_type in MapRegistry.TANGENT_NORMAL_TYPES,
                alpha_is_transparency=MapRegistry.alpha_is_transparency(map_type),
            )

        return self._rewrite_images(
            src,
            dst,
            shrink,
            count_key="resized",
            workers=workers,
            png_compress_level=png_compress_level,
            jpeg_quality=jpeg_quality,
            smaller_only=True,
        )

    def expand_grayscale(
        self,
        src: str,
        dst: Optional[str] = None,
        *,
        png_compress_level: int = 1,
        jpeg_quality: int = 95,
        workers: Optional[int] = None,
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.expand_grayscale` documents."""

        def expand(_name: str, image: Any) -> Any:
            if image.mode not in self._fm.GRAYSCALE_MODES:
                return None
            image.load()
            if image.mode.startswith("I;16"):
                image = image.convert("I").point(lambda v: v / 257 + 0.5).convert("L")
            return image.convert("RGBA" if image.mode == "LA" else "RGB")

        return self._rewrite_images(
            src,
            dst,
            expand,
            count_key="expanded",
            workers=workers,
            png_compress_level=png_compress_level,
            jpeg_quality=jpeg_quality,
        )

    def _dependency_names(self, roots: Iterable[_Record]) -> List[str]:
        """:meth:`dependencies` of an already-parsed file."""
        roots = list(roots)
        read = self._fm.reader_records(
            self._fm._carrier_channels(
                roots, [spec.key for spec in SceneRecords.with_files()]
            ),
            nodes=[name for name, _record in self._fm._models(roots) if name],
        )
        return SceneRecords.named_files(read)

    def dependencies(self, path: str) -> List[str]:
        """What :meth:`FbxMedia.dependencies` documents."""
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = self._fm._load(buf)
            return self._dependency_names(roots)

    def audio_sounds(self, path: str) -> List[str]:
        """What :meth:`FbxMedia.audio_sounds` documents."""
        with (
            open(path, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = self._fm._load(buf)
            key = SceneRecords.AUDIO.key
            # The carrier precedence alone: a cue names a sound and its clip,
            # never a node, so there is nothing to narrow it by.
            payload = self._fm.reader_records(
                self._fm._carrier_channels(roots, (key,))
            ).get(key)
        if not isinstance(payload, Mapping):
            return []
        payload, refusal = SceneRecords.accepted(
            SceneRecords.AUDIO, payload, shape=False
        )
        if refusal:
            logger.warning("%s: %s", os.path.basename(path), refusal)
            return []
        from pythontk.audio_utils._audio_utils import AudioUtils

        return AudioUtils.cue_sounds(payload.get("cues"))

    def audio_files(
        self,
        path: str,
        track_files: Callable[[List[str]], Iterable[Tuple[str, str]]],
        log: Optional[logging.Logger] = None,
    ) -> List[Tuple[str, str]]:
        """What :meth:`FbxMedia.audio_files` documents."""
        from pythontk.audio_utils._audio_utils import AudioUtils

        found, missing = AudioUtils.sound_files(
            self._fm.audio_sounds(path), track_files
        )
        if missing:
            (log or logger).warning(
                "FBX dependencies: no audio file for sound(s) %s; the "
                "deliverable ships without them.",
                ", ".join(missing),
            )
        return found

    def embed(
        self, src: str, dst: Optional[str] = None, *, files: Iterable[Any]
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.embed` documents."""
        entries = [self._fm._named(path) for path in files]
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {record.name: record for record in roots}
            hlen = self._fm._header_fmt(version >= 7500)[1]
            report = self._add_media(sections, entries, hlen)
            if not report["embedded"]:
                return report
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return report

    def drop_sounds(self, src: str, dst: Optional[str] = None) -> int:
        """What :meth:`FbxMedia.drop_sounds` documents."""
        kinds = self._fm.SOUND_CHAIN[1:]
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {record.name: record for record in roots}
            objects = sections.get(b"Objects")
            if objects is None or not any(r.name in kinds for r in objects.children):
                return 0
            graph = self._fm._model_graph(objects, sections.get(b"Connections"))
            hlen = self._fm._header_fmt(version >= 7500)[1]
            gone = self._fm._remove_objects(
                sections, graph, set(), hlen, also=lambda record: record.name in kinds
            )
            target = dst or src
            part = self._fm._write_part(target, version, roots, footer_id, magic)
        self._fm._promote(part, target)
        return gone.get(b"Audio", 0)

    def embed_dependencies(
        self,
        src: str,
        dst: Optional[str] = None,
        *,
        search_dirs: Sequence[str] = (),
        walk_root: str = "",
        files: Iterable[Any] = (),
        logger: Any = None,
    ) -> Dict[str, Any]:
        """What :meth:`FbxMedia.embed_dependencies` documents."""
        log = logger or logging.getLogger(LOG_NAME)
        report: Dict[str, Any] = {
            "named": [],
            "embedded": [],
            "present": [],
            "missing": [],
            "bytes": 0,
        }
        with open(src, "rb") as fh:
            if fh.read(len(FBX_MAGIC)) != FBX_MAGIC:
                log.debug(
                    "FBX dependencies: %s is not a binary FBX; left as it is.", src
                )
                return report
        dirs = [d for d in search_dirs if d]
        dirs.append(os.path.dirname(os.path.abspath(src)))
        walk_root = walk_root if walk_root and os.path.isdir(walk_root) else ""
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = self._fm._load(buf)
            sections = {record.name: record for record in roots}
            report["named"] = self._dependency_names(roots)
            inside = {name.lower() for name, _r in self._media_records(roots)}
            report["present"] = [n for n in report["named"] if n.lower() in inside]
            extra = [self._fm._named(path) for path in files]
            handed = inside | {name.lower() for name, _path in extra}
            located, report["missing"], twins = MaterialFamilies.locate(
                [n for n in report["named"] if n.lower() not in handed],
                dirs,
                walk_root,
            )
            found: List[Tuple[str, str]] = list(located.items())
            hlen = self._fm._header_fmt(version >= 7500)[1]
            added = self._add_media(sections, [*found, *extra], hlen)
            report["embedded"] = added["embedded"]
            report["bytes"] = added["bytes"]
            report["present"] += [
                n for n in added["present"] if n not in report["present"]
            ]
            digested = self._digest_audio(roots)
            if report["embedded"] or digested:
                target = dst or src
                part = self._fm._write_part(target, version, roots, footer_id, magic)
        if report["embedded"] or digested:
            self._fm._promote(part, target)
            log.info(
                "FBX dependencies: embedded %d file(s), %.1f MB: %s.",
                len(report["embedded"]),
                report["bytes"] / 1e6,
                ", ".join(report["embedded"]),
            )
        if report["missing"]:
            log.debug(
                "FBX dependencies: looked in %s%s.",
                ", ".join(dirs),
                f", then under {walk_root}" if walk_root else "",
            )
            where = (
                f"{walk_root} or any of its subfolders"
                if walk_root
                else f"the {len(dirs)} folder(s) searched"
            )
            names = [
                f"{n} ({twins[n]} same-named files, none guessed)" if n in twins else n
                for n in report["missing"]
            ]
            log.warning(
                "FBX dependencies: not found in %s, so the FBX ships without: %s.",
                where,
                ", ".join(names),
            )
        return report

    def _digest_audio(self, roots: List[_Record]) -> bool:
        """Set the applied ``audio`` record's ``media`` to the digests of the
        audio files *roots* embed (:meth:`AudioUtils.media_digests
        <pythontk.AudioUtils.media_digests>`), in memory; ``True`` when that
        changed the record. One with no digest to state carries no ``media``."""
        from pythontk.audio_utils._audio_utils import AudioUtils

        found = self._fm._applied_channel(roots, SceneRecords.AUDIO.key)
        if found is None or not isinstance(found[1], dict):
            return False
        prop, payload = found
        if not SceneRecords.AUDIO.is_current(payload):
            return False
        files = {
            name: self._fm._raw(record)
            for name, record in self._media_records(roots)
            if os.path.splitext(name)[1].lower() in AudioUtils.SOURCE_EXTENSIONS
        }
        updated = AudioUtils.with_media(payload, files)
        if updated == payload:
            return False
        self._fm._replace_prop(
            prop, 4, self._fm._pack_string(json.dumps(updated).encode("utf-8"))
        )
        return True

    def extract_dependencies(self, src: str, dst_dir: str) -> Dict[str, str]:
        """What :meth:`FbxMedia.extract_dependencies` documents."""
        return self._fm.extract(src, dst_dir)

    def extract(
        self, src: str, dst_dir: str, names: Optional[Iterable[str]] = None
    ) -> Dict[str, str]:
        """What :meth:`FbxMedia.extract` documents."""
        written: Dict[str, str] = {}
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            _version, roots, _fid, _magic = self._fm._load(buf)
            wanted = self._dependency_names(roots) if names is None else list(names)
            if not wanted:
                return written
            # Joined as a reader joins a record's name (GlbMedia.fold); an
            # object holding no bytes only refers to a file another embeds.
            fold = SceneRecords.GLB_MEDIA.fold
            media: Dict[str, List[_Record]] = {}
            for name, record in self._media_records(roots):
                if len(record.props) > 5:  # past the R tag and its length
                    media.setdefault(fold(name), []).append(record)
            tied: Dict[str, str] = {}
            for name in wanted:
                key = fold(name)
                held = media.get(key) or []
                if len(held) > 1:  # two objects of one name hold neither
                    tied.setdefault(key, f"{name} ({len(held)} objects)")
                if len(held) != 1 or name in written:
                    continue
                path = os.path.join(dst_dir, name)
                with open(path, "wb") as out:
                    out.write(self._fm._raw(held[0]))
                written[name] = path
        if tied:
            logger.warning(
                "FbxMedia: not extracted, each embedded by several objects "
                "(a tie no reader binds): %s.",
                ", ".join(tied.values()),
            )
        return written

# !/usr/bin/python
# coding=utf-8
"""Rewrite the payload of a binary FBX -- no DCC, no FBX SDK.

:class:`FbxMedia` is the writer :mod:`fbx_file` deliberately is not, scoped to
the edits a hand-off pipeline needs on its scratch copy: replacing the
``Video`` objects' ``Content`` payloads -- the textures
``FBXExportEmbeddedTextures`` copies into the file at full authoring
resolution (:meth:`FbxMedia.downsize`), and the grayscale ones FBX2glTF would
pack as white (:meth:`FbxMedia.expand_grayscale`) -- naming apart the
lights FBX2glTF would merge into one (:meth:`FbxMedia.name_lights`), dropping animation
takes the converter would bake for nothing (:meth:`FbxMedia.drop_takes`),
merging the takes an importer would otherwise play only one of into one
(:meth:`FbxMedia.merge_takes`), dropping the apparatus of a baked rig
(:meth:`FbxMedia.drop_apparatus`), and
embedding the files the scene records name by file name -- the lightmaps, the
reflection probe, the shadow maps -- so a deliverable needs nothing beside it
(:meth:`FbxMedia.embed_dependencies`). Everything else is copied byte for
byte. Only the record headers are re-serialized, because binary FBX stores
every record's end as an *absolute* offset, so one payload that changes size
moves every header after it.

Why it exists: measured on a production assembly, the FBX handed to FBX2glTF
was 366 MB, 353 MB of it 4096x4096 PNG, every byte of which the texture pass
afterwards resized to 2048 and threw away. Downsizing the images *in the FBX*
to that same ceiling loses nothing the deliverable would have kept, and it
runs on the pipeline's scratch payload, so the live scene is never touched --
the alternative, restaging the scene's file nodes and restoring them
afterwards, is exactly the pattern a DCC crash turns into corrupted texture
paths. Measured quiet, end to end: the push went from 419 s to 333 s -- the
converter ~365 -> ~290 s (a fifth: its cost is mostly the animation it bakes
over every node, not the images -- a 12 MB textureless export of the same
scene still took over 300 s), and every pass after it now reads 2K images
(sidecar 17 -> 9 s, optimize 21 -> 10 s), with ~600 MB less scratch per push.

:class:`FbxMedia` is a facade: it holds the whole public surface -- each
call's signature and docstring, each constant -- over the container it
inherits (``fbx/_codec.py``), and hands each job's calls to a part in
``fbx/``, a collaborator built on the class it is read through:

- ``_embedded``: images, sounds, dependencies
- ``_records``: scene records and head documents
- ``_stated``: material rows, presence, lights, LOD heights
- ``_takes``: animation takes
- ``_surgery``: pivots, normals, materials, light names, apparatus, machine paths

Example:
    >>> FbxMedia.embedded("scene.fbx")[0]
    {'name': 'wall_Base_color.png', 'format': 'PNG', 'size': (4096, 4096), 'bytes': 19500000}
    >>> FbxMedia.downsize("scene.fbx", "scene_2k.fbx", max_size=2048)
    {'images': 29, 'resized': 27, 'before': 353200000, 'after': 61000000}
"""

from __future__ import annotations

import logging
import mmap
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

from pythontk.core_utils.class_property import ClassProperty
from pythontk.file_utils.mesh_convert.fbx._codec import _FbxMediaInternal
from pythontk.file_utils.mesh_convert.fbx._deformation import _Deformation
from pythontk.file_utils.mesh_convert.fbx._embedded import _Embedded
from pythontk.file_utils.mesh_convert.fbx._plain import _Plain
from pythontk.file_utils.mesh_convert.fbx._records import _Records
from pythontk.file_utils.mesh_convert.fbx._stated import _Stated
from pythontk.file_utils.mesh_convert.fbx._takes import _Takes
from pythontk.file_utils.mesh_convert.fbx._surgery import _Surgery


class FbxMedia(_FbxMediaInternal):
    """Read and rewrite the media a binary FBX embeds."""

    # Each job is a part built on the class it is read through, so a
    # subclass's override reaches the part's own calls.
    _embedded = ClassProperty(_Embedded)
    _records = ClassProperty(_Records)
    _stated = ClassProperty(_Stated)
    _deformation = ClassProperty(_Deformation)
    _plain = ClassProperty(_Plain)
    _takes = ClassProperty(_Takes)
    _surgery = ClassProperty(_Surgery)

    # The container's constants one job reads, defined in its part and read
    # here under the names callers use.
    REWRITABLE_FORMATS = _Embedded.REWRITABLE_FORMATS
    RESIZABLE_MODES = _Embedded.RESIZABLE_MODES
    GRAYSCALE_MODES = _Embedded.GRAYSCALE_MODES
    TAKE_CHAIN = _Takes.TAKE_CHAIN
    DEFORMATION = _Deformation.DEFORMATION
    NODE_ID = _Plain.NODE_ID
    ROOT_SKELETON = _Plain.ROOT_SKELETON
    GEOMETRY_PIVOTS = _Surgery.GEOMETRY_PIVOTS
    HOST_LIGHTING_SLOTS = _Surgery.HOST_LIGHTING_SLOTS

    @classmethod
    def embedded(cls, path: str) -> List[Dict[str, Any]]:
        """Every embedded file: ``{"name", "format", "size", "bytes"}``.

        ``format`` / ``size`` are ``None`` when Pillow cannot decode the
        payload (a sound, a DDS cube map); ``bytes`` is always the embedded
        length.
        """
        return cls._embedded.embedded(path)

    @classmethod
    def downsize(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        max_size: int,
        exempt: Iterable[str] = (),
        png_compress_level: int = 1,
        jpeg_quality: int = 90,
        workers: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Resize every embedded PNG/JPEG whose longest edge exceeds *max_size*.

        The same rule :meth:`MeshConvert.optimize_glb_textures` applies to the
        GLB afterwards -- longest edge to *max_size*, aspect kept, Lanczos, a
        normal map (by its registry filename type here, its slot there)
        resampled as one (``ImgUtils.resize_image(normal_map=True)``), a
        cutout (an Albedo_Transparency here, a MASK or BLEND material's base
        color there) with the color under its holes filled first
        (``alpha_is_transparency=True``) -- so an image this shrinks is one
        that pass would have shrunk anyway;
        pass its ceiling and the deliverable is unchanged. Each image keeps
        its container, so the ``Filename`` the SDK extracts it under still
        describes the bytes. The PNG level defaults low because the result is
        transport: the converter re-embeds it and the texture pass re-encodes
        it, so deflate effort spent here is paid twice and kept nowhere.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place (through a
                sibling ``.part`` and an atomic replace).
            max_size: Longest-edge ceiling in pixels. ``0`` resizes nothing.
            exempt: Image basenames to leave at their authored size.
            png_compress_level: zlib level for re-encoded PNGs (0-9).
            jpeg_quality: Quality for re-encoded JPEGs.
            workers: Decode/encode threads; ``None`` takes the shared encode cap
                (:meth:`ImgUtils.encode_workers`).

        Returns:
            ``{"images", "resized", "before", "after"}`` -- embedded image
            count, how many were rewritten, and the embedded bytes before and
            after. When nothing qualifies the file is not rewritten at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._embedded.downsize(
            src,
            dst,
            max_size=max_size,
            exempt=exempt,
            png_compress_level=png_compress_level,
            jpeg_quality=jpeg_quality,
            workers=workers,
        )

    @classmethod
    def expand_grayscale(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        png_compress_level: int = 1,
        jpeg_quality: int = 95,
        workers: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Re-encode every embedded grayscale PNG/JPEG with color channels.

        Each channel of the result carries the image's own gray value, and an
        alpha channel is kept, so a reader of red, green or blue reads what the
        map meant. A 16-bit map is rescaled over its full range: Pillow's own
        conversion clips everything above 255 to white.

        Why it exists: FBX2glTF 0.13.1 packs a material's occlusion-roughness-
        metallic texture from each map's red, green and blue, and reads a
        channel the decoded image lacks as white. Measured on a Stingray PBS
        quad (roughness a 60..220 ramp, metallic 8): stored as RGB the packed
        texture carries both; stored grayscale -- L, LA, 16-bit or a grayscale
        JPEG -- green and blue are 255 on every texel, roughness 1 and metallic
        1, which renders black under a lightmap. The fault is per map (a
        grayscale roughness beside an RGB metallic whitens roughness alone),
        and it is the common case: Maya's ``GameShader`` splits a packed ORM
        into grayscale maps. The converter reads the embedded copies its SDK
        extracts, so rewriting the payload fixes an FBX from any producer.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            png_compress_level: zlib level for re-encoded PNGs (0-9), low for
                the reason :meth:`downsize` gives.
            jpeg_quality: Quality for re-encoded JPEGs -- high, since nothing
                is resized to hide the extra generation.
            workers: Decode/encode threads; ``None`` takes the shared encode cap
                (:meth:`ImgUtils.encode_workers`).

        Returns:
            ``{"images", "expanded", "before", "after"}`` -- embedded image
            count, how many were rewritten, and the embedded bytes before and
            after. When none is grayscale the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._embedded.expand_grayscale(
            src,
            dst,
            png_compress_level=png_compress_level,
            jpeg_quality=jpeg_quality,
            workers=workers,
        )

    @classmethod
    def reader_records(
        cls,
        channels: Iterable[Tuple[Optional[str], str, Any]],
        nodes: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Each scene record as a reader of the file applies it.

        A file carries the scene's own ``data_export`` at its root and, from
        an assembly export, one ``NS:data_export`` per referenced module (or a
        grouped module's ``data_export`` under its group): that module's
        records as it was last exported alone -- its whole bake, whatever the
        export set. A reader takes each record from the scene's own carrier
        (``SceneStoreBase.is_scene_carrier``), and a module's only where the
        scene's carries none, the first in file order (an engine's
        importer,
        ``_Sidecar._data_export_carrier``; the precedence is
        ``SceneStoreBase.reader_values``), so a module's copy beside the
        scene's is never applied, and a module's ``handoff`` never: it
        describes that module, not the file. A module's copy read alone keeps only the
        entries whose node the file carries (``RecordSpec.narrowed``, by the
        record's ``nodes``: the name exactly, else its namespace-stripped leaf
        -- the appliers' match), and
        a copy with none of them left names nothing: no reader binds it, so
        neither its maps nor its probe belong to the file. The scene's own
        copy is taken as written: its producer scopes it to the export set.

        What the post-write embed ships and the verifier's
        ``fbx_dependencies`` gate expects: an assembly export that left a
        module's objects out embedded the module's maps, or failed the gate
        on them where they could not be found.

        Parameters:
            channels: ``(carrier name, record key, decoded payload)`` for each
                carrier's channel, in file order; a carrier under a group named
                with the nodes above it (``Module|data_export``,
                ``FbxFile.object_path``).
            nodes: The names of the nodes the file carries; ``None`` takes a
                module's copy whole.

        Returns:
            ``{record key: payload}`` -- a module's copy narrowed to the nodes
            the file carries, and left out when none is.
        """
        return cls._records.reader_records(channels, nodes)

    @classmethod
    def dependencies(cls, path: str) -> List[str]:
        """The file names the FBX's scene records name (``SceneRecords.named_files``).

        Read off the file's ``data_export`` carriers as a reader applies them
        (:meth:`reader_records`: the scene's own record wins, a referenced
        module's names only the nodes the file carries): the lightmaps and
        the reflection probe ``lightmaps`` names, the silhouette,
        atlas and horizon maps ``shadows`` names, and every map ``materials``
        names. In record order,
        each name once (compared without case); a name a manifest wrote with
        a folder (one published before 0.11.0) is its file name.

        Parameters:
            path: The FBX to read.

        Returns:
            The file names, folder-less; empty when no record names one.

        Raises:
            ValueError: *path* is not a binary FBX this writer can read.
        """
        return cls._embedded.dependencies(path)

    @classmethod
    def audio_sounds(cls, path: str) -> List[str]:
        """The sounds the FBX's ``audio`` cues play, by the file names they
        are delivered under.

        A cue names its sound by the file the delivery carries
        (``SceneRecords.AUDIO``), so the host resolves each name to its source
        and hands it to :meth:`embed_dependencies` as ``files=[(name, path)]``
        -- the name the consumer matches the sound by. Read off the ONE
        carrier its readers take: the scene's own, else the first that
        carries the record (:meth:`reader_records`: the GLB applier's
        precedence, an engine importer's) -- the scene's own
        record is re-derived from the whole merged scene, so a module's or a
        stray ``data_export1``'s cues are stale and their sounds are not
        shipped. In cue order, each name once. A record of another version
        names nothing (a reader reads one version; the cure is a re-export),
        and says so.

        Parameters:
            path: The FBX to read.

        Returns:
            The sounds' file names; empty when the file carries no cue.

        Raises:
            ValueError: *path* is not a binary FBX this writer can read.
        """
        return cls._embedded.audio_sounds(path)

    @classmethod
    def audio_files(
        cls,
        path: str,
        track_files: Callable[[List[str]], Iterable[Tuple[str, str]]],
        log: Optional[logging.Logger] = None,
    ) -> List[Tuple[str, str]]:
        """``(file name, path)`` of each sound the FBX's cues play
        (:meth:`audio_sounds`), resolved by the host: what
        :meth:`embed_dependencies` takes as ``files``.

        A cue's sound is the file name its host delivers a track under -- the
        track's id with its file's extension -- so each name's stem is asked of
        *track_files*, the host's ``AudioUtils.track_files`` (track ids in,
        ``(track id + extension, path)`` out, a track with no file left out),
        and the file goes in under the record's own spelling, the join key. A
        sound no file answers is warned once and left out.

        Parameters:
            path: The FBX to read.
            track_files: The host's resolver of track ids to their files.
            log: Where the warning goes; this module's logger otherwise.

        Returns:
            ``[(sound, path), ...]`` in cue order.
        """
        return cls._embedded.audio_files(path, track_files, log)

    @classmethod
    def embed(
        cls, src: str, dst: Optional[str] = None, *, files: Iterable[Any]
    ) -> Dict[str, Any]:
        """Embed each of *files* in the FBX as media no material uses.

        Each file becomes a ``Video`` object holding its bytes under its FILE
        NAME (no folder: the deliverable names none) and wired to nothing, so
        every material imports as authored. That is the form an engine's FBX
        importer hands back: measured on 2022.3 and 6000.3 (2026-10-05),
        ``ModelImporter.ExtractTextures`` writes a bare ``Video``'s bytes out
        byte for byte under its file name -- EXR, HDR, 8- and 16-bit PNG
        alike -- while a Texture bound to a known material slot rebinds that
        slot. No form surfaces as a sub-asset of the model; extraction is the
        only way that engine holds embedded media. A sound goes into FBX's own slot
        for one, ``Audio``, placed where the file's ``audio`` record plays it:
        an image's slot made it an empty image in a stock importer.

        A file name the FBX already embeds (a material's own map, or an
        earlier run) is left, compared without case, so embedding again
        changes nothing.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            files: The files to embed: paths, or ``(name, path)`` pairs to
                embed a file under another name.

        Returns:
            ``{"embedded", "present", "bytes"}`` -- the file names added and
            the ones already in the file, in *files*' order, and the bytes
            added. When nothing is added the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
            OSError: A file in *files* cannot be read.
        """
        return cls._embedded.embed(src, dst, files=files)

    @classmethod
    def record(cls, path: str, key: str, placed: bool = False) -> Optional[Any]:
        """The scene record *key* the FBX carries, as a reader applies it.

        Read off the file's ``data_export`` carriers: the scene's own (at the
        file's root), else a module's, the first in file order -- the copy
        :meth:`reader_records` takes (whole here, not narrowed to the nodes
        the file carries). ``None`` when no carrier holds one.

        Parameters:
            path: The FBX.
            key: The record's.
            placed: Whether each entry says where its object stands in the file too
                (``RecordIds.placed``).

        Raises:
            ValueError: *path* is not a binary FBX this reader can parse.
        """
        return cls._records.record(path, key, placed)

    @classmethod
    def records(cls, path: str, keys: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Every scene record the FBX carries, as a reader applies it
        (:meth:`record`'s copy of each, in one read of the file).

        Parameters:
            path: The FBX.
            keys: The records to read; every declared deliverable record
                (``SceneRecords.deliverable()``) when ``None``.

        Returns:
            ``{key: payload}`` for each of *keys* a carrier holds.

        Raises:
            ValueError: *path* is not a binary FBX this reader can parse.
        """
        return cls._records.records(path, keys)

    @classmethod
    def set_record(
        cls,
        src: str,
        key: str,
        payload: Any,
        dst: Optional[str] = None,
        *,
        files: Iterable[Any] = (),
    ) -> Dict[str, Any]:
        """Replace the scene record *key* the FBX carries, embedding *files* in the same write.

        The copy a reader applies (:meth:`record`) is rewritten, as JSON, in
        the carrier that holds it; *files* go in as :meth:`embed` puts them.
        One pass, so a record that starts naming a file is never written
        without it, and every record's ids are drawn anew
        (:meth:`state_records`).

        Parameters:
            src: The FBX to read.
            key: The record (a ``SceneRecords`` key).
            payload: Its new decoded value.
            dst: Where to write; ``None`` rewrites *src* in place.
            files: Files to embed: paths, or ``(name, path)`` pairs.

        Returns:
            ``{"replaced", "embedded", "present", "bytes"}`` -- whether a
            record was replaced (``False``: the file carries no *key* record
            and is left as it was) and :meth:`embed`'s report.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
            OSError: A file in *files* cannot be read.
        """
        return cls._records.set_record(src, key, payload, dst, files=files)

    @classmethod
    def document(cls, path: str, key: str) -> Optional[Any]:
        """The JSON document at the head of the FBX under *key* (:meth:`set_document`), parsed; ``None`` where it holds none.

        Raises:
            ValueError: *path* is not a binary FBX this reader can parse.
        """
        return cls._records.document(path, key)

    @classmethod
    def set_document(
        cls, src: str, key: str, data: Any, dst: Optional[str] = None
    ) -> bool:
        """Write *data* as JSON text at the head of the FBX, under *key*: a
        property of the header's ``SceneInfo``, which an importer reads past
        (measured on three, with a 20 MB document), so nothing of it
        lands in a scene. Written only when that changes the file.

        Returns:
            False for a header that states no ``SceneInfo`` (the file is left
            as it was), else True.

        Raises:
            TypeError: *data* is no JSON value; nothing was written.
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._records.set_document(src, key, data, dst)

    @classmethod
    def note(cls, path: str) -> Optional[Dict[str, Any]]:
        """The note the FBX holds (``HandoffRecord``): the header's
        ``SceneInfo`` property of its name, else -- a file written before the
        note moved to the head -- the scene's own carrier's record of that
        name (:meth:`record`). ``None`` where it holds neither.

        Raises:
            ValueError: *path* is not a binary FBX this reader can parse.
        """
        return cls._records.note(path)

    @classmethod
    def report(cls, path: str) -> List[str]:
        """What a reader says of the FBX at *path*: its note (:meth:`note`)
        compared by name with the records it holds (:meth:`records` of
        ``HandoffRecord.sought``), ``HandoffRecord.report`` -- nothing where
        it holds every record its note names.

        Raises:
            ValueError: *path* is not a binary FBX this reader can parse.
        """
        return cls._records.report(path)

    @classmethod
    def set_note(
        cls, src: str, note: Mapping[str, Any], dst: Optional[str] = None
    ) -> str:
        """Write *note* (``HandoffRecord.block("fbx", ...)``) at the head of
        the FBX: the header's ``SceneInfo`` property of its name, plain JSON
        text in the file's first bytes, which every importer reads past
        (measured: stock DCC and engine importers build the same scene with
        and without it). The one note the file holds: each carrier's copy
        goes. A header stating no ``SceneInfo`` (a writer of ours always finds
        one) keeps it where a file written before holds it, the scene's own
        carrier's copy replaced. Written only when that changes the file.

        Returns:
            Where the note is: ``"header"``, ``"node"``, or ``""`` for a file
            with neither a ``SceneInfo`` nor a note to replace (left as it
            was).

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._records.set_note(src, note, dst)

    @classmethod
    def state_records(
        cls,
        src: str,
        records: Mapping[str, str],
        dst: Optional[str] = None,
        place: Optional[Mapping[str, Sequence[float]]] = None,
    ) -> bool:
        """State *records* in the FBX a host wrote, and none besides.

        They go on the scene's own carrier (``SceneStoreBase.is_scene_carrier``), made
        at the root of a file with none; every record a carrier holds beside them goes,
        a module's too, and a carrier left with nothing. A host's scene keeps what a
        tool stored and is never written for an export, so the file is where the
        records of that write are stated.

        Each entry that says where its object is then points at it by an id the object's
        own node carries, new with every write (:class:`RecordIds`); one the file does
        not have gets none, and is said.

        An ASCII file is written the same way, but holds no ids, and that is said. One
        of FBX 2010 or older in binary is left as it is, and said.

        Parameters:
            src: The FBX to read.
            records: ``{key: text}``, each as its carrier holds it
                (``ExportSnapshot.compose``).
            dst: Where to write; ``None`` rewrites *src* in place. Nothing is written
                where nothing changes.
            place: The ``Lcl`` channels a made carrier stands by, as the host writes a
                node at its scene's origin; by default there with no turn and no scale.

        Returns:
            Whether the file states them.

        Raises:
            ValueError: *src* is an FBX this writer cannot re-emit.
        """
        return cls._records.state_records(src, records, dst, place)

    @classmethod
    def drop_records(cls, src: str, dst: Optional[str] = None) -> List[str]:
        """Take the scene's records out of the FBX: every ``data_export``
        carrier with what it alone owns, the ids its records point at objects
        by, and the embedded files no texture
        samples, which only a record names. The note, where the file holds
        one, then names no record and says they were left out
        (``HandoffRecord.plain``). A carrier with content under it stays, its
        properties gone; the takes one held (:meth:`hold_takes`) another node
        holds, so each is still a clip.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            The keys of the records dropped, sorted. A file with no carrier is
            not written at all, nor is an ASCII one, which this writer cannot
            re-emit (a write that ships the node is binary).

        Raises:
            ValueError: *src* is a binary FBX this writer cannot re-emit.
        """
        return cls._records.drop_records(src, dst)

    @classmethod
    def drop_private(cls, src: str, dst: Optional[str] = None) -> List[str]:
        """Take what is private to the scene out of the FBX: every node named as
        a host's private carrier (``SceneStoreBase.is_carrier``), with what it
        alone owns. No host writes its own -- it is no object there -- but an
        object can bear the name: an older Blender file's, or one an import of
        such a file left. One with content under it stays, its properties gone.
        So does the folder an older lightmap bake kept on each object's marker,
        which a write does not take off a referenced object: the marker stays.

        Run by each host on every FBX it writes; the name is looked for in the
        file's bytes first, so a file without one is never parsed.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            The keys of the properties dropped, sorted (``lightmapInfo.dir``
            for a marker's folder). A file with nothing private
            is not written at all; nor is an ASCII one or one of FBX 2010 or
            older, which this writer cannot re-emit: a warning names it.

        Raises:
            ValueError: *src* is a binary FBX this writer cannot re-emit.
        """
        return cls._records.drop_private(src, dst)

    @classmethod
    def split_pivot_instances(
        cls, src: str, dst: Optional[str] = None, *, tolerance: float = 1e-3
    ) -> Dict[str, Any]:
        """Give each pivot set among a geometry's instances a geometry of its own.

        An instanced mesh is one ``Geometry`` under several Models, and an
        engine's importer brings each node's pivots to its origin through the
        mesh: one engine's moves the shared mesh by ONE instance's pivots, so an
        instance whose pivots differ lands off by the difference. Measured on
        a production office (2026-10-19): ``WALL_D``, its rotate pivot
        131.44 cm below its row's, imported exactly 1.3144 m low, onto the
        wall under it -- where the GLB, whose converter places each node
        itself, put it right. Each further set of :attr:`GEOMETRY_PIVOTS`
        (equal within *tolerance*, in the file's units) gets a copy of the
        geometry wired to its Models; instances that agree stay one mesh. A
        geometry a deformer drives (a skin, blend shapes) is left shared: its
        copy would deform nothing.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            tolerance: How far two pivots may differ and still be one.

        Returns:
            ``{"models", "geometries", "deformed"}`` -- the Models moved onto
            a copy, how many copies were made, and the geometries left shared
            because a deformer drives them (both lists sorted). When nothing
            splits the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._surgery.split_pivot_instances(src, dst, tolerance=tolerance)

    LEGACY_MATERIAL_ROWS = _Stated.LEGACY_MATERIAL_ROWS

    @classmethod
    def legacy_material_values(
        cls, entry: Mapping[str, Any], record: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Tuple[float, ...]]:
        """A ``materials`` record material (one of *record*'s, a glTF
        material) in FBX's legacy terms -- what a stock reader of the file's
        own material reads: the base color as ``DiffuseColor`` x
        ``DiffuseFactor`` (white times the factor's mean over a color map,
        which the reader multiplies in), the emission likewise (the factor
        times its ``KHR_materials_emissive_strength``), and the alpha as every
        reader takes it: ``TransparencyFactor`` one minus it, by a white
        ``TransparentColor`` (a black one where nothing is clear), and ``Opacity``
        it. Some readers multiply the first two, and some read the factor alone,
        to whom a factor of 1 on a solid material is a clear one. Read back through
        ``MaterialFamilies``' ``legacy`` family: the same color, emission and
        alpha."""
        return cls._stated.legacy_material_values(entry, record)

    @classmethod
    def state_materials(cls, src: str, dst: Optional[str] = None) -> Dict[str, Any]:
        """Write each ``materials`` record material onto its FBX material's legacy
        properties (:meth:`legacy_material_values`), so a reader that knows
        only the file's own materials -- an engine's stock FBX import -- sees
        the color, emission and opacity the record states.

        Maya's FBX writer has no mapping for some surfaces: an openPBRSurface
        reaches the file as a gray Lambert placeholder, which a stock reader
        shows gray whatever the material was (measured 2026-10-05, Maya 2025
        -> an engine). The record (the file's own carrier's, else a referenced
        module's, as every reader takes it) names each material as the file
        does, namespace included; a material named only by its leaf joins by
        that. A post-write pass: the scene is not touched.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{"materials": [name, ...]}`` -- the materials stated. When the
            file carries no record, or names none of its materials, it is not
            written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._stated.state_materials(src, dst)

    @classmethod
    def state_presence(
        cls, src: str, dst: Optional[str] = None, logger: Any = None
    ) -> Dict[str, Any]:
        """Write each object's presence, as the ``render_effects`` record states
        it, onto its own ``Visibility``, take by take.

        A reader that knows only FBX -- an engine's stock import, another
        DCC's -- plays that one property, and nothing but it says when an
        object is there: an opacity is a custom attribute, which it does not
        play. So it says what the record does (``EffectKeys.presence``, the
        rule a GLB's and a USD's presence is written by): shown from the
        instant a fade starts rising until it reaches 0. A host's own curve
        could not be trusted to: keyed at the opacity's own keys, a scene's
        mirror of a fade in is off until the fade ENDS, and the object stayed
        hidden through it in every importer (measured in an engine's,
        2026-12-06); Blender's writer writes none at all.

        A switch is written stepped, on whole frames, with a key at each end
        of the take; in every take once one hides the object, so none plays
        another's. An object no take hides gains nothing. A post-write pass:
        the scene is not touched. Each host runs it on every FBX it writes; the
        record is looked for in the file's bytes first, so a file without one is
        never parsed.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            logger: Given, where a file that cannot be stated is warned, nothing
                raised: a host's step, its file already written.

        Returns:
            ``{"models": [name, ...]}`` -- the objects whose ``Visibility``
            changed. With none the file is not written at all.

        Raises:
            ValueError: *src* holds the record and is not a binary FBX this
                writer can re-emit, with no *logger*.
        """
        return cls._stated.state_presence(src, dst, logger)

    @classmethod
    def plain_copy(
        cls,
        src: str,
        dst: str,
        *,
        file_of: Optional[Callable[[str], str]] = None,
        properties: bool = True,
    ) -> Dict[str, Any]:
        """Write *src* to *dst* less every node's place and motion, for an importer
        to make the objects of and :class:`FbxNodes` to stand them.

        Importers read an FBX's meshes, skins, shapes and materials alike, and a
        node's pivots, turns, inherited scale and keys each their own way. The copy
        holds the first and none of the second: every node stands at its parent,
        its mesh in the file's own points, with no takes. Each node says which of the
        file it is in a custom property (:attr:`NODE_ID`), joints that stand at the
        scene's root are put under one group (:attr:`ROOT_SKELETON`), and each
        picture is named by its full path, for the copy is not beside *src*, its
        embedded bytes left out where that file is there.

        Parameters:
            src: The binary FBX to read.
            dst: Where to write the copy.
            file_of: The file to name for a picture found at a path, e.g. an empty
                stand-in for one that is not to be opened; its own path by default.
            properties: Keep the properties a person gave the nodes.

        Returns:
            ``{"path", "root_skeleton"}``: *dst*, and the id of the group the root
            joints were put under (``None`` where the file has none).

        Raises:
            ValueError: *src* is no binary FBX this writer can re-emit.
        """
        return cls._plain.plain_copy(src, dst, file_of=file_of, properties=properties)

    @classmethod
    def state_deformation(
        cls,
        src: str,
        meshes: Mapping[str, Mapping[str, Any]],
        dst: Optional[str] = None,
        *,
        tolerance: float = 1e-4,
        take: str = "Take 001",
    ) -> Dict[str, Dict[str, Any]]:
        """State how each of *meshes* deforms as blend shapes in a written FBX,
        so every reader of the file plays it.

        An FBX holds two deformers a reader plays, a skin and blend shapes. A
        mesh any other thing moves (a lattice, a wave, a hook, a simulation) is
        written once, as it stood, and lands frozen everywhere. Here its points,
        sampled by the host over the frames it plays, become the fewest shapes
        that play them back: the strongest motion of the whole mesh first, until
        no point stands farther off than *tolerance*. A part moved by a lattice
        is one shape, a travelling wave four. They hang on a deformer named after
        the mesh with :attr:`DEFORMATION`. Each shape's weight is keyed on
        every sampled frame, at or above 0, in each take over its window.

        A post-write pass: no scene is touched. The geometry's points, faces and
        materials stay as they were written.

        Parameters:
            src: The FBX to read.
            meshes: ``{name or DAG path: {"times", "points", "rest"}}``, in the
                mesh's own space and the host's unit for it: the *times* sampled,
                in seconds as the file's takes count them; the *points* at each
                (frames x points x 3); and the *rest* the file was written at
                (points x 3), or each pose it may have been (poses x points x
                3), which is how the file's points are known to be these. A mesh
                the file also skins says ``"skinned": True``, its points sampled
                as the skin receives them: a reader plays shapes, then the skin.
            dst: Where to write; ``None`` rewrites *src* in place.
            tolerance: How far a point may land from its sample, as a share of
                the mesh's size (its bounding box's diagonal).
            take: The take to add where the file has none.

        Returns:
            ``{"shapes": {mesh: count}, "still": {mesh: why not}, "near": {mesh:
            distance}}``: the meshes that now play; the ones left as they were
            written, in words; and of the first, any that needed more shapes than
            one mesh is given, with how far its farthest point lands, in the
            file's units. A mesh that does not move is in none. With no shapes the
            file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._deformation.state_deformation(src, meshes, dst, tolerance=tolerance, take=take)

    @classmethod
    def play_deformation(
        cls,
        path: str,
        moving: Mapping[str, Tuple[Sequence[str], str]],
        sample: Callable[[List[str]], Tuple[Mapping[str, Mapping[str, Any]], Mapping[str, str]]],
        *,
        take: str = "Take 001",
        logger: Any = None,
    ) -> Dict[str, int]:
        """Make each mesh that deforms by something no FBX states play in the FBX
        just written at *path*, or be named: the step every host's animated write
        ends on.

        The host says which meshes those are and samples their points; the file
        gains them as blend shapes (:meth:`state_deformation`), in place. One that
        cannot be stated is named in a warning with what deforms it, so none lands
        frozen in silence.

        Parameters:
            path: The FBX just written.
            moving: ``{name or DAG path: (what deforms it, why not)}`` of the
                scene's meshes, whether the write held them or not; *why not* is
                empty for one whose points can be stated.
            sample: Given the ones to sample, returns ``(meshes, refused)``:
                :meth:`state_deformation`'s *meshes*, and ``{mesh: why not}``.
                Not called when there are none.
            take: The take to add where the file has none.
            logger: Where the outcome goes; this module's logger otherwise.

        Returns:
            ``{mesh: shapes}`` of the meshes that now play. Never raises: the
            file is already written, and stays as it was.
        """
        return cls._deformation.play_deformation(path, moving, sample, take=take, logger=logger)

    LIGHT_ROWS = _Stated.LIGHT_ROWS

    @classmethod
    def state_lights(
        cls,
        src: str,
        lights: Mapping[str, Optional[Mapping[str, Any]]],
        dst: Optional[str] = None,
    ) -> Dict[str, List[str]]:
        """Set the rows of each named light (:attr:`LIGHT_ROWS`), as their
        declared type, adding those it lacks. A post-write pass: the scene is
        not touched.

        Parameters:
            src: The FBX to read.
            lights: ``{path: rows}`` -- a light's Model by its path from the
                root (``"|grp|Lamp"``), else by its own name where one light
                alone has it, and the rows to set
                (``MeshConvert.fbx_light_values``); ``None`` for a light the
                caller has no rows for. A Model that holds no light is passed
                over; a path or else a name several lights hold joins none (a
                tie is never guessed).
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{"stated", "unstated", "ambiguous", "animated"}`` -- the paths,
            as given, of the lights set; of those the caller gave no rows
            for; of those that join no light because several hold the path
            or else the name, each of which is left as written; and of those
            left as written because the file animates one of the rows (its
            curves play in the numbers it was written with). When none is set
            the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._stated.state_lights(src, lights, dst)

    @classmethod
    def drop_redundant_properties(
        cls, src: str, markers: Iterable[str] = (), dst: Optional[str] = None, marks: Iterable[str] = ()
    ) -> Dict[str, int]:
        """Remove the user properties a delivered FBX carries that state
        nothing its records do not.

        Two kinds, both the export's own: each of *markers* on every model --
        a property a record restates whole (the lightmap bake's
        ``lightmapInfo`` repeats its ``lightmaps`` entry) -- and every
        empty string on a ``data_export`` carrier, a record cleared in the
        scene whose attribute the FBX writer still ships as a channel holding
        nothing. Anything else a model carries -- another program's
        properties, an artist's own attribute -- stays.

        Parameters:
            src: The FBX to read.
            markers: The user-property names to drop from every model.
            dst: Where to write; ``None`` rewrites *src* in place.
            marks: Those to drop from everything the file holds, a material or a
                mesh as a model: a host's own notes on what it wrote it from.

        Returns:
            ``{"markers", "empty"}`` -- how many of each went, *marks* with the first. When none
            qualifies the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._records.drop_redundant_properties(src, markers, dst, marks)

    @classmethod
    def lod_heights(cls, fbx: Any) -> Dict[str, List[float]]:
        """``{group node name: heights}`` for every LodGroup attribute *fbx*
        states in percent (a distance threshold cannot become a screen height,
        so such a group is left out); each list ends with a cull of 0.

        The reader of :meth:`set_lod_thresholds`' rows (and a DCC's own).

        Parameters:
            fbx: A path, or an :class:`FbxFile` already parsed (the conversion
                hands its one parse of the input: a production FBX takes
                seconds to parse).
        """
        return cls._stated.lod_heights(fbx)

    @classmethod
    def lod_group_rows(cls, heights: Sequence[float]) -> List[Tuple[Any, ...]]:
        """The ``Properties70`` rows of a LodGroup attribute stating *heights*
        (one per level, the cull last), as a DCC's own LodGroup writer spells
        them (measured 2026-11-10): ``ThresholdsUsedAsPercentage``,
        ``WorldSpace``, one ``Thresholds|Level<i>`` in percent per switch and a
        ``DisplayLevels|Level<i>`` row each -- ``(name, type, label, flags,
        value[, unit])``, the one table every writer here emits."""
        return cls._stated.lod_group_rows(heights)

    @classmethod
    def set_lod_thresholds(
        cls,
        src: str,
        heights: Mapping[str, Sequence[float]],
        dst: Optional[str] = None,
    ) -> List[str]:
        """State each LOD group's switch heights on the LodGroup attribute a
        writer left without them.

        A DCC's own LodGroup writer states ``ThresholdsUsedAsPercentage``, one
        ``Thresholds|Level<i>`` per switch in percent and a ``DisplayLevels``
        row each (measured); a writer that states the node type alone (an
        Empty typed ``LodGroup``) leaves the block empty, so every reader of
        the attribute switches at its own defaults. This writes the rows the
        same way; an attribute already stating thresholds keeps its own.

        Parameters:
            src: The FBX to read.
            heights: ``{group node name: heights}`` -- one per level, the cull
                last (``LodChain``); a group of fewer than two is left alone.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            The groups stated, in file order. When none needs it the file is
            not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit, or a
                group's heights do not fall level by level within 0..1.
        """
        return cls._stated.set_lod_thresholds(src, heights, dst)

    @classmethod
    def repair_null_normals(cls, src: str, dst: Optional[str] = None) -> Dict[str, int]:
        """Fill the zero-length normals, binormals and tangents a written FBX carries.

        Maya writes a ``(0, 0, 0)`` normal for each corner of a zero-area face
        (a hard-edged extrude that never moved), and Substance Painter's FBX
        reader (Assimp) then throws that mesh's WHOLE normal layer away and
        recomputes smooth normals, losing every hard edge (measured 2026-10-31;
        Painter's USD reader keeps them). Each null vector takes the vector of
        another corner on the same vertex that has one, else a unit vector: a
        zero-area face draws nothing, so the value only has to be valid.
        Nothing else in the file changes.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{mesh name: vectors filled}`` -- the name of the model the
            geometry is wired to, where there is one. When nothing is null the
            file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._surgery.repair_null_normals(src, dst)

    @classmethod
    def drop_host_lighting_media(
        cls, src: str, dst: Optional[str] = None
    ) -> Dict[str, Any]:
        """Remove the textures only :attr:`HOST_LIGHTING_SLOTS` sample, with their media.

        An embedded-media export carries every file a material samples, and
        Maya's StingrayPBS samples Autodesk's own environment cubes and BRDF
        table in every material: a production office's FBX shipped
        ``specular_cube.png``, ``diffuse_cube.png`` and ``ibl_brdf_lut.png``
        once per material, and an engine extracted them beside the model, where
        nothing reads them (2026-10-19; the GLB build already sweeps them,
        :meth:`MeshConvert.prune_glb_unreferenced_textures`). A texture any
        other slot samples stays, and so does a file another ``Video`` or a
        scene record names (the SDK embeds a file's bytes once, in the first
        ``Video`` naming it), its media left wired to nothing. The slots
        themselves stay on the material, sampling nothing.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{"textures", "media"}`` -- how many textures went and the file
            names of the media that went with them (sorted). When none
            qualifies the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._surgery.drop_host_lighting_media(src, dst)

    SHADER_OBJECTS = _Surgery.SHADER_OBJECTS

    @classmethod
    def drop_materials(cls, src: str, dst: Optional[str] = None) -> Dict[str, Any]:
        """Remove every material, with what only materials use: the geometry alone.

        For a producer whose FBX writer cannot leave materials out: it exports
        the objects themselves, so each keeps the name the scene's records join
        it by, and this takes the shading out of the file. Each material goes
        with its textures, its shader's bindings, the curves that animate any
        of them and the media nothing else names (a lightmap a record names
        stays); each mesh loses its polygons' material
        indices, which name nothing now; and the carriers lose their
        ``materials`` record. A texture something else wears (a light's
        projection) stays.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{"materials", "textures", "media"}`` -- how many of each went,
            the media by file name (sorted). When the file has no shading at
            all it is not written.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._surgery.drop_materials(src, dst)

    @classmethod
    def rename_materials(
        cls, src: str, names: Mapping[str, str], dst: Optional[str] = None
    ) -> int:
        """Give each material *names* lists (``{its name: the new one}``) its new name.

        For a host that keeps a material of its own under a name and hangs a
        file's material of that name on it. Only the material objects change: a
        scene record that names one still names it as the scene does.

        Parameters:
            src: The FBX to read.
            names: ``{name in the file: new name}``; one the file lacks is passed over.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            How many were renamed. At none the file is not written.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._surgery.rename_materials(src, names, dst)

    @classmethod
    def name_lights(cls, src: str, dst: Optional[str] = None) -> int:
        """Name apart each light attribute another light shares a name with.

        Why it exists: FBX2glTF (v0.13.1) takes two light attributes of one
        name, one type and one cone for one light -- their color and intensity
        are not in its key (measured 2026-12-08) -- and a host's FBX writer
        leaves every light attribute unnamed. Two point lights of a host's
        scene, red at 2 and blue at 7, reached the GLB as one light on both
        nodes, the second shining red at 2. Each such attribute takes the name
        of the model holding it, numbered past every other light's name; one
        attribute two models hold keeps one name, the file's own instance: one
        light on two nodes.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            How many were renamed. At none the file is not written.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._surgery.name_lights(src, dst)

    # ---- machine paths ----------------------------------------------------

    @classmethod
    def drop_sounds(cls, src: str, dst: Optional[str] = None) -> int:
        """Remove the FBX's own sounds (:attr:`SOUND_CHAIN`'s ``Audio`` clips and
        their layers) with every connection naming one, the records as they are.

        For a reader that cannot open them: FBX2glTF 0.13.1 crashes on any
        ``Audio`` object, the FBX SDK's own included (measured on Maya 2025's
        export, 2026-12-06). The GLB takes its sounds from the delivery itself.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            How many clips went. With none, and no layer, the file is not
            written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._embedded.drop_sounds(src, dst)

    @classmethod
    def strip_machine_paths(
        cls, src: str, dst: Optional[str] = None
    ) -> Dict[str, List[str]]:
        """Remove the folders of the machine that wrote an FBX from a delivery.

        A writer stamps where it ran: Maya the staging file's path in the
        header's document URLs, its project folder and each map's absolute
        source; Blender its source ``.blend``. A delivery then carries its
        producer's user name and folders to whoever opens it (measured on
        Maya 2025's and Blender 5.1's writes, 2026-11-08). No reader needs
        them: an engine's importer and FBX2glTF read an embedded map from its
        ``Content``. So each absolute path in the header's ``SceneInfo`` is
        blanked, and every field naming an embedded map's file -- its
        ``Video`` (``Filename``, ``RelativeFilename``, ``Path``, ``RelPath``),
        the SDK's content-less second ``Video`` for a file it embedded once,
        and the ``Texture`` each is wired under -- names the bare file name,
        the spelling :meth:`embed_dependencies` writes and an engine extracts
        under; so is each ``Audio`` clip of a sound the file carries. A map the
        file does not carry keeps its path: it is how a reader finds the file.
        A sound it does not carry is found by its ``RelPath``, so its absolute
        ``Path`` is blanked. A binary FBX is rewritten through its records,
        an ASCII one (a Maya preset can write it) as text, line endings kept.

        Weighed: the writers' own path settings -- each governs how a host
        names its map references, never the header's document URLs, and a
        delivery's rule has to hold for every host's file alike; the FBX
        SDK's own property edits, Autodesk's native binding, a dependency
        pythontk cannot take; and a general FBX library -- none maintained
        reads and re-emits a binary FBX in pure Python. So the paths are
        rewritten by the record reader and writer the other post-write passes
        use (:meth:`embed_dependencies`, :meth:`drop_takes`), and an ASCII
        file, which has no maintained parser either, as text.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.

        Returns:
            ``{"document", "media", "kept", "audio"}`` -- the header rows
            blanked, the embedded files' names whose fields changed, the
            maps the file only references, whose absolute paths stay, and the
            sounds it only references, whose absolute ``Path`` was blanked
            (each sorted). When
            nothing changes the file is not written at all.

        Raises:
            ValueError: *src* is neither a binary FBX this writer can re-emit
                nor an ASCII FBX.
        """
        return cls._surgery.strip_machine_paths(src, dst)

    @classmethod
    def embed_dependencies(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        search_dirs: Sequence[str] = (),
        walk_root: str = "",
        files: Iterable[Any] = (),
        logger: Any = None,
    ) -> Dict[str, Any]:
        """Embed every file the FBX's scene records name, so nothing ships beside it.

        The post-write step both Scene Exporters and the engine hand-off run on
        an FBX deliverable. The records name their files by FILE NAME --
        ``lightmaps`` its maps and its reflection probe,
        ``shadows`` its silhouette, atlas and horizon maps, ``materials``
        each material's maps (:meth:`dependencies`) -- and a lighting-only
        bake leaves its maps on no material, so the FBX used to carry none of
        them: the consumer copied them in by hand, or imported unlit with a
        silhouette shadow. A material's own map is usually inside already
        (left as it is); one its slots cannot carry -- an openPBRSurface's --
        goes in here.
        The ``audio`` record then states what went in: its ``media`` is the
        SHA-256 of each audio file the FBX now carries, by the cue's 'sound'
        that names it (:meth:`AudioUtils.media_digests
        <pythontk.AudioUtils.media_digests>`), the bytes an engine compares a
        same-named sound against before it reuses one; a digest of a file no
        longer inside is dropped. Only this pass knows what was embedded, so a
        write without it carries no digest -- a raw export reads as one from
        before them, and an engine binds its clips as it did.
        Each name is resolved the way the GLB appliers resolve it: a packed
        metal / roughness image the export's ``materials`` producer wrote
        into the pack store (``MaterialFamilies.packed_file``), else the first
        of *search_dirs* holding that file (the host's own answer to where
        its maps live), then the FBX's own folder, then -- for what those miss
        -- anywhere under *walk_root* (:meth:`FileDependencies.find_files`; a
        unique hit, never a guess between same-named copies), then the path
        the latest write's material statements give it
        (``MaterialFamilies.source_file``: a map kept outside every folder
        searched; ``MaterialFamilies.locate`` is the rule), and goes in as
        :meth:`embed` puts a file -- under the record's own spelling of the
        name, the join key. A name the FBX already embeds is left as it is;
        one found nowhere is reported and warned, naming *walk_root* (the
        folders tried go to DEBUG, the run log's detail).

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            search_dirs: Folders to resolve the names against, in priority
                order (a DCC's ``LightmapRecords.search_dirs``).
            walk_root: The folder a name those miss is searched for under,
                recursively -- the project's texture root; ``""`` for none.
            files: Further files to embed, for a host whose records name
                their files by something other than a file name: a path (it
                goes in under its file name) or a ``(name, path)`` pair -- an
                audio cue names its sound by the file the delivery carries,
                which the host resolves to its source (:meth:`audio_sounds`).
            logger: Where the outcome goes; this module's logger otherwise.

        Returns:
            ``{"named", "embedded", "present", "missing", "bytes"}`` -- the
            names the records give, the file names added, the ones already
            in the file, the named files found nowhere, and the bytes added.
            When nothing is added the file is not written at all. A file
            without the binary-FBX magic (an ASCII FBX, another format) is
            no file this pass can carry anything in: it is left as it is and
            the report is empty, so a caller handing every delivered file
            here needs no gate of its own.

        Raises:
            ValueError: *src* has the binary-FBX magic but this writer cannot
                re-emit it (truncated, corrupt).
            OSError: *src*, or a file found or named, cannot be read.
        """
        return cls._embedded.embed_dependencies(
            src,
            dst,
            search_dirs=search_dirs,
            walk_root=walk_root,
            files=files,
            logger=logger,
        )

    @classmethod
    def extract_dependencies(cls, src: str, dst_dir: str) -> Dict[str, str]:
        """Write each file the FBX's records name AND embeds into *dst_dir*.

        The reverse of :meth:`embed_dependencies`, for a reader of a DELIVERED
        FBX that joins the records' names against folders -- the GLB build's
        lightmap and shadow appliers. Each file goes out byte for byte under
        the record's spelling of its name; a name the FBX does not embed is
        left out, and so is media no record names (a material's own map is
        the converter's to read).

        Parameters:
            src: The FBX to read.
            dst_dir: An existing folder; same-named files there are replaced.

        Returns:
            ``{file name: path written}``, in record order; empty when the
            records name nothing the file embeds.

        Raises:
            ValueError: *src* is not a binary FBX this writer can read.
            OSError: A file could not be written.
        """
        return cls._embedded.extract_dependencies(src, dst_dir)

    @classmethod
    def extract(
        cls, src: str, dst_dir: str, names: Optional[Iterable[str]] = None
    ) -> Dict[str, str]:
        """Write each of *names* the FBX embeds into *dst_dir*, byte for byte.

        The general form of :meth:`extract_dependencies` (which is this with
        *names* ``None``: the files the records name): a reader that joins
        names against folders -- the GLB build binding a materials record's
        maps -- takes the deliverable's own bytes rather than whatever a disk
        holds under the name. Each file goes out under the spelling asked for,
        joined as a reader joins a record's name (``GlbMedia.fold``: the file
        name, lower-cased); a name the FBX does not embed is left out, and so
        is one two objects embed, their bytes alike or not (a tie no reader
        binds), which is named.

        Parameters:
            src: The FBX to read.
            dst_dir: An existing folder; same-named files there are replaced.
            names: The file names to write; ``None`` takes the records'.

        Returns:
            ``{file name: path written}``, in *names*' order.

        Raises:
            ValueError: *src* is not a binary FBX this writer can read.
            OSError: A file could not be written.
        """
        return cls._embedded.extract(src, dst_dir, names)

    @classmethod
    def drop_takes(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        names: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Remove the named animation takes, and everything only they own.

        Each named ``AnimationStack`` goes with every layer, curve node and
        curve reachable ONLY through dropped owners (an object another take
        still reaches is kept), every connection naming a removed object, its
        ``Takes`` entry, and the removed objects' ``Definitions`` counts. A
        ``Takes/Current`` that named a dropped take points at the first take
        left. Geometry, materials, media and the surviving takes are copied
        byte for byte.

        Why it exists: a file of shots ships one take per shot and no other,
        but a DCC's take split can write its whole-timeline take beside the
        shots' takes, so the exporters drop it after the write -- and
        FBX2glTF bakes EVERY node
        at EVERY frame of EVERY take, so a take left in costs the GLB build
        the whole performance a second time (measured on a production
        assembly, 18 shots, 3723 exported nodes: 1377 s -> 537 s of
        conversion, 491 MB -> 385 MB of converter input).

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            names: Take (``AnimationStack`` display) names to drop. Names the
                file does not carry are ignored. ``None`` drops every take:
                the scene at rest, for a build that reads only that
                (:meth:`MeshConvert.embed_fbx_highlight_probes`).

        Returns:
            ``{"takes", "objects", "connections"}`` -- the take names dropped
            (file order), ``{record name: count}`` removed, and the number of
            connections removed. When no named take is present the file is not
            written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._takes.drop_takes(src, dst, names=names)

    @classmethod
    def keep_takes(
        cls,
        path: str,
        names: Iterable[str],
        logger: Any = None,
    ) -> Optional[Dict[str, Any]]:
        """Leave the written FBX at *path* only the takes *names* declares.

        A file of shots ships one take per shot and no other, but a DCC's
        take split can write its whole-timeline take beside them (Maya's
        ``Take 001``); every take *names* does not hold (case aside) is dropped, in place
        (:meth:`drop_takes`). Run right after the write and before anything
        reads the file -- a GLB is converted from its takes. Nothing is
        dropped when *names* is empty (a scene with no shots: its one
        whole-timeline take ships), when every take is declared, or when
        none is (a file the split never reached keeps the one take it has).
        Never raises: the file is already written, and a take left in it is
        the file as written, not a broken one (``ExportVerifier``'s
        ``check_fbx_takes`` names it).

        Weighed: asking the writer not to write the take -- Maya's FBX plug-in
        writes its whole-timeline take beside every split and has no switch
        for it (``FBXExportSplitAnimationIntoTakes`` adds takes, never
        removes that one); the FBX SDK's own take removal
        (``FbxScene.RemoveAnimStack``), Autodesk's native binding, a
        dependency pythontk cannot take; and leaving it for each reader to
        skip -- an engine's importer and FBX2glTF make a clip of every take, the
        GLB build paying for it in time and size (:meth:`drop_takes`). So the
        take is dropped from the written file by the binary writer the other
        post-write passes use.

        Parameters:
            path: The FBX just written.
            names: The declared take names: one per shot.
            logger: Where the outcome goes; this module's logger otherwise.

        Returns:
            The :meth:`drop_takes` report, or ``None`` when nothing was
            dropped.
        """
        return cls._takes.keep_takes(path, names, logger)

    @classmethod
    def fit_take_windows(
        cls, path: str, logger: Any = None
    ) -> Dict[str, Tuple[float, float]]:
        """Make each take of the written FBX at *path* declare exactly the keys
        it holds, in place.

        A take declares its window twice -- its ``Takes`` entry's
        ``LocalTime`` / ``ReferenceTime`` and its ``AnimationStack``'s
        ``LocalStart`` / ``LocalStop`` / ``ReferenceStart`` /
        ``ReferenceStop`` -- and holds its curves' keys
        (:meth:`FbxFile.take_ticks`). Readers disagree on which they follow:
        an engine's model importer cuts a take's clip by the declared window, a
        GLB converted from the file (FBX2glTF) runs over the keys. Maya's
        writer declares a take with no shots over the playback range whatever
        it holds (measured on Maya 2025 / FBX 2020.3.6, 2026-11-05: keys
        10-100 under a 1-120 playback range, the bake on or off, declared
        1-120; a resampled -10-130 bake held -10-130), so one file gave the engine
        and the GLB two clips. Every declared time is set to the take's key
        extent, measured off the file itself: whatever the writer was asked,
        the file is the account of what it holds (an ancestor the writer
        carried along, keys a bake widened). A take with no keys keeps the
        window it declares; a file whose windows already fit is not
        rewritten. Run on a file whose takes are meant to span what they hold:
        a file of shots declares each shot's own range and is left alone.

        Weighed: moving the host's playback range around the write so its
        writer declares the span itself (a host's retired take fit) is a
        suspend / restore of the artist's scene (CODE_STANDARD section 13),
        and it had to PREDICT the span before the write -- it missed the
        ancestors the plug-in carries along and modeled only keyed curves.
        The FBX SDK's own take API (``FbxAnimStack.SetLocalTimeSpan``) is
        Autodesk's native binding, a dependency pythontk cannot take. A take
        split over a predicted extent (``FBXExportSplitAnimationIntoTakes``)
        predicts as well, and bakes. An engine importer's clip settings
        would make that engine the authority and leave every other reader of the
        file wrong. So the file is rewritten by the binary writer the other
        post-write passes use (:meth:`keep_takes`, :meth:`drop_takes`). Never
        raises: the file is already written, and a take still declaring its
        writer's window is the file as written, warned.

        Parameters:
            path: The FBX just written.
            logger: Where a failure is warned; this module's logger otherwise.

        Returns:
            ``{take: (start, end)}`` in SECONDS, the window each take declares
            once the pass has run; ``{}`` when *path* is missing or cannot be
            read (an ASCII FBX).
        """
        return cls._takes.fit_take_windows(path, logger)

    TRANSFORM_CHANNELS = _Takes.TRANSFORM_CHANNELS

    @classmethod
    def hold_takes(
        cls,
        path: str,
        takes: Optional[Mapping[str, Tuple[float, float]]] = None,
        *,
        shotless: bool = False,
        logger: Any = None,
    ) -> Dict[str, Tuple[float, float]]:
        """Make each take of the written FBX at *path* a clip every reader
        makes, in place: the ``data_export`` carrier holds still over its window.

        A shot that only fades, glows or speaks moves no node. What it plays is
        in the file's records -- ``render_effects``' curves, ``audio``'s cues,
        in seconds from the take's start -- and they need a clip to play on.
        Measured in an engine's importer (2026-12-06): a file whose takes key only
        custom attributes, or nothing, imports with no clip at all, and one
        constant transform curve makes every take arrive, its length its
        window's. Blender's writer leaves out a take that moves nothing; a GLB
        has had its still clips held since the takes became its clips
        (``MeshConvert``'s take spans). So a take no transform curve plays
        across its window is held: one curve on the carrier's translation, at
        its rest, a key at each end -- on the carrier because nothing is drawn
        there and no one moves it. Where one take needs it every take has it:
        a channel one take animates and another does not plays its rest there
        (``ExportVerifier``'s ``check_fbx_take_channels``).

        Weighed: keying the carrier in the scene for the write (a suspend /
        restore of the artist's scene, and Blender's writer drops a constant
        curve); and asking each importer to build the clips from the record
        (every reader of the file but ours would still find none).

        Never raises: the file is already written, and a take left as it was
        is the file as its writer left it, warned. A file with no carrier
        carries no record to play and is left alone.

        Parameters:
            path: The FBX just written.
            takes: ``{take: (start, end)}`` in SECONDS: the window each is to
                play. A take the file lacks is added; one declaring another
                window declares this one. ``None`` takes the file's own.
            shotless: *takes* is the one take of a scene with no shots, which
                is held only where a record plays on it: a prop with nothing
                to play keeps no clip.
            logger: Where the outcome goes; this module's logger otherwise.

        Returns:
            ``{take: (start, end)}`` in seconds of the takes held; ``{}`` when
            none needed it.
        """
        return cls._takes.hold_takes(path, takes, shotless=shotless, logger=logger)

    MERGED_TAKE = _Takes.MERGED_TAKE

    @classmethod
    def merge_takes(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        takes: Optional[Iterable[str]] = None,
        name: Optional[str] = MERGED_TAKE,
        tolerance: float = 1e-4,
        keep: Iterable[str] = (),
    ) -> Dict[str, Any]:
        """Rewrite the file's animation as ONE take: the union of *takes*.

        The import half of :meth:`FbxFile.take_layout`. No DCC merges takes on
        import, and none can be made to: Maya plays the one take
        ``FBXImportSetTake`` names (sequential merge imports REPLACE a curve,
        and a per-take namespace import pasted back lost 63 of 1735 channels
        on a production file), Blender assigns each object the first stack's
        action. So the file is made a one-take file first, and imported once.

        Every key of every merged take stays at its stored time with its
        stored value, flags and slopes (a computed tangent beside a boundary
        aside, below); a time two takes both key (a gap-0
        seam) is kept once. Each channel lands on the kept take's curve -- the
        file's current take when it is merged, else the first merged take --
        and a channel, curve node or layer only a later take has is re-wired
        onto the kept take's layer (curve node, stack). The kept stack's
        ``LocalStart`` / ``LocalStop`` (and ``Reference*``) and its ``Takes``
        entry widen to the union, it becomes ``Takes/Current``, and every
        other stack goes with everything only it owns (:meth:`drop_takes`).
        Geometry, materials and media are copied byte for byte. Between two
        takes' keys -- frames no take keys -- the curve interpolates as the
        earlier take's last key says. A key whose tangent the importer
        computes from its neighbors (Maya's spline, clamped, auto) and whose
        neighbors the merge changed -- a take's end key, the next take's
        first beside it -- is written as a user tangent carrying the slopes
        it plays in its own take (broken at a seam whose sides differ), so
        each take plays as it does alone, between frames too.

        A single-take or covered file needs no merge (``take_layout`` says
        so); merging one take only renames it -- its layer too, where the
        layer bears the take's name (Blender names each layer after its take,
        and its importer names an action ``<object>|<take>|<layer>`` once the
        two differ).

        *keep* leaves takes in the file whole, each its own stack beside the
        merged one: the ``stash`` of a layout, so ONE import carries both what
        plays and the alternatives an importer parks (Blender's makes an
        action per stack and object -- a second import of the same objects
        could only duplicate them).

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            takes: Take names to merge, in any order; ``None`` merges the
                layout's ``live`` takes.
            name: The merged take's name; ``None`` keeps the kept take's own.
            tolerance: As :meth:`FbxFile.take_layout` judges agreement.
            keep: Take names left as they are -- not merged, not dropped. None
                of them may be merged, be named *name*, or share an animation
                object (curve, curve node, layer) with a merged take.

        Returns:
            ``{"path", "take", "takes", "dropped", "channels", "keys",
            "seams", "rewired", "objects", "connections"}`` -- the file
            written, the merged take's name, the takes merged and the takes
            left out (file order; every stack but the kept one and *keep*'s
            goes), the channels written, their keys in all,
            the keys a shared time collapsed, the connections added to re-wire
            what only a dropped take held, ``{record name: count}`` removed
            and the connections removed. With nothing to merge the file is not
            written at all (``path`` ``None``).

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit (a
                cut or corrupt record included), a named take is not in it,
                two of *takes* disagree -- the message names both takes, the
                channel and the frame -- or a *keep* take is merged, named
                *name* or shares an animation object with a merged take.
            OSError: The merged file could not be written or put in place.
        """
        return cls._takes.merge_takes(
            src, dst, takes=takes, name=name, tolerance=tolerance, keep=keep
        )

    INERT_MODEL_CLASSES = _Surgery.INERT_MODEL_CLASSES

    @classmethod
    def drop_apparatus(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        section: Mapping[str, str],
        separator: str = "|",
    ) -> Dict[str, Any]:
        """Remove the rig apparatus *section* names, and everything only it owns.

        The consumer half of :class:`~pythontk.RigMachinery`, run on the file
        instead of on a scene: *section* is what the producer's census named
        (``RigMachinery.classify``, made unambiguous), matched against the
        Models by leaf name, and :meth:`RigMachinery.select` decides with THIS
        file's own facts as the net -- a named node whose subtree holds a mesh
        or other content, an influence of a skin that survives, a carrier of
        in-band data (a scene record's channel), a node such a record names
        (a shadow's contact and source) or an object this writer
        does not own is refused, by name. Each Model that goes takes its whole
        subtree, its attribute, its curve geometry and that geometry's
        deformers, and every animation curve node and curve only it drove;
        every connection naming a removed object, its bind-pose entries (and
        a bind pose they leave empty) and the removed objects' ``Definitions``
        counts go with it. Everything else is copied byte for byte.

        Why it exists: a carrier ships every node of a scene, so a baked rig
        arrives twice -- its motion on the joints, and the controls, IK and
        helper groups that used to make it, each still animated. FBX2glTF bakes
        every node at every frame, so they cost conversion time as well as
        bytes. Measured on a production assembly: ~600 of ~2480 nodes, and half
        its animation data, drove nothing a skin references and held no mesh.

        Parameters:
            src: The FBX to read.
            dst: Where to write; ``None`` rewrites *src* in place.
            section: ``{producer path: kind}`` -- the apparatus, as
                ``RigMachinery.classify`` / ``unambiguous`` returned it.
            separator: The hierarchy separator of *section*'s paths.

        Returns:
            ``{"models", "kinds", "refused", "objects", "connections"}`` -- how
            many Models were removed, ``{kind: count}`` over them, the named
            nodes kept (sorted), ``{record name: count}`` of every object
            removed (Models included) and how many connections went. When
            nothing qualifies the file is not written at all.

        Raises:
            ValueError: *src* is not a binary FBX this writer can re-emit.
        """
        return cls._surgery.drop_apparatus(
            src, dst, section=section, separator=separator
        )

    @classmethod
    def rewrite(cls, src: str, dst: str) -> None:
        """Re-serialize *src* to *dst* unchanged -- the writer's own round trip.

        With nothing replaced every offset lands where it was, so the output
        is byte-identical to the input; that is the invariant a test pins,
        and what makes any later difference attributable to the edit alone.
        """
        with (
            open(src, "rb") as fh,
            mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf,
        ):
            version, roots, footer_id, magic = cls._load(buf)
            with open(dst, "wb") as out:
                cls._write(out, version, roots, footer_id, magic)

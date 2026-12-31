# !/usr/bin/python
# coding=utf-8
"""The media every record whose files ride a GLB shares: its entries
resolved to the file's nodes, and its files carried as bufferViews.

Record-agnostic, so the ``lightmaps`` record, the ``shadows`` record and any
later one go through the one rule and the one writer:

- **Resolution** -- a record's entries (``objects``, ``planes``) to the GLB's
  nodes, each by the id its object carries (:meth:`_Media.record_ids`).
- **Transport** -- each file a record names carried as the bufferView named
  by that file (``SceneRecords.GLB_MEDIA``): found (:meth:`_Media.locate`,
  :meth:`_Media.extract_files`), written (:meth:`_Media.put`), read back
  (:meth:`_Media.held`) and gated (:meth:`_Media.findings`).

One part of :class:`MeshConvert`, composed in ``_mesh_convert.py``; the
record passes reach it through the facade (``self._mc._media``).
"""

import logging
import os
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

# Eager: the signatures name GlbEdit / RecordSpec; SceneRecords is the light
# declaration module every pass reads.
from pythontk.core_utils.engines.scene_export.record_ids import RecordIds
from pythontk.core_utils.engines.scene_export.scene_records import (
    RecordSpec,
    SceneRecords,
)
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit

logger = logging.getLogger(__name__)


class _Media:
    """A record's entries resolved to the GLB's nodes, and its files carried.

    A private part of :class:`MeshConvert`; call it through the facade.
    """

    def __init__(self, mc: type) -> None:
        self._mc = mc  # the facade class: every name it exposes is read through it

    # ------------------------------------------------------------ resolution

    @staticmethod
    def node_parents(gltf: dict) -> Dict[int, int]:
        """``{child index: parent index}`` over every node's ``children``.

        The first parent listed wins: glTF allows a node exactly one, so a
        second is a malformed file rather than a choice to honor.
        """
        parents: Dict[int, int] = {}
        for index, node in enumerate(gltf.get("nodes") or []):
            for child in (node or {}).get("children") or []:
                if isinstance(child, int):
                    parents.setdefault(child, index)
        return parents

    #: What the GLB written of a USD for its geometry alone (``_UsdToGlb.still``) says
    #: of each node: the path of its prim.
    PRIM = "usd_prim"

    def record_ids(self, gltf: dict) -> RecordIds:
        """*gltf*'s nodes as a record points at them, by index: a converter's root
        (``SceneRecords.GLB_CONVERTER_ROOT``) and the child it holds a light on
        (``_Lights.place``) are none of the scene's, and a node of a USD's geometry
        stands at its prim (:attr:`PRIM`)."""
        parents, nodes = self.node_parents(gltf), gltf.get("nodes") or []
        added = {
            index
            for index, node in enumerate(nodes)
            if (
                node.get("name") == SceneRecords.GLB_CONVERTER_ROOT
                if index not in parents
                else self._mc._lights.placed(nodes[parents[index]], node, parents[index])
            )
        }
        bones = {joint for skin in gltf.get("skins") or () for joint in skin.get("joints") or ()}
        prims = [GlbEdit.user_property(node, self.PRIM) for node in nodes]
        return RecordIds.of_tree(
            (
                None if index in added else prims[index] or node.get("name"),
                None if prims[index] or parents.get(index) in added else parents.get(index),
                GlbEdit.user_property(node, RecordIds.KEY),
                index in bones,
            )
            for index, node in enumerate(nodes)
        )

    @staticmethod
    def node_lineage(parents: Dict[int, int], index: int) -> List[int]:
        """*index* and its ancestors, nearest first; a cycle ends the walk."""
        chain, seen = [index], {index}
        while chain[-1] in parents and parents[chain[-1]] not in seen:
            chain.append(parents[chain[-1]])
            seen.add(chain[-1])
        return chain

    def meshes_of(self, gltf: dict, entries: Iterable[Any], field: str = "name") -> Iterator[Tuple[Any, Optional[List[int]]]]:
        """Each of *entries*, a record's, with the mesh nodes of *gltf* that are its own
        object (:meth:`RecordIds.of`), by index; ``None`` where the file has no such
        object, and for what is no entry."""
        ids, nodes = self.record_ids(gltf), gltf.get("nodes") or []
        for entry in entries:
            found = ids.of(entry, field) if isinstance(entry, dict) else ()
            yield entry, [index for index in found if "mesh" in nodes[index]] if found else None

    # ------------------------------------------------------------- transport

    @staticmethod
    def held(gltf: dict, name: str, kind: str = "File") -> Optional[int]:
        """The one bufferView of *gltf* holding the file *name*; ``None`` when
        none does, and -- warned, *kind* naming the file's role -- when several
        do: a tie no reader binds."""
        held = SceneRecords.GLB_MEDIA.views(gltf, name)
        if len(held) > 1:
            logger.warning(
                "%s %r is held by %d bufferViews (%s); no reader binds it.",
                kind,
                name,
                len(held),
                ", ".join(map(str, held)),
            )
            return None
        return held[0] if held else None

    @staticmethod
    def put(
        edit: GlbEdit,
        name: str,
        data: bytes,
        mime_type: str,
        scale: Optional[float] = None,
        kind: str = "File",
    ) -> Optional[int]:
        """The bufferView holding the file *name*: one already there (a
        second pass adds nothing), else *data* appended as the view named by
        the file, its ``extras`` stating its bytes (:class:`GlbMedia`).
        ``None``, warned (*kind* names the file's role), when several views
        hold it -- a tie no reader binds, which another copy would only
        deepen -- or when the GLB's buffer is external."""
        media = SceneRecords.GLB_MEDIA
        if media.views(edit.gltf, name):
            return _Media.held(edit.gltf, name, kind)
        views = GlbEdit.append_bin_views(edit, [data])
        if not views:
            logger.warning("%s %r not embedded: the GLB's buffer is external.", kind, name)
            return None
        view = edit.gltf["bufferViews"][views[0]]
        view[media.name] = media.file_name(name)
        view["extras"] = media.extras(mime_type, scale)
        edit.dirty = True
        return views[0]

    def embed_sounds(
        self,
        edit: GlbEdit,
        src: Optional[str] = None,
        track_files: Optional[Callable[[List[str]], Iterable[Tuple[str, str]]]] = None,
        scratch: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Carry each sound the open GLB's ``audio`` record's cues play as the
        bufferView named by its file (:class:`GlbMedia`, its media type by
        extension: ``AudioUtils.MEDIA_TYPES``), and state the record's
        ``media`` from what the file then carries (:meth:`restate_sounds`),
        as an FBX's and a USD's are: one record, the same in each container.
        A sound already riding the file is carried; another is taken from
        the delivered file *src* (a finished delivery holds it), else from the host's
        *track_files* (``AudioUtils.track_files``: track ids in, ``(track id
        + extension, path)`` out), extracted into *scratch*. A GLB with no
        ``audio`` record is left as it is. The GLB form is a stand-in for one
        glTF lacks: ``core_utils.upstream_patches.GLTF_SOUNDS`` says when to
        retire it.

        Returns:
            ``{"carried": [sound, ...], "missing": [sound, ...]}``, each in
            cue order: the sounds in the file, and those no source held.
        """
        from pythontk.audio_utils._audio_utils import AudioUtils

        report: Dict[str, Any] = {"carried": [], "missing": []}
        audio = SceneRecords.glb_block(edit.gltf, SceneRecords.AUDIO)
        if audio is None:
            return report
        names = AudioUtils.cue_sounds(audio.get("cues"))
        if not names:
            return report
        riding = self.sounds_held(edit, names)
        names = [name for name in names if name not in riding]
        fold = SceneRecords.GLB_MEDIA.fold  # each sound as a reader joins it
        sources: Dict[str, str] = {}
        if names and src and scratch:
            taken = self.taken(src, scratch, names)
            sources.update({fold(name): path for name, path in taken.items()})
        rest = [name for name in names if fold(name) not in sources]
        if rest and track_files is not None:
            found, _ = AudioUtils.sound_files(rest, track_files)
            sources.update({fold(name): path for name, path in found})
        for name in names:
            source = sources.get(fold(name))
            mime = AudioUtils.MEDIA_TYPES.get(os.path.splitext(name)[1].lower())
            if source is None or mime is None:
                report["missing"].append(name)
                continue
            with open(source, "rb") as fh:
                data = fh.read()
            if self.put(edit, name, data, mime, kind="Sound") is None:
                report["missing"].append(name)
        carried = self.restate_sounds(edit)
        order = AudioUtils.cue_sounds(audio.get("cues"))
        report["carried"] = [name for name in order if name in carried]
        if report["missing"]:
            logger.warning(
                "audio: %d sound(s) a cue plays ride no bufferView (no file holds them, or "
                "their type is none a delivery carries): %s.",
                len(report["missing"]),
                ", ".join(report["missing"]),
            )
        return report

    @staticmethod
    def sounds_held(edit: GlbEdit, names: Iterable[str]) -> Dict[str, bytes]:
        """``{name: bytes}`` of each of *names* the open GLB carries: the one
        bufferView named by it (:meth:`GlbMedia.view`)."""
        held: Dict[str, bytes] = {}
        views = edit.gltf.get("bufferViews") or []
        for name in names:
            index = SceneRecords.GLB_MEDIA.view(edit.gltf, name)
            if index is None:
                continue
            spec = views[index]
            start = int(spec.get("byteOffset", 0))
            held[name] = bytes(edit.bin_data[start : start + int(spec["byteLength"])])
        return held

    def restate_sounds(self, edit: GlbEdit) -> Dict[str, bytes]:
        """State the open GLB's ``audio`` record's ``media`` from the sounds
        the file carries (``AudioUtils.with_media``): a digest for each one
        riding it, none for a sound it does not carry -- a copy naming those
        would vouch for bytes the file does not hold (a record lifted off a
        native export's carrier, as the FBX's states them). Silent, and a
        no-op on a file with no such record; the sounds carried, by name.
        """
        from pythontk.audio_utils._audio_utils import AudioUtils

        audio = SceneRecords.glb_block(edit.gltf, SceneRecords.AUDIO)
        if audio is None:
            return {}
        carried = self.sounds_held(edit, AudioUtils.cue_sounds(audio.get("cues")))
        stated = AudioUtils.with_media(audio, carried)
        if stated != audio:
            audio.clear()
            audio.update(stated)
            edit.dirty = True
        return carried

    @staticmethod
    def own_format(name: str, data: bytes, stated: Mapping[str, Any]) -> bytes:
        """The file *name* as it was before it rode a GLB: *data*, the bytes of
        the bufferView holding it, as they are -- but an HDR map's 8-bit web
        encoding (``GlbMedia.hdr_web`` with a ``scale``, what *stated*, the
        view's ``extras``, says) decoded and written back as OpenEXR.

        Raises:
            ImportError: What decodes or writes it is not installed.
            ValueError: A web encoding of a file that is no OpenEXR, or bytes
                that do not decode.
        """
        media = SceneRecords.GLB_MEDIA
        scale = stated.get(media.scale)
        if scale is None:
            return data
        if not name.lower().endswith(".exr"):
            raise ValueError("it rides as a web encoding, and only an .exr is written back from one")
        import io

        import numpy as np
        from PIL import Image

        from pythontk.file_utils.temp_artifacts import TempArtifacts
        from pythontk.img_utils._img_utils import ImgUtils
        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

        if stated.get(media.mime_type) == "image/ktx2":
            with TempArtifacts.scoped("glb_web_map") as scratch:
                source, png = scratch.path(extension=".ktx2"), scratch.path(extension=".png")
                with open(source, "wb") as out:
                    out.write(data)
                with open(Ktx2Encoder.decode(source, png), "rb") as fh:
                    data = fh.read()
        with Image.open(io.BytesIO(data)) as image:
            pixels = np.asarray(image.convert("RGB"))
        return ImgUtils.encode_hdr_exr_pixels(ImgUtils.srgb_to_linear(pixels) * float(scale))

    @staticmethod
    def reader(src: str) -> Any:
        """The class that reads the delivered file *src* -- ``FbxMedia`` for a
        binary FBX, ``UsdDelivery`` for a USD: ``note(path)``,
        ``records(path, keys)`` and ``extract(path, folder, names)`` -- or
        ``None`` for a file neither reads (a text FBX, a stand-in)."""
        from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
        from pythontk.file_utils.usd._usd import USD_EXTENSIONS

        if os.path.splitext(str(src))[1].lower() in USD_EXTENSIONS:
            from pythontk.file_utils.usd.delivery import UsdDelivery

            return UsdDelivery
        if FbxFile.is_fbx(src):
            from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

            return FbxMedia
        return None

    def taken(self, src: str, dst_dir: str, names: Iterable[str]) -> Dict[str, str]:
        """``{name: path}`` of each of *names* the delivered file *src*
        carries, written into *dst_dir* (:meth:`reader`); ``{}`` for a file
        no reader opens."""
        reader = self.reader(src)
        if reader is None:
            return {}
        try:
            return reader.extract(src, dst_dir, names)
        except (ValueError, OSError) as error:
            logger.debug("%s carries nothing readable here: %s", src, error)
            return {}

    def extract_files(
        self, gltf: dict, src: str, dst_dir: str, spec: Optional[RecordSpec] = None
    ) -> List[str]:
        """Write each file *gltf*'s *spec* record names (the ``lightmaps``
        record's by default; any record whose files ride a GLB, by
        ``RecordSpec.files``) that the delivered file *src* carries
        into *dst_dir*; ``[dst_dir]`` when it wrote any, else ``[]`` -- the
        search path the file's own bytes are found on. A GLB built from a
        finished delivery names the drawn probe and its copies, which that
        file alone holds, and the shadow maps the export put in. The record
        is read as the file ships it (its ``data_export`` node's), else off a
        converter's copy, in the current version (``MeshConvert.glb_record``),
        unsaid: the pass that applies it next says why it refuses one."""
        spec = spec or SceneRecords.LIGHTMAPS
        record = self._mc.glb_record(gltf, spec, say=False, shape=False)
        if not record:
            return []
        names = spec.named_files(record)
        return [dst_dir] if names and self.taken(src, dst_dir, names) else []

    @staticmethod
    def locate(dirs: Sequence[str], name: Any) -> Optional[str]:
        """The record's file *name* in the first of *dirs* holding it, else ``None``."""
        basename = SceneRecords.GLB_MEDIA.file_name(name)
        if not basename:
            return None
        return next(
            (
                os.path.join(d, basename)
                for d in dirs
                if os.path.isfile(os.path.join(d, basename))
            ),
            None,
        )

    def findings(
        self,
        gltf: dict,
        spec: RecordSpec,
        checks: Dict[str, Callable[[Dict[str, Any]], Optional[str]]],
        reading: Iterable[str],
        *,
        readers: str,
        without: str,
    ) -> Tuple[List[str], List[str]]:
        """``(problems, notes)``: the files *gltf*'s *spec* record names, held
        to the media transport -- the gate every record whose files ride a
        GLB shares (each record's ``media_findings`` states its own rules).

        A file several bufferViews hold is held by none (a problem); a held
        file's view is put to its check in *checks* (file name -> a callable
        over the view's ``extras`` returning the problem it breaks, or
        ``None``). A file in *reading* -- one an entry this file carries reads
        -- that rides nothing is a note: the build warned of it, and its
        *readers* (``"objects"``, ``"planes"``) go *without* it (``"render
        unlit"``).
        """
        media = SceneRecords.GLB_MEDIA
        where = SceneRecords.glb_address(spec.key)
        views = gltf.get("bufferViews") or []
        problems: List[str] = []
        for name in sorted(checks):
            held = media.views(gltf, name)
            if len(held) > 1:
                problems.append(
                    f"{where}: {len(held)} bufferViews hold {name} (bufferViews "
                    f"{', '.join(map(str, held))}); a reader binds none of them"
                )
                continue
            if not held:
                continue
            extras = views[held[0]].get("extras")
            problem = checks[name](extras if isinstance(extras, dict) else {})
            if problem:
                problems.append(f"{where}: the view of {name} {problem}")
        unshipped = sorted(
            {n for n in reading if n and media.view(gltf, n) is None}
        )
        notes: List[str] = []
        if unshipped:
            notes.append(
                f"{where}: {len(unshipped)} map(s) {readers} in this file read "
                f"ride no bufferView, so they {without}: {', '.join(unshipped)}"
            )
        return problems, notes

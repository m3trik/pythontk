# !/usr/bin/python
# coding=utf-8
"""FBX or USD -> GLB: the one build every GLB deliverable goes through.

The Scene Exporters' GLB output and the live WebXR preview are the same file
made for two audiences -- the target platform and the artist checking it --
and they used to reach it by two chains: the exporter's ``create_glb`` and the
preview deliverer's pass registry, each calling :class:`MeshConvert` in its
own order with its own extras (one downsized the FBX first, one pruned dead
textures, one bound the lightmaps outside the conversion). Every "the preview
shows X but the export ships Y" of the last month was a gap between those two.

:class:`GlbPipeline` is the single chain, and the callers hand it dials only:

    downsize  -- ``FbxMedia.downsize`` the FBX's embedded textures to the
                 texture ceiling FIRST, so the converter and every pass after
                 it read a 2K file rather than a 4K one (measured on a
                 production assembly: the push went from 419 s to 333 s);
    convert   -- ``MeshConvert.fbx_to_glb`` with the host's live lightmap
                 folders and a *report*: one edit session running the alpha
                 repair, image dedupe, the materials record, the handoff the
                 FBX's own record implies, the dead-texture sweep, lightmaps,
                 shadow rigs, visibility gates,
                 fades, the skin and tangent repairs and the animation
                 manifest, in the order their own docstrings justify;
    reduce    -- ``MeshConvert.reduce_glb_animations`` when the caller names a
                 key tolerance: the converter bakes a key on every frame, and
                 each clip keeps only the keys its interpolation needs to
                 reproduce every sample within that bound;
    optimize  -- ``MeshConvert.optimize_glb_textures`` LAST, on the closed
                 file, because a KTX2 payload is opaque to every PIL-based pass
                 and nothing may follow the encode.

A USD source (a delivered package or a layer) takes the same chain with its own
converter, ``MeshConvert.usd_to_glb``, whose passes are the FBX's, and no
downsize: the texture pass holds the ceiling.

A failed conversion or texture pass raises: a deliverable that silently shipped
280 MB where the preview showed 8.71 is the outcome one of the old chains
actually produced, and the callers' own logs are where the reason belongs. The
payload stage is the exception -- the downsize is a speed win whose output
the conversion would reach anyway (the texture ceiling re-applies the size),
so its failure is a warning and the original FBX is read.

The GLB's clips are its FBX's takes: one per shot, named after it, each
converted as it stands -- the takes are the clips, so none is stripped from
the converter's input and none rebuilt after it.

The GLB says what its FBX says: the materials its ``materials`` record
states, the handoff -- source and lighting -- its ``handoff`` record states,
so no producer hands the build an account of the scene beside the file.
"""

from __future__ import annotations

import os
import shutil
import time
from contextlib import contextmanager
from functools import partial
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.logging_mixin import LoggingMixin
from pythontk.file_utils.temp_artifacts import TempArtifacts


class GlbPipeline(LoggingMixin):
    """FBX or USD -> GLB, with every deliverable's passes, for every deliverable."""

    @staticmethod
    def _mesh_convert():
        """The converter, imported on use: it pulls in the managed-binary installer."""
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        return MeshConvert

    @staticmethod
    @contextmanager
    def _timed(timings: Dict[str, float], stage: str) -> Iterator[None]:
        """Add the block's wall time to ``timings[stage]``, in seconds."""
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            timings[stage] = round(timings.get(stage, 0.0) + elapsed, 3)

    @staticmethod
    def publishes_as_authored(source: str) -> bool:
        """Whether :meth:`build` publishes *source* unchanged: a finished GLB
        has answered every pass an FBX translation needs, so none runs on it
        (no texture pass, no encoder)."""
        return os.path.splitext(str(source))[1].lower() == ".glb"

    @staticmethod
    def reads_usd(source: str) -> bool:
        """Whether :meth:`build` converts *source* as a USD stage."""
        from pythontk.file_utils.usd._usd import USD_EXTENSIONS

        return os.path.splitext(str(source))[1].lower() in USD_EXTENSIONS

    @classmethod
    def build(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        sidecar: Optional[Dict[str, Any]] = None,
        rendering: Optional[Dict[str, Dict[str, Any]]] = None,
        data_export: Optional[Dict[str, Any]] = None,
        lightmap_dirs: Sequence[str] = (),
        shadow_dirs: Sequence[str] = (),
        texture_params: Optional[Dict[str, Any]] = None,
        key_tolerance: Optional[float] = None,
        downsize: bool = True,
        scratch_path: Optional[Callable[[str], str]] = None,
        release_source: Optional[Callable[[str], Any]] = None,
        progress: Optional[Callable[[str], Any]] = None,
        logger: Any = None,
        hdr_codec: Any = None,
        lights: Optional[Sequence[Mapping[str, Any]]] = None,
        track_files: Optional[Callable[[List[str]], Iterable[Tuple[str, str]]]] = None,
    ) -> Dict[str, Any]:
        """Build the GLB for *src* and report what each stage did.

        Parameters:
            src: The exported FBX or USD (a ``.usdz`` delivery or a layer). What
                is said of the FBX below holds for either.
            dst: Where the GLB goes; ``None`` writes it beside *src*.
            sidecar: A handoff block to embed in place of the one the FBX's
                own record implies (:meth:`MeshConvert.fbx_to_glb`); ``None``,
                every export's case, reads it off the file.
            rendering: The export's choices over the lighting recipe, laid
                over what the FBX's handoff states -- a preview's GLB rows.
            data_export: ``{channel key: value or None}`` overlaid on the file's
                in-band channels before any pass reads them
                (:meth:`MeshConvert.overlay_data_export`). ``None`` builds from
                what the FBX carried.
            key_tolerance: Reduce every clip's keys to what reproduces its
                samples within this bound (``MeshConvert.reduce_glb_animations``;
                meters for translation / scale, quaternion components for
                rotation). ``None`` keeps the converter's per-frame keys. The
                summary lands in the report's ``"animation"``.
            lightmap_dirs: Where the host keeps its maps NOW, forwarded to the
                lightmap and shadow appliers as their search directories --
                after the folder holding the files the FBX itself embeds for
                its records (a delivered FBX ships nothing beside it).
            shadow_dirs: Searched for a shadow rig's maps after the copies the
                FBX embeds, forwarded to :meth:`MeshConvert.fbx_to_glb` -- a host building
                from a STAGED copy passes the deliverable's own folders
                (:meth:`MeshConvert.fbx_media_dirs`), which "beside the FBX"
                no longer reaches.
            texture_params: ``optimize_glb_textures`` kwargs (``image_format``,
                ``max_size``, ``ktx2_fallback`` ...); ``None`` takes
                :meth:`MeshConvert.web_delivery_texture_params`. Its ``max_size``
                is also the downsize ceiling, so nothing is lost the texture
                pass would have kept.
            downsize: Shrink the FBX's embedded textures to the ceiling before
                converting. Off when the FBX carries no embedded media anyway;
                a USD is never rewritten.
            scratch_path: ``extension -> path`` allocator for the downsized FBX.
                ``None`` uses a scoped :class:`TempArtifacts` store swept when the
                build returns; a caller passing its own allocator owns the file
                (it is listed in the report's ``"scratch"``).
            release_source: Called with *src* once the downsized copy has
                superseded it and nothing here will read it again -- the caller
                decides whether it may be deleted (a producer's durable file
                must not be). Peak scratch is then one FBX, not two.
            progress: Called with a short message before each stage.
            logger: Logger for the stage lines; the class logger otherwise.
            hdr_codec: What encodes the lightmaps and the reflection probe
                (:meth:`MeshConvert.apply_glb_lightmaps`): a host whose Python
                has no cv2 -- Blender's -- hands its own image writer, or every
                map is warned "not encoded" and the GLB ships unlit. ``None`` is
                :class:`ImgUtils` (cv2).
            lights: The export's lights, in memory, forwarded to
                :meth:`MeshConvert.fbx_to_glb` (:meth:`MeshConvert.drawn_lights`
                takes them): drawn into the probe the FBX's record names.
                ``None`` draws none.
            track_files: The host's resolver of the ``audio`` record's sounds
                (``AudioUtils.track_files``: track ids in, ``(track id +
                extension, path)`` out), for a sound *src* does not embed
                (``MeshConvert.fbx_to_glb``); ``None`` carries only those it
                embeds.

        Returns:
            ``{"glb", "src", "scratch", "downsized", "materials",
            "sidecar", "lightmaps", "lightmap_manifest", "animation",
            "textures", "data_export", "dependencies", "lights_left_out",
            "timings"}`` -- the
            GLB written, the FBX the
            converter actually read, the
            scratch files minted, the downsize report (or ``None``), what each material
            took from the ``materials`` record
            (:meth:`MeshConvert.apply_glb_materials`; ``[]`` for a file the
            reader cannot parse), an old envelope's per-section outcome
            (``{}`` otherwise), the lightmap coverage
            (:meth:`MeshConvert.lightmap_report`), the lightmap manifest
            corrected to what the GLB ships (``None`` without one: the scene's
            own record of the export keeps it; the GLB states its lightmaps
            once, in ``data_export.lightmaps``), the key-reduction summary
            (``None`` without a tolerance), the texture-pass summary, the
            in-band channel keys a *data_export* overlay replaced (``[]`` when
            none landed), the files the FBX embeds for its records that the
            appliers read from it (``[]`` when none), the nodes whose light
            the GLB does not carry (named once, in *logger*), and the seconds each
            stage took, in the order they
            ran and never overlapping: ``"downsize"``,
            ``"fbx2gltf"`` and ``"passes"`` (the conversion's two halves --
            ``"convert"`` whole when the converter reports no split; a USD's
            converter is ``"usd2glb"``),
            ``"reduce"``, ``"textures"``, and ``"total"``. A ``.glb`` source
            reports under the same keys, with every stage as not run and only
            its ``"copy"`` timed.

        Raises:
            OSError, RuntimeError, ValueError: from the conversion or the
            texture pass -- the deliverable did not get made.
        """
        MeshConvert = cls._mesh_convert()
        log = logger or cls.logger
        params = dict(texture_params or MeshConvert.web_delivery_texture_params())
        report: Dict[str, Any] = {
            "glb": None,
            "src": src,
            "scratch": [],
            "downsized": None,
            "materials": [],
            "sidecar": {},
            "lightmaps": None,
            "lightmap_manifest": None,
            "animation": None,
            "textures": None,
            # The in-band channels an overlay replaced (``data_export=``);
            # empty when none was asked for, AND when one was asked for but
            # never landed (a finished-GLB source, a skipped overlay). A caller
            # previewing something the scene does not carry reads this to know
            # whether what it published shows it.
            "data_export": [],
            # The files the source's records name that it carries itself, read
            # out for the appliers: a delivery ships nothing beside it.
            "dependencies": [],
            # The lights the GLB does not carry (those its conversion could not state),
            # named once here, where the caller reads its log.
            "lights_left_out": [],
            # Seconds per stage, as they ran. Recorded rather than left to a
            # profiler: the push's cost table in docs/webxr_preview.md was
            # measured by wrapping these methods by hand, and a question that
            # is asked after every slow push should be answered by the push.
            "timings": {},
        }
        timings: Dict[str, float] = report["timings"]
        started = time.perf_counter()

        def _say(message: str) -> None:
            if progress is not None:
                progress(message)

        # A GLB is already the deliverable, so the build is the identity and
        # every stage reports honestly that it did nothing. This exists so
        # there is ONE delivery path: without it a finished .glb has to bypass
        # the pipeline entirely, and a bypass is where "the preview shows X but
        # the export ships Y" comes back. Each pass below repairs something an
        # FBX translation loses, and a GLB has already answered all of them --
        # re-running them would re-encode textures the author chose.
        #
        # COPIED to *dst* rather than reported in place: the caller owns dst
        # and may move it (the deliverer does exactly that once the server has
        # it), and moving the user's own file out from under them is the one
        # unrecoverable thing this function could do.
        if cls.publishes_as_authored(src):
            _say("GLB: already built, publishing as authored…")
            log.info("Source is already a GLB; publishing it unchanged.")
            if data_export:
                # Said, not swallowed: an overlay the passes never run to read
                # would otherwise publish the file as if it had been honored.
                log.warning(
                    "data_export overlay (%s) ignored: a finished GLB is "
                    "published as authored, with no pass to read it.",
                    ", ".join(sorted(data_export)),
                )
            if dst and os.path.abspath(dst) != os.path.abspath(src):
                with cls._timed(timings, "copy"):
                    shutil.copyfile(src, dst)
                report["glb"] = dst
            else:
                report["glb"] = src
            timings["total"] = round(time.perf_counter() - started, 3)
            return report

        own_scratch = (
            None
            if scratch_path is not None
            else TempArtifacts("glb_pipeline", policy="scoped")
        )
        media = TempArtifacts("glb_pipeline_media", policy="scoped")
        try:
            allocate = scratch_path or (
                lambda extension: own_scratch.path(extension=extension)
            )
            # The FBX's own copies of the files its records name first, as a
            # manifest's own folders are; the host's folders after them.
            lightmap_dirs = [
                *cls._embedded_dependencies(src, media, report, log),
                *lightmap_dirs,
            ]

            def supersede(path: str) -> None:
                """A payload stage replaced *path* as the converter's input."""
                if path == src:
                    if release_source is not None:
                        release_source(src)  # the caller's file: their call
                elif own_scratch is not None:
                    own_scratch.release(path)  # our intermediate: peak is one copy

            if downsize:
                with cls._timed(timings, "downsize"):
                    cls._downsize(
                        report["src"], params, allocate, supersede, report, log, _say
                    )

            usd = cls.reads_usd(src)
            kind = "USD" if usd else "FBX"
            _say(f"GLB: converting the {kind}…")
            log.info("Converting %s to GLB...", kind)
            conversion: Dict[str, Any] = {}
            converting = time.perf_counter()
            # A DCC has no tty: a prompting install would raise on the first
            # conversion instead of installing. A USD's converter is pxr's.
            convert_source = (
                MeshConvert.usd_to_glb
                if usd
                else partial(MeshConvert.fbx_to_glb, overwrite=True, auto_install=True, prompt=False)
            )
            glb = convert_source(
                report["src"],
                # Beside the CALLER's file, not the converter's input: a payload
                # stage may have swapped in a scratch copy, and "beside the
                # input" would then deliver the GLB into the temp dir.
                dst=dst or os.path.splitext(src)[0] + ".glb",
                sidecar=sidecar,
                rendering=rendering,
                data_export=data_export,
                lightmap_dirs=lightmap_dirs,
                shadow_dirs=shadow_dirs,
                track_files=track_files,
                report=conversion,
                hdr_codec=hdr_codec,
                lights=lights,
            )
            convert = time.perf_counter() - converting
            # The converter's own split, when it reports one: the subprocess
            # and the passes answer different questions (the first moves with
            # what the DCC exports, the second with this package). Whatever
            # the split leaves out -- resolving the binary -- is the converter's.
            passes = (conversion.get("timings") or {}).get("passes")
            if passes is None:
                timings["convert"] = round(convert, 3)
            else:
                timings["usd2glb" if usd else "fbx2gltf"] = round(max(convert - passes, 0.0), 3)
                timings["passes"] = round(passes, 3)
            report["glb"] = glb
            report["materials"] = list(conversion.get("materials") or [])
            stated = report["materials"]
            if stated:
                missing = sorted({m for r in stated for m in r.get("missing") or ()})
                log.info(
                    "Materials: %d set as the materials record states them%s.",
                    len({r["material"] for r in stated}),
                    f"; {len(missing)} map(s) not found" if missing else "",
                )
            report["sidecar"] = conversion.get("sidecar") or {}
            report["lightmaps"] = conversion.get("lightmaps")
            report["lightmap_manifest"] = conversion.get("lightmap_manifest")
            report["data_export"] = list(conversion.get("data_export") or [])
            report["lights_left_out"] = list(conversion.get("lights_left_out") or [])
            if report["lights_left_out"]:
                getattr(log, "notice", log.info)(
                    MeshConvert.LIGHTS_LEFT_OUT.format(
                        names=", ".join(report["lights_left_out"])
                    )
                )

            if key_tolerance:
                _say("GLB: reducing animation keys…")
                with cls._timed(timings, "reduce"):
                    report["animation"] = MeshConvert.reduce_glb_animations(
                        glb, key_tolerance
                    )

            carrier = str(params.get("image_format") or "WEBP")
            # Original names no container, so the line names none.
            named = "" if carrier.upper() == MeshConvert.ORIGINAL_IMAGE_FORMAT else f"{carrier} "
            _say(f"GLB: {named}texture pass…")
            with cls._timed(timings, "textures"):
                summary = MeshConvert.optimize_glb_textures(glb, **params)
            report["textures"] = summary
            log.info(
                MeshConvert.describe_texture_pass(
                    summary,
                    carrier,
                    params.get("max_size") or 0,
                    secondary_max_size=params.get("secondary_max_size") or 0,
                    uastc_rdo=params.get("uastc_rdo"),
                    uastc_rdo_dictionary=params.get("uastc_rdo_dictionary"),
                )
            )
        finally:
            if own_scratch is not None:
                own_scratch.cleanup(force=True)
            media.cleanup(force=True)
        timings["total"] = round(time.perf_counter() - started, 3)
        return report

    @classmethod
    def _embedded_dependencies(cls, src, media, report, log) -> list:
        """``[folder]`` holding what *src* carries for its records, else ``[]``.

        A delivery carries every file its records name and nothing beside it
        (``FbxMedia.embed_dependencies``, ``UsdDelivery.package``), while the
        lightmap and shadow appliers join the names against folders -- so a GLB
        built from it elsewhere (a preview of a delivered file) came out unlit
        with the bake inside its own source. Read before the downsize, whose
        copy holds them smaller. The files go to *media* (a scratch store
        swept when the build returns). An unreadable source is the conversion's
        to report: here it simply adds nothing.
        """
        reader = cls._mesh_convert()._media.reader(src)
        if reader is None:
            return []
        folder = media.dir_path()
        try:
            written = reader.extract(src, folder)
        except (OSError, ValueError, RuntimeError) as error:
            log.warning("The files %s carries were not read: %s", os.path.basename(src), error)
            return []
        report["dependencies"] = list(written)
        if not written:
            return []
        log.info(
            "Converter input: %d file(s) the records name, read from the source "
            "itself: %s.",
            len(written),
            ", ".join(written),
        )
        return [folder]

    @classmethod
    def _downsize(cls, src, params, allocate, release_source, report, log, say) -> None:
        """Rewrite *src*'s embedded textures at the ceiling into a NEW scratch FBX.

        Never in place: a producer that handed over a durable file keeps it
        untouched. A source that is not a binary FBX (a test stub, an ASCII
        export, a path that is not there yet) is left alone without a word;
        a ceiling of zero means nothing to do.
        """
        from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        ceiling = int(params.get("max_size") or 0)
        if not ceiling or not FbxFile.is_fbx(src):
            return
        say("GLB: downsizing embedded textures…")
        scratch = allocate(".fbx")
        try:
            outcome = FbxMedia.downsize(src, scratch, max_size=ceiling)
        except Exception as error:  # noqa: BLE001 -- a speed win, never the build
            log.warning("Payload texture downsize skipped: %s", error)
            return
        report["downsized"] = outcome
        if not outcome["resized"]:
            return  # nothing qualified, so nothing was written
        report["scratch"].append(scratch)
        report["src"] = scratch
        if release_source is not None:
            release_source(src)
        log.info(
            "Payload textures: %d of %d embedded image(s) downsized to %dpx, "
            "%.1f MB -> %.1f MB.",
            outcome["resized"],
            outcome["images"],
            ceiling,
            outcome["before"] / 1e6,
            outcome["after"] / 1e6,
        )

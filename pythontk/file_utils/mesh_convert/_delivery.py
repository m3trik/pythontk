# !/usr/bin/python
# coding=utf-8
"""What a delivered file carries, stated on the GLB converted from it.

A converter writes the geometry, the motion and the materials its source's
format states; everything else a delivery says rides in its scene records and
the files they name. :meth:`_Delivery.state` is the one sequence that states
those in the GLB, whichever converter wrote it: an FBX's
(:meth:`MeshConvert.fbx_to_glb`) and a USD's (:meth:`MeshConvert.usd_to_glb`)
take the same passes in the same order, so one scene's GLB says the same
through either.

One job of :class:`MeshConvert`, composed in ``_mesh_convert.py``; it reaches
the other passes through the facade it holds (``self._mc``).
"""

import logging
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit
from pythontk.file_utils.temp_artifacts import TempArtifacts

logger = logging.getLogger(__name__)


class _Delivery:
    """The passes that state a delivery's records on its GLB.

    A private part of :class:`MeshConvert`; call it through the facade.
    """

    def __init__(self, mc: type) -> None:
        self._mc = mc  # the facade class: every name it exposes is read through it

    def state(
        self,
        edit: GlbEdit,
        src: str,
        *,
        take_spans: Optional[Mapping[str, float]] = None,
        effect_offsets: Optional[Mapping[str, float]] = None,
        own_curves: Sequence[Dict[str, Any]] = (),
        own_materials: Optional[List[Mapping[str, Any]]] = None,
        lod_heights: Any = None,
        lods: bool = True,
        sidecar: Optional[Dict[str, Any]] = None,
        rendering: Optional[Mapping[str, Mapping[str, Any]]] = None,
        data_export: Optional[Dict[str, Any]] = None,
        lightmaps: bool = True,
        lightmap_dirs: Sequence[str] = (),
        shadow_dirs: Sequence[str] = (),
        report: Optional[Dict[str, Any]] = None,
        hdr_codec: Any = None,
        lights: Optional[Sequence[Mapping[str, Any]]] = None,
        strip_lights: bool = False,
        track_files: Optional[Callable[[List[str]], Iterable[Tuple[str, str]]]] = None,
    ) -> None:
        """State what *src* carries on the open GLB *edit* converted from it.

        Each pass is guarded: a failure is warned and the next still runs, so
        none costs a successful conversion. Run inside
        ``_Sidecar.said_once``: several passes read one record.

        Parameters:
            edit: The open GLB, its geometry, motion and images as the
                converter left them.
            src: The delivered file it was converted from
                (``_Media.reader``): its note, and the files its records name.
            take_spans: ``{take: seconds}`` each take's clip must span.
            effect_offsets: ``{take: seconds}`` each take's effect curves
                shift by, where the converter's clip starts off the take's
                start; none where each clip starts with its take.
            own_curves: When *src* itself shows its objects
                (``_Visibility.fbx_curves``), for those no record says it of.
            own_materials: The statements of *src*'s own materials
                (``_FbxMaterials._read_statements``): read off *src* when
                ``None``, and ``[]`` where the converter read them itself.
            lod_heights: The LOD groups' switch heights
                (``FbxMedia.lod_heights``); ``None`` is the default ladder.
            lods: State the LOD groups in ``MSFT_lod``.
            sidecar, rendering, data_export, lightmaps, lightmap_dirs,
            shadow_dirs, report, hdr_codec, lights, strip_lights,
            track_files: As :meth:`MeshConvert.fbx_to_glb` takes them.
        """
        take_spans = dict(take_spans or {})
        # Ahead of EVERY pass that reads an in-band channel (sidecar,
        # lightmaps, clips, gate, fades): each reads "out of the
        # deliverable itself", so an overlay placed after any one of
        # them would build that pass from the scene and the rest from
        # the overlay.
        if data_export:
            try:
                overlaid = self._mc.overlay_data_export(edit.gltf, data_export)
            except Exception as exc:  # noqa: BLE001
                logger.warning("data_export overlay skipped: %s", exc)
            else:
                if overlaid:
                    edit.dirty = True
                    logger.info(
                        "data_export overlay: %s stated for this build "
                        "(not what the file carried).",
                        ", ".join(overlaid),
                    )
                # Reported, not just logged: a caller that asked for
                # an overlay can only tell it landed by reading the
                # file back, and the one that asks -- a panel's
                # preview -- has to say so in ITS result instead.
                if report is not None:
                    report["data_export"] = list(overlaid)
        # Every take a shot names is a clip of its name, ahead of every
        # pass that writes into clips (a preview's curves, the gates,
        # the fades): FBX2glTF writes none for a take that holds
        # still, and its shot would leave the page. A take no shot
        # names gets none it lacks (a static write's).
        owed: List[str] = []
        if take_spans:
            try:
                owed = self._mc._animation._shot_takes(edit.gltf, list(take_spans))
                if owed:
                    self._mc._animation._synthesize_clips(edit.gltf, owed)
                    edit.dirty = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("Take clips not made: %s", exc)
        # Right after the overlay (a panel's preview states its own
        # record), ahead of the passes that read it: the render
        # effects' curves, off the record and the file's own keys, each
        # take's shifted to its clip's t=0, and every clip they play in
        # a clip of the file -- a write with no animation carries none,
        # and the page plays it as one -- held to its take's end like a
        # take's.
        effect_curves: Dict[str, Any] = {}
        try:
            effect_curves, made = self._mc._visibility.record_clips(
                edit.gltf,
                self._mc._visibility.record_curves(
                    self._mc._visibility.with_own(
                        self._mc.glb_record(edit.gltf, SceneRecords.VISIBILITY), own_curves
                    ),
                    effect_offsets or {},
                ),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Render effects' clips skipped: %s", exc)
        else:
            if made:
                take_spans = {**take_spans, **made}
                owed = [*owed, *made]
                edit.dirty = True
        # The materials, stated once: the ``materials`` record the
        # file carries states each material it names -- produced from
        # the scene as staged for the write, the statement the delivery
        # itself carries -- and an FBX's own materials, read into the
        # same families, state the rest (a USD's are the converter's:
        # *own_materials* ``[]``). Every material takes it whole, its
        # maps read out of the file itself, before anything records
        # image indices. A file no reader parses (an ASCII FBX) states
        # nothing: the converter's reading stands. Guarded like every
        # pass here: a failure costs the materials their statement,
        # never the conversion.
        written = None
        if self._mc._media.reader(src) is not None:
            try:
                _stated, written = self._mc._fbx_materials._apply_fbx_materials(
                    edit, src, lightmap_dirs, read=own_materials
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Materials record skipped: %s", exc)
            else:
                if report is not None:
                    report["materials"] = written
        # The note: the caller's, else the one the file's own implies
        # -- its source and what it left out, in this file's
        # addresses. It names the records the file holds once every
        # pass has run (the tail of this session).
        try:
            self._mc._sidecar._warn_destructive_orms(
                edit,
                described=[
                    r["material"] for r in written or () if r.get("orm")
                ],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("ORM check skipped: %s", exc)
        try:
            handoff = (
                self._mc._sidecar._handoff_of(sidecar)
                if sidecar
                else self._mc._sidecar._source_note(edit.gltf, src)
            )
            if handoff:
                # Named last, once every pass has added its block
                # (_finish_glb_handoff, below).
                self._mc._write_glb_handoff(edit, handoff)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB handoff skipped: %s", exc)
        # Sweep images no material samples, BEFORE anything pays to
        # re-encode them. An embedded-media export carries every wired
        # file texture, which for a StingrayPBS scene includes
        # Autodesk's own environment maps (``diffuse_cube``,
        # ``specular_cube``, ``ibl_brdf_lut`` -- ~2.6 MB a file);
        # FBX2glTF re-embeds them and glTF has no slot for them to
        # land in. After the materials, which unbind the converter's
        # own maps, and before the lightmap and shadow passes, which
        # add images of their own.
        try:
            self._mc.prune_glb_unreferenced_textures(edit)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB texture prune skipped: %s", exc)
        if lightmaps:
            # What the record asks for OF THIS GLB: only the record can
            # say what was wanted. Only when someone will read it.
            coverage = None
            if report is not None:
                try:
                    coverage = self._mc.lightmap_manifest_coverage(edit)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("GLB lightmap coverage skipped: %s", exc)
            # Guarded like the alpha repair: a lightmap failure must
            # never cost the sidecar or the conversion. The files the
            # record names as the file carries them are searched first:
            # a finished delivery's drawn probe and copies exist only there.
            store = TempArtifacts("glb_lightmap_media", policy="scoped")
            try:
                own = self._mc._media.extract_files(
                    edit.gltf, src, store.dir_path()
                )
                bound = self._mc.apply_glb_lightmaps(
                    edit,
                    search_dirs=[*own, *lightmap_dirs],
                    hdr_codec=hdr_codec,
                    lights=lights,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("GLB lightmaps skipped: %s", exc)
                bound = []
            else:
                if bound:
                    logger.info(
                        "Lightmaps: %d object(s) lit, the record and "
                        "its maps in the file.",
                        len({r["entry"] for r in bound}),
                    )
            finally:
                store.cleanup(force=True)
            if coverage is not None:
                report["lightmaps"] = self._mc.lightmap_report(coverage, bound)
        # A file carries the lights it was exported with; a caller that
        # asks for none (strip_lights) gets each light's node named in its
        # report.
        left_out = []
        if strip_lights:
            try:
                left_out = self._mc.strip_glb_baked_lights(edit)
            except Exception as exc:  # noqa: BLE001
                logger.warning("GLB light strip skipped: %s", exc)
        if report is not None:
            report["lights_left_out"] = list(left_out)
        elif left_out:
            logger.info(self._mc._lights.STRIPPED.format(names=", ".join(left_out)))
        # After the lightmaps, whose media writer it shares: the
        # record as it stands and every file it names, by name, so
        # no later pass can renumber what it carries. Unconditional
        # and self-feeding like the lightmap pass: no record, no-op.
        # The files the record names as the FBX embeds them are
        # searched first, then the caller's and the stage's folders.
        store = TempArtifacts("glb_shadow_media", policy="scoped")
        try:
            own = self._mc._media.extract_files(
                edit.gltf, src, store.dir_path(), SceneRecords.SHADOWS
            )
            shadows = self._mc.apply_glb_shadows(
                edit,
                own_dirs=own,
                search_dirs=[
                    *shadow_dirs,
                    *self._mc.fbx_media_dirs(src),
                    *lightmap_dirs,
                ],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB shadow rigs skipped: %s", exc)
        else:
            if shadows:
                logger.info(
                    "Shadow rigs: the %s record (%d plane(s)) and its "
                    "maps in the file.",
                    SceneRecords.SHADOWS.key,
                    len(shadows.get("planes") or []),
                )
        finally:
            store.cleanup(force=True)
        # The record as it stands, by name alone, so its place in the
        # chain is free of the image and animation passes (and of the
        # node strip below); self-feeding like the shadow pass: no
        # channel, no-op.
        try:
            articulated = self._mc.apply_glb_articulation(edit)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB articulated rigs skipped: %s", exc)
        else:
            if articulated:
                logger.info(
                    "Articulated rigs: the %s record (%d rig(s)) in "
                    "the file.",
                    SceneRecords.ARTICULATION.key,
                    len(articulated.get("rigs") or []),
                )
        # BEFORE the animation manifest, which reports what each clip
        # holds: a shot whose only content is visibility is empty until
        # this has run, and would be reported empty and passed over as
        # the file's default clip.
        try:
            self._mc._visibility.gate(edit, effect_curves, own=bool(own_curves))
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB visibility skipped: %s", exc)
        # After the gate (which makes a fading node present) and before
        # the manifest (which reports a clip carrying only a fade as
        # having content rather than as an empty shot).
        try:
            faded = self._mc.apply_glb_fades(edit, curves=effect_curves)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB render effects skipped: %s", exc)
        else:
            if faded:
                logger.info(
                    "Render effects: %d node(s) and %d material(s) "
                    "animated by %d %s channel(s).",
                    faded["nodes"],
                    faded["materials"],
                    faded["channels"],
                    SceneRecords.TRANSPORT.glb,
                )
        # After every pass that writes a take's channels, before the
        # prune: a take clip whose channels end before its take does,
        # or that has none (a take that holds still), is held to its
        # end, so the page lists it and plays it for its length.
        if take_spans:
            try:
                self._mc._animation._hold_take_spans(edit, take_spans, shots=owed)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Take clips not held: %s", exc)
        # LAST of the writers and BEFORE the manifest: every pass above
        # can only ADD channels (clips, visibility, fades), so what is
        # still hollow here is hollow for good -- and glTF forbids it.
        try:
            self._mc.prune_glb_animations(edit)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB animation prune skipped: %s", exc)
        # After the prune, for the same reason the prune is where it is:
        # every pass above can only ADD channels, so the ones that never
        # move are all present and final here. A clip PINS the pose of
        # what it does not animate, which two keys say as well as
        # thousands -- and a baked export writes one key per frame per
        # node per clip (measured on a production assembly: 13,187 of
        # 22,654 channels constant, 16.6 MB spent saying nodes stood
        # still). Unconditional and self-feeding like the passes around
        # it: byte-exact by construction (it collapses only a channel
        # whose every element has the same bit pattern, keeps the clip's
        # own end times so no duration moves, and refuses a layout it
        # cannot prove), so there is no flag for a caller to forget.
        try:
            self._mc.compact_glb_animations(edit)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB animation compaction skipped: %s", exc)
        # Skinning data no node binds, then the skeleton roots of the
        # skins that remain. Structural (it reads which nodes bind a
        # skin), so correct wherever no later pass binds or unbinds one;
        # here so the prune's repack copies the smallest BIN this session
        # holds, after the animation passes have released what they drop.
        try:
            self._mc.prune_glb_unused_skins(edit)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB skin prune skipped: %s", exc)
        try:
            self._mc.fix_glb_skin_skeletons(edit)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB skin skeleton repair skipped: %s", exc)
        # Every shipped tangent, against its UVs: FBX2glTF writes w = +1
        # on every vertex, so each mirrored UV shell read its normal
        # map with green inverted, and passes a DCC's zero tangents
        # through. Structural like the skin repairs, and here for their
        # reason -- its in-place rewrite copies the smallest BIN this
        # session holds.
        try:
            self._mc.fix_glb_tangents(edit)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB tangent repair skipped: %s", exc)
        # Unconditional and self-feeding, like the lightmap pass: it
        # reads the take list out of the file and no-ops on a GLB with
        # no animation, so there is no flag for a caller to forget.
        try:
            animation = self._mc.apply_glb_animations(edit)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB animation manifest skipped: %s", exc)
        else:
            if animation:
                shots = {s["clip"] for s in animation["shots"]}
                clips = {
                    a.get("name") for a in edit.gltf.get("animations") or []
                }
                logger.info(
                    "Animation: the %s record: %d shot(s), "
                    "%d with a clip of their name, at %s fps.",
                    SceneRecords.SHOTS.key,
                    len(shots),
                    len(shots & clips),
                    animation.get("fps", "no stated"),
                )
        # Every other record a GLB carries as it stands (the audio
        # cues: one layout, two containers), copied off the carrier
        # before the strip below takes it, and before the handoff,
        # which names the blocks the file carries.
        try:
            # Without its lightmap pass a file holds no map, so it
            # names none (the record leaves with the carrier below).
            carried = self._mc._carry_glb_records(
                edit.gltf,
                skip=() if lightmaps else (SceneRecords.LIGHTMAPS.key,),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB record carry skipped: %s", exc)
        else:
            if carried:
                edit.dirty = True
                logger.info(
                    "Records: %s carried into the GLB as its source "
                    "holds them.",
                    ", ".join(carried),
                )
        # The sounds the carried audio record's cues play, as the FBX
        # embeds them, else as the host resolves them: each the
        # bufferView named by its file, the record's digests restated
        # from what rode -- one record, the same in each container.
        store = TempArtifacts("glb_sounds", policy="scoped")
        try:
            sounds = self._mc._media.embed_sounds(
                edit, src, track_files, store.dir_path()
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB sounds skipped: %s", exc)
        else:
            if report is not None:
                report["sounds"] = sounds
            if sounds["carried"]:
                logger.info(
                    "Sounds: %d the cues play, in the file.",
                    len(sounds["carried"]),
                )
        finally:
            store.cleanup(force=True)
        # The LOD groups in MSFT_lod, after every pass that binds by
        # name in the node tree (lightmaps, articulation, fades, the
        # manifest, the record carry): it takes the lower levels out of
        # the tree, and a reader without the extension draws LOD0.
        if lods:
            try:
                grouped = self._mc.apply_glb_lods(edit, heights=lod_heights)
            except Exception as exc:  # noqa: BLE001
                logger.warning("GLB LOD groups skipped: %s", exc)
            else:
                if grouped["groups"]:
                    logger.info(
                        "LODs: %d group(s), %d level(s) in MSFT_lod: %s.",
                        grouped["groups"],
                        grouped["levels"],
                        ", ".join(grouped["names"]),
                    )
        # LAST, once every pass has read the FBX's records and stated
        # them in glTF's own terms: the handoff names the blocks this
        # file carries, and what the records left on the nodes -- the
        # carrier's channels, the baked objects' markers, a carrier
        # left empty -- leaves, so the file states each thing once. Each
        # guarded alone: a note that fails never keeps the FBX's copies.
        try:
            if report is not None:
                # What the scene's own record of this export keeps:
                # the record as the file ships it (its probe drawn), but for
                # its ids, which are of that file alone.
                report["lightmap_manifest"] = SceneRecords.LIGHTMAPS.without_ids(
                    SceneRecords.glb_block(edit.gltf, SceneRecords.LIGHTMAPS)
                )
            self._mc._finish_glb_handoff(edit, rendering)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB note skipped: %s", exc)
        try:
            stripped = self._mc.strip_fbx_records(edit.gltf)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GLB record strip skipped: %s", exc)
        else:
            if stripped:
                edit.dirty = True
                # A carrier left bare goes with its samplers: the bytes
                # only they read (a no-op when nothing is orphaned).
                self._mc._compact_bin(edit)

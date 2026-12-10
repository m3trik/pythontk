# !/usr/bin/python
# coding=utf-8
"""The web-delivery texture pass: downsize and re-encode a GLB's images.

Owns the delivery policy (format, size ceilings, Basis/UASTC choices per
semantic) and :meth:`optimize_glb_textures`, which applies it and declares
the texture-container extensions it binds.

One job of :class:`MeshConvert`, composed in ``_mesh_convert.py``; it reaches
the other passes through the facade it holds (``self._mc``).
"""

import hashlib
import io
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit, GlbTarget

logger = logging.getLogger(__name__)


class _Textures:
    """Web-delivery texture pass and its policy.

    A private part of :class:`MeshConvert`; call it through the facade.
    """

    #: Longest edge a web deliverable's textures keep, the container they are
    #: re-encoded to, and whether a KTX2 image also carries a PNG/JPEG twin
    #: (no). See :meth:`web_delivery_texture_params` for why each is a named
    #: constant rather than each producer's own literal.
    WEB_DELIVERY_MAX_SIZE = 2048
    WEB_DELIVERY_FORMAT = "WEBP"
    #: The ``image_format`` that names no container: each image keeps the one
    #: it has (:meth:`optimize_glb_textures`). What a delivered GLB's Texture
    #: File Type row means by Original.
    ORIGINAL_IMAGE_FORMAT = "ORIGINAL"
    #: A decoder's name for a file that is another container to a GLB: a JPEG
    #: holding more than one picture (a camera's) is still a JPEG.
    _SAME_CONTAINER = {"MPO": "JPEG"}
    #: The image types glTF 2.0 itself reads: what a texture's plain ``source``
    #: must be for a reader without the texture's extension.
    _CORE_MIMES = ("image/png", "image/jpeg")
    WEB_DELIVERY_KTX2_FALLBACK = False
    #: A LOWER ceiling for the packed data maps (:attr:`SECONDARY_SEMANTICS`);
    #: 0 = the same ceiling as everything else. Off by policy: which maps may
    #: lose resolution is a lookdev call the producer makes per deliverable.
    WEB_DELIVERY_SECONDARY_MAX_SIZE = 0
    #: UASTC RDO lambda (``--uastc_rdo_l``) for the KTX2 encodes; None = off.
    #: Off by policy: it trades a measured quality cost for bytes (ORM packs
    #: -30% at 1.0 at PSNR 50/44/48 dB, a noisy normal map only -3.5%) at 3-4x
    #: the encode time -- the producer's call, not the container's.
    WEB_DELIVERY_UASTC_RDO: Optional[float] = None
    #: RDO dictionary size (``--uastc_rdo_d``) whenever an RDO lambda is on;
    #: None = toktx's own (4096). The dictionary is where RDO's time goes.
    #: Measured through this pass on a production set's own maps (8 normals
    #: at 4K, 8 ORM packs at 2K, lambda 1, 2026-09-19): 245 s -> 129 s at
    #: 1024 for +2.2% image bytes (normals +1.8%, ORM +3.5%); 256 bought only
    #: 20 s more for +4.6%. A web export is time-bound, and the maintainer's
    #: call is that those bytes do not justify the time; a standalone map tool
    #: exposes the dial instead.
    WEB_DELIVERY_UASTC_RDO_DICTIONARY: Optional[int] = 1024

    #: Slot semantic -> (Basis codec, sRGB transfer) for KTX2 mode. The glTF
    #: structural twin of ``MapOptimizer.resolve_compression``'s registry rule:
    #: ETC1S only where a lossy codec is safe (perceptual sRGB color), UASTC
    #: for normals and linear data, and -- the ``None`` row -- UASTC + sRGB for
    #: an image nothing samples, where a mislabel must at least not band it.
    BASIS_BY_SEMANTIC: Dict[Optional[str], Tuple[str, bool]] = {
        "color": ("ETC1S", True),
        "data": ("UASTC", False),
        "normal": ("UASTC", False),
        None: ("UASTC", True),
    }

    #: (Basis codec, sRGB transfer) a LIGHTMAP takes in KTX2 mode; None keeps
    #: every lightmap in a lossless container. UASTC because the atlases are
    #: among the larger resident images (a 2048 atlas: 22.4 MB as RGBA8 + mips,
    #: 5.6 MB as UASTC), never ETC1S or RDO. Measured on three production
    #: atlases against the HDR bake, after the viewer's intensity multiply:
    #: UASTC 0.48-1.52% median error vs the lossless container's 0.45-1.33%,
    #: dark-quartile low-frequency error 0.23-1.78% vs 0.12-0.75%, at ~1.7x
    #: the wire bytes; ETC1S was 2-5x the error and RDO 1.0 doubled the dark
    #: tail. UASTC level 4 matched level 2 at 20x the encode time.
    LIGHTMAP_BASIS: Optional[Tuple[str, bool]] = ("UASTC", True)

    #: Semantic precedence when one image is sampled by several slots: the
    #: quality/correctness-critical use wins the encode.
    _SEMANTIC_RANK: Dict[str, int] = {"color": 0, "data": 1, "normal": 2}

    #: The semantics a secondary (lower) size ceiling applies to: the packed
    #: data maps -- metallic-roughness and occlusion -- smooth masks that read
    #: the same at half the resolution. NOT normals, which carry the surface
    #: detail a resample visibly softens (toktx caps their RDO for the same
    #: reason), and not color, the perceptual detail.
    SECONDARY_SEMANTICS: Tuple[str, ...] = ("data",)

    #: Slot semantics a chroma-subsampled codec may be used on. The WebP twin of
    #: :attr:`BASIS_BY_SEMANTIC`'s ETC1S row, and deliberately the same rule --
    #: lossy only where the channels ARE color and the eye is the judge. An
    #: image nothing samples (semantic ``None``) is off the list for the reason
    #: the ``None`` row above takes UASTC: a mislabel should cost bytes, not
    #: pixels.
    #:
    #: The glTF-structural twin of ``MapRegistry.is_lossy_safe``, which decides
    #: the same question for a map on DISK by its filename type. Neither can
    #: stand in for the other: a GLB image has no filename, only the slots that
    #: sample it, and the registry rule cannot see a slot. The registry's own
    #: measurement stands for both -- a 4K normal at WebP q95 deviates by
    #: 122/255 against 9/255 for a base color.
    LOSSY_SAFE_SEMANTICS = frozenset({"color"})

    #: WebP save kwargs for everything else. Lossless WebP still comes in well
    #: under the source PNG, so this is a container win rather than a size cost
    #: against the authored map. In lossless mode ``quality`` is encoder
    #: EFFORT, not fidelity: measured over a production room's 29 images,
    #: 75 wrote the same 27.7 MB as 100 in 14% less time, and the encodes
    #: are this pass's critical path (one 2K normal map is ~10 s of it).
    #: ``exact`` keeps the color under a clear texel, which WebP drops by
    #: default and a filtered or mipmapped cut-out edge samples.
    LOSSLESS_WEBP: Dict[str, Any] = {"lossless": True, "quality": 75, "exact": True}

    def __init__(self, mc: type) -> None:
        self._mc = mc  # the facade class: every name it exposes is read through it

    def drop_glb_texture_fallbacks(self, glb: GlbTarget) -> Dict[str, int]:
        with self._mc.open_glb(glb) as edit:
            gltf = edit.gltf
            textures = gltf.get("textures") or []
            if not textures:
                return {"textures": 0, "images": 0, "bytes": 0}
            touched = 0
            for texture in textures:
                extension = (texture.get("extensions") or {}).get("KHR_texture_basisu")
                if not isinstance(extension, dict):
                    continue
                if not isinstance(extension.get("source"), int):
                    continue
                if isinstance(texture.get("source"), int):
                    del texture["source"]
                    touched += 1
            if not touched:
                return {"textures": 0, "images": 0, "bytes": 0}

            required = gltf.setdefault("extensionsRequired", [])
            if "KHR_texture_basisu" not in required:
                required.append("KHR_texture_basisu")
            used = gltf.setdefault("extensionsUsed", [])
            if "KHR_texture_basisu" not in used:
                used.append("KHR_texture_basisu")
            edit.dirty = True

            before = len(gltf.get("images") or [])
            result = self._mc.prune_glb_unreferenced_textures(edit)
            dropped = before - len(gltf.get("images") or [])
            reclaimed = int((result or {}).get("bytes") or 0)
            logger.info(
                "Textures: dropped %d PNG/JPEG fallback(s) beside their KTX2 "
                "twin, reclaiming %.2f MB -- KHR_texture_basisu is now "
                "REQUIRED, so the reader must support it.",
                dropped,
                reclaimed / 1048576.0,
            )
            return {"textures": touched, "images": dropped, "bytes": reclaimed}

    def _image_semantics(self, edit) -> Dict[int, str]:
        """Map image index -> the strongest slot semantic sampling it.

        The structural classification KTX2 mode encodes by: "color" (base
        color / emissive), "data" (metallic-roughness / occlusion), "normal".
        An image referenced from several slots takes the highest
        :attr:`_SEMANTIC_RANK`; one referenced by nothing is absent (the
        caller's lookup default handles it). Slot walks go through
        ``image_for_texture`` so prior WebP/KTX2 bindings resolve to the same
        image a loader would sample.
        """
        semantics: Dict[int, str] = {}
        rank = self._SEMANTIC_RANK

        def note(ref: Optional[dict], semantic: str) -> None:
            if not ref:
                return
            src = edit.image_for_texture(ref.get("index"))
            if src is None:
                return
            current = semantics.get(src)
            if current is None or rank[semantic] > rank[current]:
                semantics[src] = semantic

        for mat in edit.gltf.get("materials") or []:
            pbr = mat.get("pbrMetallicRoughness") or {}
            note(pbr.get("baseColorTexture"), "color")
            note(mat.get("emissiveTexture"), "color")
            note(pbr.get("metallicRoughnessTexture"), "data")
            note(mat.get("occlusionTexture"), "data")
            note(mat.get("normalTexture"), "normal")
        return semantics

    def _cutout_images(self, edit) -> Set[int]:
        """The images whose alpha is coverage: those only MASK and BLEND
        materials sample, and only as their base color.

        The color under a cutout's holes is never seen, only read by a
        filter, so a resample fills it from the nearest visible texel first
        (``ImgUtils.resize_image(alpha_is_transparency=True)``). An OPAQUE
        material ignores alpha and shows the color under it, and any other
        slot reads the texels as they are, so an image either samples keeps
        that color as found.
        """
        cutouts: Set[int] = set()
        kept: Set[int] = set()
        for mat in edit.gltf.get("materials") or []:
            base = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
            coverage = mat.get("alphaMode") in ("MASK", "BLEND")
            for ref in edit.texture_infos(mat):
                src = edit.image_for_texture(ref["index"])
                if src is not None:
                    (cutouts if coverage and ref is base else kept).add(src)
        return cutouts - kept

    def _uastc_rdo_for(
        self, semantic: Optional[str], uastc_rdo: Optional[float]
    ) -> Optional[float]:
        """The RDO lambda a UASTC encode of *semantic* takes: the caller's,
        capped at :attr:`UASTC_RDO_NORMAL_MAX` for a normal map; None = off."""
        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

        return Ktx2Encoder.rdo_for(uastc_rdo, normal_map=semantic == "normal")

    def describe_texture_pass(
        self,
        summary: Dict[str, Any],
        image_format: str,
        max_size: int = 0,
        secondary_max_size: int = 0,
        uastc_rdo: Optional[float] = None,
        uastc_rdo_dictionary: Optional[int] = None,
    ) -> str:
        original = str(image_format).upper() == self._mc.ORIGINAL_IMAGE_FORMAT
        named = "each in its own container" if original else f"as {image_format}"
        if not summary and original:
            within = f" (all within {max_size}px)" if max_size else ""
            return f"GLB textures delivered {named}: none re-encoded{within}."
        if not summary:
            return (
                f"GLB texture pass ({image_format}) changed nothing: no "
                "embedded image improved on its original bytes."
            )
        resized = summary.get("resized") or 0
        named_secondary = False
        if not max_size:
            # "Never CLAMP", which is not "never resample": Secondary Map Size
            # is a row of its own and still caps the data maps it names, and
            # KTX2 snaps every non-exempt image down to a power of two
            # whatever the ceiling (KHR_texture_basisu needs multiple-of-4
            # edges and a full mip pyramid). An unconditional "pixels
            # untouched" here is the same false claim this method exists to
            # remove -- over the delivery modes where a silently halved map
            # is what someone would go looking for.
            causes = []
            if secondary_max_size:
                causes.append(f"data maps to {secondary_max_size}px")
            if str(image_format).upper() == "KTX2":
                causes.append(f"power-of-two edges for {image_format}")
            if resized:
                did = f"{resized} resampled down"
                if causes:
                    did += f" ({'; '.join(causes)})"
                    named_secondary = bool(secondary_max_size)
            else:
                did = "container only, pixels untouched"
        elif resized:
            did = f"{resized} resampled down to fit {max_size}px"
        else:
            did = f"none resampled - all were already within {max_size}px"
        dials = []
        if secondary_max_size and not named_secondary:
            dials.append(f"data maps capped at {secondary_max_size}px")
        if uastc_rdo:
            dials.append(
                f"UASTC RDO lambda {uastc_rdo:g}"
                + (
                    f" (dictionary {uastc_rdo_dictionary})"
                    if uastc_rdo_dictionary
                    else ""
                )
            )
        if dials:
            did += "; " + ", ".join(dials)
        media = summary.get("media") or 0
        return (
            f"GLB textures delivered {named}: "
            f"{summary['images']} image(s), "
            f"{summary['bytes_before'] / 1e6:.1f} MB -> "
            f"{summary['bytes_after'] / 1e6:.1f} MB ({did})"
            + (f"; {media} lightmap(s) re-encoded losslessly" if media else "")
            + "."
        )

    def _reconcile_texture_extensions(self, gltf: Dict[str, Any]) -> None:
        """Re-derive the texture-container extension declarations from the bindings.

        ``extensionsUsed`` and ``extensionsRequired`` are claims about what a
        file's textures ACTUALLY carry, and every re-encode can invalidate
        them. Declaring them incrementally -- each pass appending what it just
        did -- cannot retract a superseded pass's claim: a WebP delivery
        requires ``EXT_texture_webp`` (nothing core-readable survives it), a
        later KTX2 pass re-encodes past those bindings, and the requirement
        outlived the last binding needing it. glTF 2.0 makes
        ``extensionsRequired`` a **subset** of ``extensionsUsed``, so that
        leftover did not merely warn -- it shipped a file demanding a
        capability it no longer declared, which stock validators reject.

        Derived instead, from the only place the truth lives (the textures):

        - **used** when some texture binds the extension;
        - **required** only when some binding of it has no core-readable
          ``source`` for a stock reader to degrade to -- by construction a
          ``source`` survives beside a container extension only when it points
          at a real PNG/JPEG twin.

        Both arrays carry ``minItems: 1``, so one emptied of this class's
        extensions is removed rather than shipped as ``[]``. Idempotent, and
        self-healing on a file that arrives with stale declarations.
        """
        textures = gltf.get("textures") or []
        for name in self._mc.TEXTURE_CONTAINER_EXTENSIONS:
            bindings = [t for t in textures if name in (t.get("extensions") or {})]
            claims = (
                ("extensionsUsed", bool(bindings)),
                ("extensionsRequired", any("source" not in t for t in bindings)),
            )
            for key, holds in claims:
                declared = gltf.get(key) or []
                if holds and name not in declared:
                    declared.append(name)
                    gltf[key] = declared
                elif name in declared and not holds:
                    declared.remove(name)
                if key in gltf and not gltf[key]:
                    del gltf[key]

    def web_delivery_texture_params(
        self,
        image_format: Optional[str] = None,
        max_size: Optional[int] = None,
        ktx2_fallback: Optional[bool] = None,
        secondary_max_size: Optional[int] = None,
        uastc_rdo: Optional[float] = None,
        uastc_rdo_dictionary: Optional[int] = None,
    ) -> Dict[str, Any]:
        return {
            "image_format": self._image_format_id(image_format)
            or self._mc.WEB_DELIVERY_FORMAT,
            "max_size": (
                self._mc.WEB_DELIVERY_MAX_SIZE if max_size is None else int(max_size)
            ),
            "ktx2_fallback": (
                self._mc.WEB_DELIVERY_KTX2_FALLBACK
                if ktx2_fallback is None
                else bool(ktx2_fallback)
            ),
            "secondary_max_size": (
                self._mc.WEB_DELIVERY_SECONDARY_MAX_SIZE
                if secondary_max_size is None
                else int(secondary_max_size)
            ),
            "uastc_rdo": (
                self._mc.WEB_DELIVERY_UASTC_RDO
                if uastc_rdo is None
                else (float(uastc_rdo) or None)
            ),
            "uastc_rdo_dictionary": (
                self._mc.WEB_DELIVERY_UASTC_RDO_DICTIONARY
                if uastc_rdo_dictionary is None
                else (int(uastc_rdo_dictionary) or None)
            ),
        }

    def _image_format_id(self, container: Optional[str]) -> str:
        """*container* as the format id :meth:`optimize_glb_textures` needs.

        That pass hands ``image_format`` straight to Pillow AND builds the glTF
        mime as ``image/<lowercased>``, so a container's file extension is not
        always the right token: ``jpg`` is a legal filename suffix and the
        Scene Exporter's Texture File Type row offers it, but Pillow only knows
        ``JPEG`` and glTF only accepts ``image/jpeg`` -- ``JPG`` raises mid-encode
        and, had it not, would write an invalid mime. Canonicalized through
        :attr:`IMAGE_MIME_TYPES` rather than a private alias table, so the
        mapping stays the one glTF itself is keyed on. Both exporters carried a
        copy of this; the web policy and the pass now share one.

        Returns:
            ``"PNG"`` / ``"JPEG"`` / ``"WEBP"`` / ``"KTX2"`` ...; ``""`` for an
            empty *container*.
        """
        token = str(container or "").strip().lower().lstrip(".")
        if not token:
            return ""
        mime = self._mc.IMAGE_MIME_TYPES.get(f".{token}", "")
        return (mime.split("/")[-1] or token).upper()

    @staticmethod
    def _largest_first(jobs: Dict[Any, bytes]) -> List[Any]:
        """The encode jobs, biggest source first -- the order a pool should
        start them in.

        A pool that starts jobs in insertion order can pick up the one
        4096 UASTC encode with RDO last and run it alone after every worker
        has gone idle: on a production GLB the longest single encode was 260 s
        of the pass's 302 s wall. Longest-first is the classic makespan fix,
        and the source payload's size is the cost proxy on hand (pixels and
        codec decide the time; both scale with it).
        """
        return sorted(jobs, key=lambda key: len(jobs[key]), reverse=True)

    def _lightmap_media(
        self,
        edit,
        image_format: str,
        encoder=None,
        ktx2_fallback: bool = False,
        uastc_rdo_dictionary: Optional[int] = None,
    ) -> int:
        """Each lightmap riding *edit* as media (``SceneRecords.GLB_MEDIA``: a
        named bufferView of 8-bit sRGB PNG with its ``scale``) re-encoded for
        the delivery at the size it has, as an image lightmap is: never
        resampled, and never lossy (a lightmap round-trips pixel-exact). KTX2
        mode gives it :attr:`LIGHTMAP_BASIS` (UASTC + sRGB) where its edges
        are powers of two of at least 4; the rest -- and every map of a WebP
        delivery -- take lossless WebP where it is smaller (in KTX2 mode, not
        with ``ktx2_fallback``: the "opens in any reader" mode keeps PNG, as it
        keeps an image lightmap's). Other formats keep the PNG. The new bytes
        take the file's name and its ``scale``; the PNG's view is collected.
        A container fallback has no reader here: a record's media are read by
        its readers alone, the WebXR viewer decoding each. Returns how many
        were re-encoded."""
        basis = self._mc.LIGHTMAP_BASIS if image_format == "KTX2" else None
        webp = image_format == "WEBP" or (image_format == "KTX2" and not ktx2_fallback)
        if not (basis or webp):
            return 0
        from PIL import Image

        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        media = SceneRecords.GLB_MEDIA
        views = edit.gltf.get("bufferViews") or []
        blob = edit.bin_data
        if blob is None:
            return 0
        done = 0
        for view in list(views):
            extras = view.get("extras") if isinstance(view, dict) else None
            if not (
                isinstance(extras, dict)
                and isinstance(view.get(media.name), str)
                and extras.get(media.mime_type) == "image/png"
                and media.scale in extras
            ):
                continue
            start = int(view.get("byteOffset", 0))
            data = bytes(blob[start : start + int(view["byteLength"])])
            container = None
            try:
                with Image.open(io.BytesIO(data)) as pil:
                    pil.load()
                    if basis and all(e >= 4 and not e & (e - 1) for e in pil.size):
                        container = "KTX2"
                        codec, srgb = basis
                        with TempArtifacts("glb_ktx2_media", policy="scoped") as tmp:
                            out = tmp.path(extension=".ktx2")
                            encoder.encode(
                                pil,
                                out,
                                codec=codec,
                                srgb=srgb,
                                quality=None,
                                **Ktx2Encoder.rdo_kwargs(None, uastc_rdo_dictionary),
                            )
                            with open(out, "rb") as fh:
                                encoded = fh.read()
                    elif webp:
                        container = "WEBP"
                        buffer = io.BytesIO()
                        pil.save(buffer, format="WEBP", **self._mc.LOSSLESS_WEBP)
                        encoded = buffer.getvalue()
                        if len(encoded) >= len(data):
                            continue  # the PNG is the smaller lossless container
                    else:
                        continue
            except Exception as error:  # noqa: BLE001 -- the map keeps its PNG
                logger.warning(
                    "optimize_glb_textures: %s encode failed for %r: %s",
                    container or "lightmap",
                    view.get(media.name),
                    error,
                )
                continue
            (index,) = GlbEdit.append_bin_views(edit, [encoded])
            new = edit.gltf["bufferViews"][index]
            new[media.name] = view.pop(media.name)
            new["extras"] = media.extras(
                f"image/{container.lower()}", extras[media.scale]
            )
            view.pop("extras", None)
            done += 1  # `blob` still holds every map: an append moves no byte of it
        if done:
            GlbEdit.compact_bin(edit)
            edit.dirty = True
        return done

    @staticmethod
    def _media_summary(media: int) -> Dict[str, Any]:
        """:meth:`optimize_glb_textures`' summary when no image changed: the
        media it re-encoded (empty when none)."""
        if not media:
            return {}
        return {"images": 0, "media": media, "bytes_before": 0, "bytes_after": 0, "resized": 0}

    def optimize_glb_textures(
        self,
        glb: GlbTarget,
        max_size: int = WEB_DELIVERY_MAX_SIZE,
        image_format: str = WEB_DELIVERY_FORMAT,
        quality: int = 85,
        workers: Optional[int] = None,
        ktx2_fallback: bool = WEB_DELIVERY_KTX2_FALLBACK,
        secondary_max_size: int = WEB_DELIVERY_SECONDARY_MAX_SIZE,
        uastc_rdo: Optional[float] = WEB_DELIVERY_UASTC_RDO,
        uastc_rdo_dictionary: Optional[int] = WEB_DELIVERY_UASTC_RDO_DICTIONARY,
    ) -> Dict[str, Any]:
        try:
            from PIL import Image
        except ImportError:
            logger.warning("optimize_glb_textures: Pillow unavailable; skipped.")
            return {}
        from pythontk.img_utils._img_utils import ImgUtils

        # An extension ("jpg") becomes Pillow's id; an empty one is the policy's.
        image_format = (
            self._image_format_id(image_format) or self._mc.WEB_DELIVERY_FORMAT
        )
        is_ktx2 = image_format == "KTX2"
        keeps = image_format == self._mc.ORIGINAL_IMAGE_FORMAT
        #: The containers a kept image may stay in, as Pillow names them.
        carried = {self._image_format_id(t) for t in self._mc.GLB_IMAGE_FORMATS}
        encoder = None
        if is_ktx2:
            # Resolve before any work, and never fall back silently: a caller
            # who asked for GPU-resident compression and silently got WebP
            # would ship a deliverable that *looks* optimized while missing
            # the entire point of the request.
            from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

            encoder = ImgUtils.resolve_ktx2_encoder(required=True)
            # A typo in either RDO dial is the caller's, raised before any work:
            # inside the per-image encode it would read as one failed encode per
            # image, each shipping its original bytes.
            Ktx2Encoder.rdo_for(uastc_rdo)
            uastc_rdo_dictionary = Ktx2Encoder.rdo_dictionary(uastc_rdo_dictionary)
        with self._mc.open_glb(glb) as edit:
            gltf = edit.gltf
            # The lightmaps a record names ride as media, not images: they
            # take the lossless encode an image lightmap takes.
            media = self._lightmap_media(
                edit, image_format, encoder, ktx2_fallback, uastc_rdo_dictionary
            )
            images = gltf.get("images") or []
            if not images or (keeps and not (max_size or secondary_max_size)):
                # No image; or no container named and no ceiling: nothing can
                # change, so nothing is decoded to find that out.
                return self._media_summary(media)

            # The bake sized the lightmaps deliberately; never resize them.
            # An image bound as a texCoord-1 occlusion/emissive map IS a
            # lightmap, however it is named -- the digest dedupe can hand a
            # lightmap payload the name of whichever image embedded those
            # bytes first, so it is found by what binds it, never by name.
            exempt_indices: Set[int] = set()
            for mat in gltf.get("materials") or []:
                for slot in ("occlusionTexture", "emissiveTexture"):
                    ref = mat.get(slot) or {}
                    if ref.get("texCoord") != 1:
                        continue
                    src = edit.image_for_texture(ref.get("index"))
                    if src is not None:
                        exempt_indices.add(src)
            # Shadow-rig maps never reach this pass: they ride as the
            # bufferViews the record names (``SceneRecords.GLB_MEDIA``), no
            # image, and :meth:`_lightmap_media` re-encodes a map stating a
            # scale alone -- so the horizon map, which is data (span heights,
            # a distance field and a pyramid in its channels, which a lossy
            # encode corrupts and a lossless one may rewrite under alpha 0),
            # and the silhouettes the rasterizer sized are kept as found.

            # Every image is classified by its SLOT semantic while the glTF
            # structure is in hand: KTX2 picks the codec and transfer by it,
            # WebP lossy or lossless, and every container resamples a normal
            # map as one (ImgUtils.resize_image says why), and a cutout with
            # the color under its holes filled first.
            semantic_by_image = self._image_semantics(edit)
            cutouts = self._cutout_images(edit)
            #: Whether this pass hands a non-exempt image a container glTF core
            #: cannot read. Both are legal only through a TEXTURE-level
            #: extension (``KHR_texture_basisu`` / ``EXT_texture_webp``), which
            #: needs a texture to bind -- so the question "may this image take
            #: the new container" is the same question for both, and gating
            #: only the basisu one left a WebP delivery re-encoding every
            #: orphan it found into a mime nothing in the file enables.
            non_core_output = is_ktx2 or image_format == "WEBP"
            # The images some texture actually samples -- resolved through the
            # shadow-aware walk, so a re-run over an already-optimized GLB sees
            # the EFFECTIVE binding rather than a stale plain ``source``. Gates
            # the encode itself (below) whenever the output is non-core.
            sampled: Set[Optional[int]] = (
                {
                    edit.image_for_texture(t_index)
                    for t_index in range(len(gltf.get("textures") or []))
                }
                if non_core_output
                else set()
            )

            # Pass 1, phase A (serial, cheap): classify every image and collect
            # ONE job per distinct (payload, exemption, semantic, cutout). The
            # exemption is part of the key because the same bytes named both as
            # a source texture and as a lightmap must not share the resized
            # encoding; the semantic for the same reason -- bytes sampled as a
            # normal map in one material and as base color in another need a
            # UASTC and an ETC1S encode respectively, and in WebP mode a
            # lossless and a lossy one, and a normal map resamples as one. A
            # cutout too: the same bytes an OPAQUE material samples keep the
            # color under their holes.
            before = after = 0
            jobs: Dict[Tuple[str, bool, Optional[str], bool], bytes] = {}
            #: job key -> did its pixels actually get resampled. Reported so a
            #: caller can say what HAPPENED instead of which mode ran: a ceiling
            #: is a clamp, so a run whose sources are all already within it
            #: resizes nothing, and a log that calls that "resized" reads as an
            #: upscale to whoever set the ceiling.
            resized_by_key: Dict[Tuple[str, bool, Optional[str], bool], bool] = {}
            #: job key -> the container its new bytes are in. Per image, never
            #: per run: Original keeps each image's own, and in KTX2 mode a
            #: lightmap without a Basis codec takes one of its own.
            container_by_key: Dict[Tuple[str, bool, Optional[str], bool], str] = {}
            labels: Dict[Tuple[str, bool, Optional[str], bool], Union[str, int]] = {}
            key_by_index: Dict[int, Tuple[str, bool, Optional[str], bool]] = {}
            for index, image in enumerate(images):
                payload = edit._image_payload(image)
                if not payload:
                    continue
                before += len(payload)
                is_exempt = index in exempt_indices
                if non_core_output and not is_exempt and index not in sampled:
                    # No texture samples this image, so nothing can rebind it
                    # through the container's texture extension -- and that
                    # declaration is gated on an actual rebind *deliberately*:
                    # it can land in extensionsREQUIRED, which would hard-require
                    # a capable viewer for a binding no texture has. Encoding
                    # anyway left the other half of that pair ungated: the mime
                    # rewrite below is driven by ``replacements``, so a GLB
                    # whose textures resolve to none of them shipped
                    # ``image/ktx2`` -- or ``image/webp`` -- with no extension
                    # enabling it, and glTF 2.0 core permits image/jpeg and
                    # image/png only. Keeping the bytes as found is valid
                    # either way, and an image no texture reads is dead payload
                    # whichever format it is in. Exempt lightmaps are bound by
                    # the pass that marks them, so they are never orphans.
                    after += len(payload)
                    continue
                semantic = semantic_by_image.get(index)
                key = (
                    hashlib.sha256(payload).hexdigest(),
                    is_exempt,
                    semantic,
                    index in cutouts,
                )
                key_by_index[index] = key
                jobs.setdefault(key, payload)
                labels.setdefault(key, image.get("name") or index)

            def _encode(key: Tuple[str, bool, Optional[str], bool]) -> Optional[bytes]:
                """Decode, resize and re-encode one job; ``None`` keeps the original."""
                payload, (_, is_exempt, semantic, cutout) = jobs[key], key
                try:
                    pil = Image.open(io.BytesIO(payload))
                    pil.load()
                except Exception as error:  # noqa: BLE001 — a bad image keeps its bytes
                    logger.warning(
                        "optimize_glb_textures: unreadable image %r: %s",
                        labels[key],
                        error,
                    )
                    return None
                # The container it has, read before a resample drops it; one a
                # GLB cannot carry becomes PNG.
                own = self._SAME_CONTAINER.get(pil.format, pil.format)
                own = own if own in carried else "PNG"
                target = pil.size
                # The packed data maps may take a LOWER ceiling than the rest
                # (the primary still bounds it); color and normals keep the
                # primary -- SECONDARY_SEMANTICS says why.
                ceiling = max_size
                if secondary_max_size and semantic in self._mc.SECONDARY_SEMANTICS:
                    ceiling = (
                        min(secondary_max_size, max_size)
                        if max_size
                        else secondary_max_size
                    )
                if not is_exempt:
                    target = ImgUtils.fit_within(target, ceiling)
                # (codec, srgb) when this job takes a Basis encode, else None.
                # A lightmap takes one only at the size it already has: it is
                # never resampled, so only POT edges meet the snap below.
                basis = None
                if is_ktx2 and not is_exempt:
                    basis = self._mc.BASIS_BY_SEMANTIC.get(
                        semantic, self._mc.BASIS_BY_SEMANTIC[None]
                    )
                elif is_ktx2 and self._mc.LIGHTMAP_BASIS:
                    if all(edge >= 4 and not edge & (edge - 1) for edge in pil.size):
                        basis = self._mc.LIGHTMAP_BASIS
                if is_ktx2 and not is_exempt:
                    # KHR_texture_basisu requires multiple-of-4 dimensions and
                    # a full mip pyramid (generated at encode time); POT
                    # satisfies both at every level and is what the GL/WebGPU
                    # backends want to mip. Snapped DOWN -- an optimize pass
                    # must never grow an asset -- and folded into the max_size
                    # target above so the pixels resample ONCE, not through a
                    # resize-then-snap double pass. No-op for POT sources.
                    target = tuple(
                        max(4, 1 << (max(4, edge).bit_length() - 1)) for edge in target
                    )
                # Written from the worker that owns this key -- one call per
                # key, so distinct keys never collide.
                resized_by_key[key] = target != pil.size
                if keeps and target == pil.size:
                    return None  # no container named, nothing to resample: as found
                if target != pil.size:
                    pil = ImgUtils.resize_image(
                        pil,
                        *target,
                        normal_map=semantic == "normal",
                        alpha_is_transparency=cutout,
                    )
                if basis is not None:
                    codec, srgb = basis
                    from pythontk.file_utils.temp_artifacts import TempArtifacts

                    try:
                        with TempArtifacts("glb_ktx2", policy="scoped") as tmp:
                            out = tmp.path(extension=".ktx2")
                            # RDO rides only when asked (Ktx2Encoder.rdo_kwargs:
                            # a registered encoder need not model it), and it
                            # is a UASTC-only stage a lightmap never takes.
                            rdo = (
                                self._mc._uastc_rdo_for(semantic, uastc_rdo)
                                if codec == "UASTC" and not is_exempt
                                else None
                            )
                            encoder.encode(
                                pil,
                                out,
                                codec=codec,
                                srgb=srgb,
                                quality=quality if codec == "ETC1S" else None,
                                **Ktx2Encoder.rdo_kwargs(rdo, uastc_rdo_dictionary),
                            )
                            with open(out, "rb") as fh:
                                encoded = fh.read()
                    except Exception as error:  # noqa: BLE001 — keep the bytes
                        logger.warning(
                            "optimize_glb_textures: KTX2 encode failed for %r: %s",
                            labels[key],
                            error,
                        )
                        return None
                    container_by_key[key] = "KTX2"
                    # Deliberately NO keep-the-original size rule here: the win
                    # is the GPU-resident format, not the wire, and UASTC
                    # exceeding a source PNG is expected rather than a failure.
                    fb_bytes = fb_mime = None
                    if ktx2_fallback:
                        # The core-readable twin bound as the texture's plain
                        # ``source`` (see the docstring bullet). Same resized
                        # pixels as the KTX2 encode, so the fallback shows what
                        # the basisu path shows. Container by codec class:
                        # ETC1S color -> JPEG at *quality* (PNG when it carries
                        # alpha -- JPEG cannot); UASTC normals/data -> PNG,
                        # where lossy chroma would corrupt the very channels
                        # UASTC was chosen to protect.
                        fb_pil = pil
                        has_alpha = (
                            "A" in fb_pil.getbands()
                            or fb_pil.info.get("transparency") is not None
                        )
                        if codec == "ETC1S" and not has_alpha:
                            fb_format, fb_mime = "JPEG", "image/jpeg"
                            if fb_pil.mode not in ("RGB", "L"):
                                fb_pil = fb_pil.convert("RGB")
                            fb_kwargs = {"quality": quality}
                        else:
                            fb_format, fb_mime = "PNG", "image/png"
                            fb_kwargs = {}
                        fb_buffer = io.BytesIO()
                        try:
                            fb_pil.save(fb_buffer, format=fb_format, **fb_kwargs)
                            fb_bytes = fb_buffer.getvalue()
                        except Exception as error:  # noqa: BLE001 — ship KTX2-only
                            logger.warning(
                                "optimize_glb_textures: fallback %s encode "
                                "failed for %r (ships KTX2-only, viewer must "
                                "support KHR_texture_basisu): %s",
                                fb_format,
                                labels[key],
                                error,
                            )
                            fb_bytes = fb_mime = None
                    return (encoded, fb_bytes, fb_mime)
                # A lightmap in KTX2 mode that took no Basis codec (an off-size
                # atlas, or LIGHTMAP_BASIS off) needs a container of its own.
                # WebP is the smallest lossless one,
                # but glTF core cannot read it, and EXT_texture_webp may only
                # stay OUT of ``extensionsRequired`` when the texture also
                # carries a PNG/JPEG fallback. Carrying both costs MORE than
                # the plain PNG does (measured on a delivered room: 103 KB WebP
                # + 209 KB fallback vs 209 KB PNG alone), so the whole point of
                # the WebP is gone the moment a fallback is required. Hence:
                # fallbacks on -- the "opens in any reader" mode -- keeps the
                # core-readable PNG and declares no extension at all; pure
                # delivery takes the WebP and requires the extension below.
                if is_ktx2 and is_exempt:
                    pil_format = "WEBP" if not ktx2_fallback else "PNG"
                else:
                    pil_format = own if keeps else image_format
                container_by_key[key] = pil_format
                if pil_format == "PNG":
                    save_kwargs = {}
                elif pil_format == "WEBP" and (
                    is_exempt or semantic not in self._mc.LOSSY_SAFE_SEMANTICS
                ):
                    # Lossy WebP is YUV 4:2:0 -- chroma at half resolution,
                    # quantized -- so it is only safe where the channels ARE
                    # color (:attr:`LOSSY_SAFE_SEMANTICS`).
                    #
                    # A lightmap (*is_exempt*) must round-trip pixel-exact: on
                    # near-black texels the subsampling shows as magenta/green
                    # blotching and smears color across atlas rect borders.
                    # A normal or ORM map is worse off still, because its
                    # channels are not color at all -- X and Z of a normal,
                    # and occlusion/metalness of an ORM, sit in the chroma
                    # planes and get resampled as if the eye were judging them.
                    # Measured on this pipeline's own maps, 4K sources through
                    # the 2K ceiling at quality 85: base color holds 37.6 dB,
                    # while normal X falls to 31.7 dB and ORM metalness to
                    # 30.8 dB. That reads as smeared normals and flat, uniform
                    # roughness -- the deliverable looking like it shipped
                    # without those maps rather than with damaged ones.
                    save_kwargs = dict(self._mc.LOSSLESS_WEBP)
                else:
                    save_kwargs = {"quality": quality, **({"exact": True} if pil_format == "WEBP" else {})}
                buffer = io.BytesIO()
                try:
                    pil.save(buffer, format=pil_format, **save_kwargs)
                except Exception as error:  # noqa: BLE001
                    logger.warning(
                        "optimize_glb_textures: %s re-encode failed for %r: %s",
                        pil_format,
                        labels[key],
                        error,
                    )
                    return None
                encoded = buffer.getvalue()
                # Keep the original when the re-encode came out larger, but
                # never past a ceiling: that is a size in pixels, and an image
                # written small at a low quality still fills its texels.
                if len(encoded) >= len(payload) and not resized_by_key[key]:
                    return None
                return encoded

            # Phase B: run those jobs concurrently. Pillow does the decode,
            # resize and encode in C with the GIL released, and the encode alone
            # is ~60% of this pass, so threads scale it close to linearly --
            # measured on a production room GLB (27 images, 239 MB of source
            # PNG): 31.8s serial. Threads, not processes: the payloads are
            # already in this process's memory, and pickling hundreds of MB out
            # to workers would cost more than the encode saves. The count is
            # the shared encode policy (memory-capped: ImgUtils.encode_workers).
            count = max(1, min(ImgUtils.encode_workers(workers), len(jobs)))
            order = self._mc._largest_first(jobs)
            if count > 1:
                with ThreadPoolExecutor(
                    max_workers=count, thread_name_prefix="ptk-glb-optimize"
                ) as pool:
                    encoded_by_key = dict(zip(order, pool.map(_encode, order)))
            else:
                encoded_by_key = {key: _encode(key) for key in order}

            # Phase C (serial): fan the per-job results back out to the image
            # indices that share them. ``replacements`` keys the image INDEX to
            # its new payload; a KTX2 job returns a tuple carrying the
            # core-readable fallback alongside (``fallbacks`` keys the SAME
            # source index — the twin gets its own appended image at repack).
            replacements: Dict[int, bytes] = {}
            fallbacks: Dict[int, Tuple[bytes, str]] = {}
            for index, key in key_by_index.items():
                encoded = encoded_by_key.get(key)
                if encoded is None:
                    after += len(jobs[key])
                    continue
                if isinstance(encoded, tuple):
                    encoded, fb_bytes, fb_mime = encoded
                    if fb_bytes:
                        fallbacks[index] = (fb_bytes, fb_mime)
                        after += len(fb_bytes)
                replacements[index] = encoded
                after += len(encoded)

            if not replacements:
                return self._media_summary(media)

            # Pass 2: repack the BIN. Existing views keep their INDEX (that is
            # what accessors and images reference); only offsets/lengths move.
            views = gltf.get("bufferViews") or []
            # view -> EVERY image that reads it, not just one. FBX2glTF really
            # does point two images at a single bufferView (measured: 4 such
            # pairs on a production room GLB), and co-owners can differ in the
            # one thing that decides their encoding -- a lightmap is exempt from
            # the resize and encodes lossless, its co-owner is not. Recording a
            # single owner per view silently handed the loser the winner's
            # bytes: with the lightmap winning, its co-owner kept full
            # resolution; with the order reversed the LIGHTMAP got resized and
            # lossy-encoded, which is precisely the corruption the structural
            # exemption above exists to prevent.
            image_view_owners: Dict[int, List[int]] = {}
            for idx, img in enumerate(images):
                if "bufferView" in img:
                    image_view_owners.setdefault(img["bufferView"], []).append(idx)

            blob = edit.bin_data
            chunks: List[bytes] = []
            offset = 0
            #: ``(image index, bytes)`` for images that cannot read an existing
            #: view -- carried as bytes because a co-owner may need the
            #: ORIGINAL payload (it had no replacement of its own).
            relocate: List[Tuple[int, bytes]] = []
            for view_index, view in enumerate(views):
                owners = image_view_owners.get(view_index, [])
                # The overwhelmingly common case -- one image owns the view and
                # was re-encoded -- takes the new bytes without ever reading the
                # old ones, which for a 60 MB source PNG is the copy worth
                # skipping. Anything else needs the original, either to keep it
                # or to compare co-owners against.
                if len(owners) == 1 and owners[0] in replacements:
                    data = original = replacements[owners[0]]
                    view.pop("byteStride", None)
                else:
                    start = view.get("byteOffset", 0)
                    original = (
                        bytes(blob[start : start + view["byteLength"]]) if blob else b""
                    )
                    if owners and owners[0] in replacements:
                        data = replacements[owners[0]]
                        view.pop("byteStride", None)
                    else:
                        data = original
                # A co-owner whose final bytes differ from what this view now
                # holds cannot read it; give it its own copy.
                relocate.extend(
                    (idx, replacements.get(idx, original))
                    for idx in owners[1:]
                    if replacements.get(idx, original) != data
                )
                view["byteOffset"] = offset
                view["byteLength"] = len(data)
                padded = data + b"\x00" * ((4 - (len(data) % 4)) % 4)
                chunks.append(padded)
                offset += len(padded)

            # Former data-URI images had no view at all, so they relocate too.
            relocate.extend(
                (index, replacements[index])
                for index, image in enumerate(images)
                if "bufferView" not in image and index in replacements
            )
            # Appended, so no existing view index moves (accessors reference
            # them by index).
            for index, data in relocate:
                views.append(
                    {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
                )
                padded = data + b"\x00" * ((4 - (len(data) % 4)) % 4)
                chunks.append(padded)
                offset += len(padded)
                images[index]["bufferView"] = len(views) - 1
                images[index].pop("uri", None)

            # KTX2 fallbacks are NEW images appended at the end: the KTX2
            # payload keeps the source index (what every prior binding and the
            # digest sidecar reference), and appending moves no existing image
            # or view index. The texture rebind below points plain ``source``
            # here.
            fallback_image_of: Dict[int, int] = {}
            for index, (fb_bytes, fb_mime) in sorted(fallbacks.items()):
                views.append(
                    {"buffer": 0, "byteOffset": offset, "byteLength": len(fb_bytes)}
                )
                padded = fb_bytes + b"\x00" * ((4 - (len(fb_bytes) % 4)) % 4)
                chunks.append(padded)
                offset += len(padded)
                fb_image: Dict[str, Any] = {
                    "mimeType": fb_mime,
                    "bufferView": len(views) - 1,
                }
                name = images[index].get("name")
                if name:
                    fb_image["name"] = f"{name}_fallback"
                images.append(fb_image)
                fallback_image_of[index] = len(images) - 1

            for index in replacements:
                container = container_by_key[key_by_index[index]]
                images[index]["mimeType"] = f"image/{container.lower()}"
            gltf["bufferViews"] = views
            new_bin = b"".join(chunks)
            buffers = gltf.setdefault("buffers", [{}])
            buffers[0]["byteLength"] = len(new_bin)

            webp_images = {
                i for i in replacements if images[i].get("mimeType") == "image/webp"
            }
            ktx2_images = {
                i for i in replacements if images[i].get("mimeType") == "image/ktx2"
            }
            if webp_images or ktx2_images:
                for t_index, texture in enumerate(gltf.get("textures") or []):
                    # Resolved through the shadow-aware walk so a re-run of
                    # this pass (or a WebP pass followed by a KTX2 one) rebinds
                    # the texture's EFFECTIVE image, not a stale plain source.
                    src = edit.image_for_texture(t_index)
                    if src in ktx2_images:
                        # A prior WebP binding would now point at KTX2 bytes,
                        # so it goes. Plain ``source`` becomes the appended
                        # core-readable fallback when one exists -- the spec's
                        # own escape hatch, what keeps the extension out of
                        # ``extensionsRequired`` below. Without one (fallback
                        # disabled, or its encode failed) the source is
                        # dropped outright and the extension must be required:
                        # a stale source would hand a non-basisu loader KTX2
                        # bytes labeled as something it can read.
                        extensions = texture.setdefault("extensions", {})
                        extensions.pop("EXT_texture_webp", None)
                        extensions["KHR_texture_basisu"] = {"source": src}
                        fb_index = fallback_image_of.get(src)
                        if fb_index is None:
                            texture.pop("source", None)
                        else:
                            texture["source"] = fb_index
                    elif src in webp_images:
                        # Same fallback rule as the basisu branch above, and it
                        # has to be: this previously left ``source`` pointing at
                        # the image it had just REPLACED with WebP bytes and
                        # called that a fallback. It is not one -- it is the
                        # same image -- so the file declared EXT_texture_webp as
                        # merely *used* while a core reader, which glTF 2.0
                        # permits only image/jpeg and image/png, resolved the
                        # texture to WebP. Measured on a delivered room: both
                        # lightmap textures shipped that way with
                        # ``extensionsRequired`` unset, i.e. the file advertised
                        # itself as readable by anyone and was not.
                        extensions = texture.setdefault("extensions", {})
                        extensions["EXT_texture_webp"] = {"source": src}
                        fb_index = fallback_image_of.get(src)
                        plain = texture.get("source")
                        if fb_index is not None:
                            texture["source"] = fb_index
                        elif not (
                            isinstance(plain, int)
                            and plain != src
                            and 0 <= plain < len(images)
                            and images[plain].get("mimeType") in self._CORE_MIMES
                        ):
                            # Kept where it still is one: another image, in a
                            # container glTF core reads (Original re-encodes a
                            # fallback in its own).
                            texture.pop("source", None)
            # Declarations are DERIVED from the bindings above rather than
            # accumulated by whichever branch ran, which is what kept a
            # superseded pass's claim alive (see the method's own docstring).
            self._reconcile_texture_extensions(gltf)

            edit.replace_rest(new_bin)

        summary = {
            "images": len(replacements),
            "media": media,
            "bytes_before": before,
            "bytes_after": after,
            "resized": sum(
                1
                for index, key in key_by_index.items()
                if index in replacements and resized_by_key.get(key)
            ),
        }
        logger.info(
            "optimize_glb_textures: %d image(s), %.1f MB -> %.1f MB (%d resampled).",
            summary["images"],
            before / 1e6,
            after / 1e6,
            summary["resized"],
        )
        return summary

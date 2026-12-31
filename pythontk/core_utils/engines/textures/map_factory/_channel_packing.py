# !/usr/bin/python
# coding=utf-8
"""Grayscale maps packed into one texture's channels (ORM, MSAO, MRAO, albedo +
transparency, metallic + smoothness) and packed textures split back out (the
bodies behind the :class:`MapFactory` facade).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore

from pythontk.img_utils._img_utils import ImgUtils
from pythontk.core_utils.engines.textures.map_registry import MapRegistry
from .processor import TextureProcessor, DEFAULT_EXTENSION, ALPHA_EXTENSION


class _ChannelPackingInternal:
    """Bodies of :class:`MapFactory`'s channel packing and unpacking.

    The public signatures and docstrings stay on :class:`MapFactory`; each
    delegates here. A ``MapFactory`` base, so ``cls`` is the factory (or a
    subclass) and its registries and helpers resolve through the MRO.
    """

    #: ``{packed type: {channel: map type}}`` for the types whose files come in two
    #: layouts: the one with (or without) an alpha that the registry does not state.
    _OTHER_LAYOUTS: Dict[str, Dict[str, str]] = {
        "MSAO": {"R": "Metallic", "G": "Smoothness", "B": "Ambient_Occlusion"},
        "MRAO": {
            "R": "Metallic",
            "G": "Ambient_Occlusion",
            "B": "Detail_Mask",
            "A": "Roughness",
        },
    }

    @classmethod
    def _layout(cls, packed_type: str, name: Optional[str] = None) -> Dict[str, str]:
        """``{channel: map type}`` of a *packed_type* file.

        Parameters:
            packed_type: A packed map type of the registry.
            name: ``"rgb"`` or ``"rgba"``, for a type that comes in both; the
                registry's own layout when not given.

        Raises:
            ValueError: *packed_type* has no layout of that *name*.
        """
        channels = MapRegistry.instance().get(packed_type).channels
        stated = {channel: held.rstrip("?") for channel, held in channels.items()}
        if not name:
            return stated
        for layout in (stated, cls._OTHER_LAYOUTS.get(packed_type, {})):
            if "".join(layout).lower() == name.lower():
                return layout
        raise ValueError(f"Unsupported {packed_type} layout: {name!r}")

    @classmethod
    def _packed_path(
        cls,
        sources: Iterable[Any],
        output_dir: Optional[str],
        suffix: Optional[str],
        output_path: Optional[str],
        save: bool,
        extension: str = DEFAULT_EXTENSION,
    ) -> Optional[str]:
        """Where a pack of *sources* is saved: *output_path*, else a file named for
        the first of them, read with the rest as one set, in *output_dir* or beside
        it. ``None`` for one that is not saved."""
        if not save:
            return None
        if output_path is not None:
            return output_path
        sources = tuple(sources)
        source = next((src for src in sources if src), None)
        if not source:
            raise ValueError("No source maps provided to derive output name")
        base_name = cls._set_base_name(source, sources)
        if output_dir is None:
            if not isinstance(source, str):
                raise ValueError(
                    "Cannot derive output directory from Image object; provide output_dir explicitly"
                )
            output_dir = os.path.dirname(source)
        elif not os.path.isdir(output_dir):
            raise ValueError(
                f"The specified output directory '{output_dir}' is not valid."
            )
        return os.path.join(output_dir, f"{base_name}{suffix}.{extension}")

    @classmethod
    def _pack(
        cls,
        layout: Dict[str, str],
        sources: Dict[str, Any],
        inverted: Optional[str],
        output_path: Optional[str],
        save: bool,
        fill_values: Optional[Dict[str, int]] = None,
    ) -> Union[str, "Image.Image"]:
        """Pack *sources* (``{map type: map}``) into the channels *layout* gives them,
        the type *inverted* turned over; a type with no map stores its absent value,
        or its channel's of *fill_values*."""
        return ImgUtils.pack_channels(
            channel_files={channel: sources[held] for channel, held in layout.items()},
            output_path=output_path,
            out_mode="RGBA" if "A" in layout else "RGB",
            invert_channels=[c for c, held in layout.items() if held == inverted],
            fill_values={**MapRegistry.absent_fills(layout), **(fill_values or {})},
            save=save,
        )

    @classmethod
    def _pack_into_alpha(
        cls,
        image_path: Any,
        alpha_path: Any,
        output_dir: Optional[str],
        suffix: Optional[str],
        invert_alpha: bool,
        output_path: Optional[str],
        save: bool,
    ) -> Union[str, "Image.Image"]:
        """Pack a map into the alpha of the one it is saved beside."""
        if save and output_path is None and not isinstance(image_path, str):
            raise ValueError(
                "Cannot determine output path from Image object. Please provide output_path or output_dir."
            )
        output_path = cls._packed_path(
            (image_path, alpha_path),
            output_dir,
            suffix,
            output_path,
            save,
            ALPHA_EXTENSION,
        )
        return ImgUtils.pack_channel_into_alpha(
            image_path, alpha_path, output_path, invert_alpha=invert_alpha
        )

    @staticmethod
    def _unpack(
        source: Union[str, "Image.Image"],
        layout: Dict[str, str],
        suffixes: Dict[str, str],
        inverted: Optional[str] = None,
        **kwargs,
    ) -> Tuple[Any, ...]:
        """The maps of *suffixes* (``{map type: file name suffix}``), in its order,
        split out of *source* by *layout*, the type *inverted* turned over.

        Parameters:
            **kwargs: ``ImgUtils.extract_channels``' own.
        """
        wanted = {
            channel: {"suffix": suffixes[held], "invert": held == inverted}
            for channel, held in layout.items()
            if held in suffixes
        }
        found = ImgUtils.extract_channels(source, wanted, **kwargs)
        maps = {layout[channel]: image for channel, image in found.items()}
        return tuple(maps.get(held) for held in suffixes)

    @classmethod
    def extract_channels(
        cls,
        packed_type: str,
        packed_path: Optional[str],
        targets: List[str],
        config: Dict[str, Any] = None,
    ) -> Optional[Dict[str, str]]:
        """Body of :meth:`MapFactory.extract_channels`."""
        if Image is None or not (packed_path and os.path.isfile(packed_path)):
            return None

        context = TextureProcessor(
            inventory={packed_type: packed_path},
            config=dict(config or {}),
            output_dir=os.path.dirname(packed_path),
            base_name=cls.get_base_texture_name(packed_path),
            tile_token=cls.get_tile_token(packed_path),
            ext=(config or {}).get("output_extension")
            or os.path.splitext(packed_path)[1].lstrip("."),
            conversion_registry=cls._conversion_registry,
            logger=cls.logger,
        )

        extracted: Dict[str, str] = {}
        for target in targets:
            # A real loose map already on disk under the canonical name wins —
            # overwriting it with extracted channel data would destroy user
            # files the caller simply didn't list.
            candidate = context.output_path_for(target)
            if os.path.isfile(candidate):
                cls.logger.info(
                    f"Reusing existing {target} map instead of extracting "
                    f"from {packed_type}: {candidate}",
                    extra={"preset": "highlight"},
                )
                extracted[target] = candidate
                continue

            try:
                image = context.resolve_map(target, allow_conversion=True)
            except Exception as e:
                cls.logger.warning(f"Extracting {target} from {packed_type}: {e}")
                return None
            if not image:
                return None
            extracted[target] = context.save_map(
                image, target, source_images=[packed_path]
            )
        return extracted

    @classmethod
    def pack_transparency_into_albedo(
        cls,
        albedo_map_path: str,
        alpha_map_path: str,
        output_dir: Optional[str] = None,
        suffix: Optional[str] = "_AlbedoTransparency",
        invert_alpha: bool = False,
        output_path: Optional[str] = None,
        save: bool = True,
    ) -> Union[str, "Image.Image"]:
        """Body of :meth:`MapFactory.pack_transparency_into_albedo`."""
        return cls._pack_into_alpha(
            albedo_map_path,
            alpha_map_path,
            output_dir,
            suffix,
            invert_alpha,
            output_path,
            save,
        )

    @classmethod
    def pack_smoothness_into_metallic(
        cls,
        metallic_map_path: str,
        alpha_map_path: str,
        output_dir: str = None,
        suffix: str = "_MetallicSmoothness",
        invert_alpha: bool = False,
        output_path: str = None,
        save: bool = True,
    ) -> Union[str, "Image.Image"]:
        """Body of :meth:`MapFactory.pack_smoothness_into_metallic`."""
        return cls._pack_into_alpha(
            metallic_map_path,
            alpha_map_path,
            output_dir,
            suffix,
            invert_alpha,
            output_path,
            save,
        )

    @classmethod
    def pack_orm_texture(
        cls,
        ao_map_path: Optional[str],
        roughness_map_path: Optional[str],
        metallic_map_path: Optional[str],
        output_dir: str = None,
        suffix: str = "_ORM",
        invert_roughness: bool = False,
        output_path: str = None,
        save: bool = True,
        *,
        fill_values: Optional[Dict[str, int]] = None,
    ) -> Union[str, "Image.Image"]:
        """Body of :meth:`MapFactory.pack_orm_texture`."""
        # The ORIGINAL arguments name the output: expansion replaces a packed path
        # with in-memory channels, which have no name to give.
        originals = (ao_map_path, roughness_map_path, metallic_map_path)
        occlusion, roughness, metallic = cls._resolve_orm_sources(*originals)
        return cls._pack(
            cls._layout("ORM"),
            {
                "Ambient_Occlusion": occlusion,
                "Roughness": roughness,
                "Metallic": metallic,
            },
            "Roughness" if invert_roughness else None,
            cls._packed_path(originals, output_dir, suffix, output_path, save),
            save,
            fill_values,
        )

    @classmethod
    def pack_msao_texture(
        cls,
        metallic_map_path: str,
        ao_map_path: Optional[str],
        alpha_map_path: Optional[str],
        detail_map_path: Optional[str] = None,
        output_dir: str = None,
        suffix: str = "_MSAO",
        invert_alpha: bool = False,
        output_path: str = None,
        save: bool = True,
        layout: str = "rgba",
    ) -> Union[str, "Image.Image"]:
        """Body of :meth:`MapFactory.pack_msao_texture`."""
        packing = cls._layout("MSAO", layout)
        sources = {
            "Metallic": metallic_map_path,
            "Ambient_Occlusion": ao_map_path,
            "Smoothness": alpha_map_path,
            "Detail_Mask": detail_map_path,
        }
        return cls._pack(
            packing,
            sources,
            "Smoothness" if invert_alpha else None,
            cls._packed_path(sources.values(), output_dir, suffix, output_path, save),
            save,
        )

    @classmethod
    def pack_mrao_texture(
        cls,
        metallic_map_path: Optional[str],
        roughness_map_path: Optional[str],
        ao_map_path: Optional[str],
        detail_map_path: Optional[str] = None,
        output_dir: str = None,
        suffix: str = "_MRAO",
        invert_roughness: bool = False,
        output_path: str = None,
        save: bool = True,
        layout: str = "rgb",
    ) -> Union[str, "Image.Image"]:
        """Body of :meth:`MapFactory.pack_mrao_texture`."""
        packing = cls._layout("MRAO", layout)
        sources = {
            "Metallic": metallic_map_path,
            "Roughness": roughness_map_path,
            "Ambient_Occlusion": ao_map_path,
            "Detail_Mask": detail_map_path,
        }
        return cls._pack(
            packing,
            sources,
            "Roughness" if invert_roughness else None,
            cls._packed_path(sources.values(), output_dir, suffix, output_path, save),
            save,
        )

    @classmethod
    def foreign_packings(
        cls,
        sources: Iterable[Any],
        target: str = "ORM",
        workflow: Optional[str] = None,
    ) -> Dict[str, str]:
        """Body of :meth:`MapFactory.foreign_packings`."""
        registry = MapRegistry.instance()
        if workflow is not None and workflow not in registry.get_workflow_presets():
            cls.logger.warning(
                "foreign_packings: unknown workflow %r - reporting nothing. "
                "Known workflows: %s.",
                workflow,
                ", ".join(registry.get_workflow_presets()),
            )
            return {}
        found: Dict[str, str] = {}
        for src in sources:
            if not isinstance(src, str) or not src or src in found:
                continue
            map_type = cls.resolve_map_type(src)
            entry = registry.get(map_type) if map_type else None
            if not entry or not entry.is_packed or not registry.workflows_of(entry):
                continue
            if workflow is not None:
                if workflow not in registry.workflows_of(entry):
                    found[src] = map_type
            elif registry.shares_workflow(map_type, target) is False:
                found[src] = map_type
        return found

    @classmethod
    def unpack_to_channels(
        cls,
        source: Union[str, "Image.Image"],
        map_type: Optional[str] = None,
        save: bool = False,
    ) -> Dict[str, "Image.Image"]:
        """Body of :meth:`MapFactory.unpack_to_channels`."""
        if map_type is None and isinstance(source, str):
            map_type = cls.resolve_map_type(source)
        entry = cls.PACKED_UNPACKERS.get(map_type or "")
        if not entry:
            return {}
        method, carried = entry
        unpacked = getattr(cls, method)(source, save=save)
        return {
            name: image for name, image in zip(carried, unpacked) if image is not None
        }

    @classmethod
    def _resolve_orm_sources(
        cls,
        ao: Optional[Union[str, "Image.Image"]],
        roughness: Optional[Union[str, "Image.Image"]],
        metallic: Optional[Union[str, "Image.Image"]],
    ) -> Tuple[Any, Any, Any]:
        """Expand any packed map among the three ORM sources into loose channels.

        A packed source map in *any* of the three slots supplies **every**
        channel it carries, not just the slot it happened to arrive in -- that
        is what packing means. Without this, a caller holding only an MSAO map
        can describe it to :meth:`pack_orm_texture` in exactly one way (as one
        of the three slots), and every way is wrong: the packed RGBA is
        flattened to luminance for that one channel and the other two fall back
        to their fill values. Measured on a production room, MSAO named as the
        metallic source produced roughness **0** (mirror-smooth) and metallic
        0.43 against a true 0.016 -- worse than the unrepaired conversion,
        because it overwrote a roughly-correct ORM with a confidently wrong one.

        A loose map the caller passed explicitly always wins over the same
        channel recovered from a packed one: naming both means "use the packed
        map for what the loose maps don't cover".
        """
        # Classified once and threaded through: `resolve_map_type` parses the
        # filename against the whole alias list, and `unpack_to_channels` would
        # otherwise repeat it per source.
        packed = {}
        for src in (ao, roughness, metallic):
            if isinstance(src, str) and src not in packed:
                map_type = cls.resolve_map_type(src)
                if map_type in cls.PACKED_UNPACKERS:
                    packed[src] = map_type
        if not packed:
            return ao, roughness, metallic

        slots = {
            "Ambient_Occlusion": ao,
            "Roughness": roughness,
            "Metallic": metallic,
        }
        # Handled, but say so. A mask map from another engine family unpacks and
        # repacks correctly, and staying silent means the mismatch is never fixed
        # at the source -- while every push pays for a full-resolution channel
        # split and an 8-bit round trip (MSAO carries smoothness, so roughness is
        # reconstructed by inversion rather than read from an authored map), and
        # any channel ORM has no slot for is dropped.
        registry = MapRegistry.instance()
        foreign = cls.foreign_packings(packed, target="ORM")
        for src, map_type in foreign.items():
            cls.logger.warning(
                "pack_orm_texture: %r is a %s map (targets %s), not an "
                "ORM-family packing (targets %s). Unpacked and repacked it, "
                "but re-exporting the source set for an ORM target avoids "
                "the conversion.",
                os.path.basename(src),
                map_type,
                ", ".join(registry.workflows_of(registry.get(map_type))) or "unspecified",
                ", ".join(registry.workflows_of(registry.get("ORM"))),
            )

        for src, map_type in packed.items():  # one unpack per distinct map
            carried = cls.unpack_to_channels(src, map_type=map_type)
            if (
                not any(name in slots for name in carried)
                and "Smoothness" not in carried
            ):
                # A packed map that carries no ORM channel at all (an
                # Albedo_Transparency, say) cannot fill any slot, and its path
                # is cleared below -- so if it was the only source, the pack
                # then fails with "no input images provided", which names
                # nothing useful. Say what was actually wrong here.
                cls.logger.warning(
                    "pack_orm_texture: %r is a %s map, which carries none of "
                    "occlusion/roughness/metallic - ignoring it.",
                    os.path.basename(src),
                    map_type,
                )
            if "Roughness" not in carried and "Smoothness" in carried:
                # glTF and every ORM consumer want roughness; the mask-map
                # family stores its inverse. Dropping the inversion is the
                # subtler half of the same bug -- it previews as "everything
                # is shiny where it should be matte", which reads as a bad
                # material rather than as a lost conversion.
                carried["Roughness"] = cls.convert_smoothness_to_roughness(
                    carried.pop("Smoothness"), save=False
                )
            for name, image in carried.items():
                if name not in slots:
                    continue  # a channel ORM has no slot for (Detail, Opacity)
                # Equality, not identity: the same packed map named in
                # several slots arrives as EQUAL strings that are DISTINCT
                # objects whenever the caller's spec crossed a JSON boundary
                # (the export sidecar). Identity recognized only the first
                # slot; the others were then cleared below and took their
                # black fills -- roughness 0, metallic 0, AO intact.
                if slots[name] == src or not slots[name]:
                    slots[name] = image
        # A slot still holding a packed path is one that map carries no channel
        # for; leaving the path would flatten the whole packed image into it.
        for name, value in slots.items():
            if isinstance(value, str) and value in packed:
                slots[name] = None
        return slots["Ambient_Occlusion"], slots["Roughness"], slots["Metallic"]

    @classmethod
    def unpack_orm_texture(
        cls,
        orm_map_path: str,
        output_dir: str = None,
        ao_suffix: str = "_AO",
        roughness_suffix: str = "_Roughness",
        metallic_suffix: str = "_Metallic",
        invert_roughness: bool = False,
        save: bool = True,
        **kwargs,
    ) -> Union[
        Tuple[str, str, str], Tuple["Image.Image", "Image.Image", "Image.Image"]
    ]:
        """Body of :meth:`MapFactory.unpack_orm_texture`."""
        return cls._unpack(
            orm_map_path,
            cls._layout("ORM"),
            {
                "Ambient_Occlusion": ao_suffix,
                "Roughness": roughness_suffix,
                "Metallic": metallic_suffix,
            },
            "Roughness" if invert_roughness else None,
            output_dir=output_dir,
            save=save,
            **kwargs,
        )

    @staticmethod
    def _detect_packed_layout(source: Union[str, "Image.Image"]) -> str:
        """Return ``"rgba"`` if ``source`` has an alpha channel, else ``"rgb"``."""
        try:
            img = ImgUtils.ensure_image(source)
            return "rgba" if "A" in img.getbands() else "rgb"
        except Exception:
            return "rgba"

    @classmethod
    def unpack_msao_texture(
        cls,
        msao_map_path: str,
        output_dir: str = None,
        metallic_suffix: str = "_Metallic",
        ao_suffix: str = "_AO",
        smoothness_suffix: str = "_Smoothness",
        invert_smoothness: bool = False,
        save: bool = True,
        layout: Optional[str] = None,
        **kwargs,
    ) -> Union[
        Tuple[str, str, str], Tuple["Image.Image", "Image.Image", "Image.Image"]
    ]:
        """Body of :meth:`MapFactory.unpack_msao_texture`."""
        return cls._unpack(
            msao_map_path,
            cls._layout("MSAO", layout or cls._detect_packed_layout(msao_map_path)),
            {
                "Metallic": metallic_suffix,
                "Ambient_Occlusion": ao_suffix,
                "Smoothness": smoothness_suffix,
            },
            "Smoothness" if invert_smoothness else None,
            output_dir=output_dir,
            save=save,
            **kwargs,
        )

    @classmethod
    def unpack_mrao_texture(
        cls,
        mrao_map_path: str,
        output_dir: str = None,
        metallic_suffix: str = "_Metallic",
        roughness_suffix: str = "_Roughness",
        ao_suffix: str = "_AO",
        invert_roughness: bool = False,
        save: bool = True,
        layout: Optional[str] = None,
        **kwargs,
    ) -> Union[
        Tuple[str, str, str], Tuple["Image.Image", "Image.Image", "Image.Image"]
    ]:
        """Body of :meth:`MapFactory.unpack_mrao_texture`."""
        return cls._unpack(
            mrao_map_path,
            cls._layout("MRAO", layout or cls._detect_packed_layout(mrao_map_path)),
            {
                "Metallic": metallic_suffix,
                "Roughness": roughness_suffix,
                "Ambient_Occlusion": ao_suffix,
            },
            "Roughness" if invert_roughness else None,
            output_dir=output_dir,
            save=save,
            **kwargs,
        )

    @classmethod
    def unpack_albedo_transparency(
        cls,
        albedo_map_path: str,
        output_dir: str = None,
        base_color_suffix: str = "_BaseColor",
        opacity_suffix: str = "_Opacity",
        save: bool = True,
        **kwargs,
    ) -> Union[Tuple[str, str], Tuple["Image.Image", "Image.Image"]]:
        """Body of :meth:`MapFactory.unpack_albedo_transparency`."""
        return cls._unpack(
            albedo_map_path,
            cls._layout("Albedo_Transparency"),
            {"Base_Color": base_color_suffix, "Opacity": opacity_suffix},
            output_dir=output_dir,
            save=save,
            **kwargs,
        )

    @classmethod
    def unpack_metallic_smoothness(
        cls,
        map_path: str,
        output_dir: str = None,
        metallic_suffix: str = "_Metallic",
        smoothness_suffix: str = "_Smoothness",
        invert_smoothness: bool = False,
        save: bool = True,
        **kwargs,
    ) -> Union[Tuple[str, str], Tuple["Image.Image", "Image.Image"]]:
        """Body of :meth:`MapFactory.unpack_metallic_smoothness`."""
        return cls._unpack(
            map_path,
            cls._layout("Metallic_Smoothness"),
            {"Metallic": metallic_suffix, "Smoothness": smoothness_suffix},
            "Smoothness" if invert_smoothness else None,
            output_dir=output_dir,
            save=save,
            **kwargs,
        )

    @classmethod
    def unpack_specular_gloss(
        cls,
        map_path: str,
        output_dir: str = None,
        specular_suffix: str = "_Specular",
        gloss_suffix: str = "_Glossiness",
        invert_gloss: bool = False,
        save: bool = True,
        **kwargs,
    ) -> Union[Tuple[str, str], Tuple["Image.Image", "Image.Image"]]:
        """Body of :meth:`MapFactory.unpack_specular_gloss`."""
        return cls._unpack(
            map_path,
            {"RGB": "Specular", "A": "Glossiness"},
            {"Specular": specular_suffix, "Glossiness": gloss_suffix},
            "Glossiness" if invert_gloss else None,
            output_dir=output_dir,
            save=save,
            **kwargs,
        )

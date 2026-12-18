# !/usr/bin/python
# coding=utf-8
"""Workflow handlers (Strategy pattern) for the texture MapFactory.

Each handler decides whether it applies to a given ``TextureProcessor`` context
and, if so, produces one or more output maps. Split out of the monolithic
``map_factory`` module.

``MapFactory`` is resolved at call time through ``_factory()`` (handlers call
its stateless primitives at runtime, but MapFactory names the handler classes
at class-definition time, so importing it here would form a cycle).
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple

# From this package:
from pythontk.img_utils._img_utils import ImgUtils
from pythontk.core_utils.engines.textures.map_registry import MapRegistry
from .processor import TextureProcessor


def _factory():
    """Resolve ``MapFactory`` at call time.

    It cannot be imported at module level: ``MapFactory`` names the handler
    classes at class-definition time, so a top-level import here closes a
    cycle. The package ``__init__`` used to paper over that by assigning the
    resolved class onto this module once everything was defined -- an
    import-time side effect that also left the module wrong on its own, since
    reloading it alone restored the ``None`` placeholder and every primitive
    call raised ``AttributeError: 'NoneType' object has no attribute ...``.

    Resolving inside the call is correct however the module was loaded, and
    ``sys.modules`` makes the repeat cost a dict lookup. It is also the test
    seam: patch this function to inject a stub factory.

    (A module-level ``__getattr__`` looks like it would do the same job with no
    call-site change, but PEP 562 covers ``module.attr`` from outside only -- a
    bare global lookup inside this module raises ``NameError``.)
    """
    from ._map_factory import MapFactory

    return MapFactory


class WorkflowHandler(ABC):
    """Abstract base for workflow-specific map processing."""

    #: The packed map types this handler writes by rules of its own, which
    #: :class:`PackedMapHandler` leaves to it.
    PACKS: Tuple[str, ...] = ()

    @abstractmethod
    def can_handle(self, context: TextureProcessor) -> bool:
        """Check if this handler should process the workflow."""
        pass

    @abstractmethod
    def process(self, context: TextureProcessor) -> Optional[str]:
        """Process and return the output map path."""
        pass

    @abstractmethod
    def get_consumed_types(self) -> List[str]:
        """Return list of map types this handler consumes."""
        pass

    def is_explicitly_requested(self, context: TextureProcessor, map_type: str) -> bool:
        """Check if a map type is explicitly requested in the config.

        Checks for:
        1. Exact key match (e.g. "orm_map")
        2. Lowercase key match (e.g. "orm")
        """
        key = map_type.lower()
        key_map = f"{key}_map"

        return context.config.get(key, False) or context.config.get(key_map, False)

    def packing_enabled(self, context: TextureProcessor) -> bool:
        """Whether packed-map generation is enabled for this run.

        Legacy support: 'convert' implies packing.
        New support: 'pack' explicitly controls packing.
        """
        return bool(context.config.get("pack", context.config.get("convert", True)))


class ORMMapHandler(WorkflowHandler):
    """Handles Unreal Engine / glTF ORM packing."""

    PACKS = ("ORM",)

    def can_handle(self, context: TextureProcessor) -> bool:
        if not self.packing_enabled(context):
            return False

        # Explicitly disabled?
        if context.config.get("orm_map") is False:
            return False

        # Explicit Logic: Config requests ORM
        if self.is_explicitly_requested(context, "ORM"):
            return True

        # Implicit Logic: Disabled to prevent greedy generation
        return False

    def process(self, context: TextureProcessor) -> Optional[str]:
        # An ORM already in the inventory passes through verbatim (mirrors
        # MRAO/MaskMap). Re-deriving would round-trip through the conversion
        # registry — and because the AO lookup below runs before the unpack
        # caches its channels, the repack would silently replace AO with white.
        existing = context.inventory.get("ORM")
        if existing:
            return context.save_map(existing, "ORM", source_images=[existing])

        # Resolve required components with smart fallbacks
        ao = context.resolve_map("Ambient_Occlusion", allow_conversion=False)
        roughness = context.resolve_map("Roughness", allow_conversion=True)
        metallic = context.resolve_map("Metallic", allow_conversion=True)

        if not ao:
            if context.logger:
                context.logger.warning("No AO map, using white for ORM red channel")

        # An absent channel stores its type's absent value
        # (MapRegistry.absent_fills: AO white, roughness white, metallic
        # black -- unoccluded, matte, dielectric). AO is exempt from the rule
        # below: white IS an unbaked surface. A flat roughness or metallic is
        # indistinguishable downstream from an authored one, so those only
        # ship when the Missing Maps rule tolerates them.
        allow_incomplete = MapRegistry.allow_incomplete_pack(
            context.config, [ao, roughness, metallic]
        )
        for name, channel, resolved in (
            ("roughness", "green", roughness),
            ("metallic", "blue", metallic),
        ):
            if resolved:
                continue
            if not allow_incomplete:
                if context.logger:
                    context.logger.warning(f"No {name} map for ORM {channel} channel")
                return None
            if context.logger:
                context.logger.warning(
                    f"No {name} map for ORM {channel} channel, using its absent "
                    "value (Missing Maps rule)"
                )

        try:
            # The packer owns the channel order and the fills for absent
            # inputs (each channel's absent value) — shared with the
            # standalone pack/unpack pair the DCC bridges call. save=False
            # returns the PIL image so save_map keeps routing the write.
            orm_map = _factory().pack_orm_texture(ao, roughness, metallic, save=False)
            if context.logger:
                context.logger.info(
                    "Created Unreal/glTF ORM map", extra={"preset": "highlight"}
                )
            sources = [img for img in [ao, roughness, metallic] if img]
            return context.save_map(orm_map, "ORM", source_images=sources)
        except Exception as e:
            if context.logger:
                context.logger.error(f"Error creating ORM map: {str(e)}")
            return None

    def get_consumed_types(self) -> List[str]:
        return [
            "Metallic",
            "Roughness",
            "Smoothness",
            "Glossiness",
            "Ambient_Occlusion",
            "AO",
            "Specular",
            "ORM",
        ]


class MRAOMapHandler(WorkflowHandler):
    """Handles MRAO packing (Metallic R, Roughness G, AO B by default).

    Mirror of :class:`ORMMapHandler` for pipelines that prefer an engine-style
    M/R/AO channel order. Honors ``mrao_layout`` config (``"rgb"`` /
    ``"rgba"``) to optionally produce a 4-channel layout parallel to MSAO.
    """

    PACKS = ("MRAO",)

    def can_handle(self, context: TextureProcessor) -> bool:
        if not self.packing_enabled(context):
            return False

        # Explicitly disabled?
        if context.config.get("mrao_map") is False:
            return False

        if self.is_explicitly_requested(context, "MRAO"):
            return True

        return False

    def process(self, context: TextureProcessor) -> Optional[str]:
        existing = context.inventory.get("MRAO")
        if existing:
            return context.save_map(existing, "MRAO", source_images=[existing])

        # Request the target type only — the conversion registry derives it
        # (e.g. Specular -> Metallic). Listing "Specular" as a preferred type
        # would return the raw spec file verbatim as metallic data.
        metallic = context.resolve_map("Metallic", allow_conversion=True)
        ao = context.resolve_map("Ambient_Occlusion", allow_conversion=False)
        roughness, invert = context.resolve_roughness_channel()

        if not any([metallic, roughness, ao]):
            return None

        # As with ORM: an absent channel stores its absent value, and only
        # metallic and roughness -- whose flat fill reads as authored -- gate
        # on the Missing Maps rule.
        allow_incomplete = MapRegistry.allow_incomplete_pack(
            context.config, [metallic, roughness, ao]
        )
        for name, channel, resolved in (
            ("metallic", "red", metallic),
            ("roughness", "green", roughness),
        ):
            if not resolved and not allow_incomplete:
                if context.logger:
                    context.logger.warning(f"No {name} map for MRAO {channel} channel")
                return None

        layout = context.config.get("mrao_layout", "rgb")
        detail = None
        if layout == "rgba":
            detail = context.resolve_map(
                "Detail_Mask", "Detail", allow_conversion=False
            )

        try:
            mrao_image = _factory().pack_mrao_texture(
                metallic_map_path=metallic,
                roughness_map_path=roughness,
                ao_map_path=ao,
                detail_map_path=detail,
                layout=layout,
                invert_roughness=invert,
                save=False,
            )
            if context.logger:
                context.logger.info(
                    f"Created MRAO map (layout={layout})",
                    extra={"preset": "highlight"},
                )
            sources = [img for img in [metallic, roughness, ao, detail] if img]
            return context.save_map(mrao_image, "MRAO", source_images=sources)
        except Exception as e:
            if context.logger:
                context.logger.error(f"Error creating MRAO map: {str(e)}")
            return None

    def get_consumed_types(self) -> List[str]:
        return [
            "Metallic",
            "MRAO",
            "Roughness",
            "Smoothness",
            "Glossiness",
            "Ambient_Occlusion",
            "AO",
            "Specular",
            "Detail",
            "Detail_Mask",
        ]


class MaskMapHandler(WorkflowHandler):
    """Handles the HDRP Mask Map (MSAO)."""

    PACKS = ("MSAO",)

    def can_handle(self, context: TextureProcessor) -> bool:
        if not self.packing_enabled(context):
            return False

        # Explicit Logic: Config requests Mask Map
        if self.is_explicitly_requested(
            context, "Mask"
        ) or self.is_explicitly_requested(context, "MSAO"):
            return True

        # Implicit Logic: Disabled to prevent greedy generation
        return False

    def process(self, context: TextureProcessor) -> Optional[str]:
        existing = context.inventory.get("MSAO")
        if existing:
            return context.save_map(existing, "MSAO", source_images=[existing])

        # Request the target type only — the conversion registry derives it
        # (e.g. Specular -> Metallic). Listing "Specular" as a preferred type
        # would return the raw spec file verbatim as metallic data.
        metallic = context.resolve_map("Metallic", allow_conversion=True)
        ao = context.resolve_map("Ambient_Occlusion", allow_conversion=False)

        # Resolve the smoothness channel with inversion tracking. When nothing
        # resolves, leave None — pack_msao_texture fills the alpha with the
        # absent smoothness (0, matte); substituting another map's data (e.g.
        # metallic) would bake wrong smoothness values into the Mask Map.
        smoothness, invert = context.resolve_smoothness_channel()

        # Ensure we have at least one component
        resolved = [c for c in (metallic, ao, smoothness) if c]
        if not resolved:
            return None

        # A lone resolved channel is one map wearing a packed name: the other two
        # become constant fills, so it gates on the Missing Maps rule and all
        # three packings agree that a single channel needs 'Pack Anyway'. (Only
        # the AO-only case used to gate here, which left a metallic-only or
        # smoothness-only set writing a Mask Map under EVERY rule.) The absent-
        # smoothness rule is separate and below — this one is about COUNT.
        allow_incomplete = MapRegistry.allow_incomplete_pack(context.config, resolved)
        if len(resolved) < 2:
            if not allow_incomplete:
                return None
            if context.logger:
                context.logger.info(
                    "Only one source map present, generating Mask Map with "
                    "defaults for the other channels"
                )

        # Counting resolved channels cannot express the rule above, because the
        # count is 2 for all three pairs and only ONE of them hides authoring.
        # An absent smoothness fills matte (its absent value, 0) -- never a
        # mirror -- but a flat smoothness reads downstream as an authored one,
        # so it gates on the Missing Maps rule; an absent AO (white,
        # unoccluded) and an absent metallic (black, dielectric) are what an
        # unbaked, non-metal surface IS, so both stay exempt — the same shape
        # as ORM/MRAO, which name their gated channels instead of counting.
        if not smoothness:
            if not allow_incomplete:
                if context.logger:
                    context.logger.warning(
                        "No smoothness/roughness/glossiness map for the Mask Map "
                        "smoothness channel"
                    )
                return None
            if context.logger:
                context.logger.warning(
                    "No smoothness/roughness/glossiness map for the Mask Map "
                    "smoothness channel, using matte (Missing Maps rule)"
                )

        if not metallic:
            if context.logger:
                context.logger.info("No metallic map for Mask Map, using black")

        if not ao:
            if context.logger:
                context.logger.info("No AO map, using white for Mask Map green channel")

        layout = context.config.get("mask_map_layout", "rgba")
        detail = None
        if layout == "rgba":
            detail = context.resolve_map(
                "Detail_Mask", "Detail", allow_conversion=False
            )

        try:
            mask_map_image = _factory().pack_msao_texture(
                metallic_map_path=metallic,
                ao_map_path=ao,
                alpha_map_path=smoothness,
                detail_map_path=detail,
                invert_alpha=invert,
                layout=layout,
                save=False,
            )
            if context.logger:
                context.logger.info(
                    f"Created HDRP Mask Map (layout={layout})",
                    extra={"preset": "highlight"},
                )
            sources = [img for img in [metallic, ao, smoothness, detail] if img]
            return context.save_map(mask_map_image, "MSAO", source_images=sources)
        except Exception as e:
            if context.logger:
                context.logger.error(f"Error creating Mask Map: {str(e)}")
            return None

    def get_consumed_types(self) -> List[str]:
        return [
            "Metallic",
            "Metallic_Smoothness",
            "MSAO",
            "Roughness",
            "Smoothness",
            "Glossiness",
            "Ambient_Occlusion",
            "Specular",
        ]


class MetallicSmoothnessHandler(WorkflowHandler):
    """Handles packed Metallic+Smoothness."""

    PACKS = ("Metallic_Smoothness",)

    def can_handle(self, context: TextureProcessor) -> bool:
        if not self.packing_enabled(context):
            return False

        # Explicitly disabled?
        if context.config.get("metallic_smoothness") is False:
            return False

        # Explicit Logic: Config requests Metallic Smoothness
        if self.is_explicitly_requested(context, "Metallic_Smoothness"):
            return True

        # Fallback Logic: Check if we are a fallback for any failed requested map
        registry = MapRegistry()
        for map_name in registry.get_map_types():
            if self.is_explicitly_requested(context, map_name):
                if map_name not in context.used_maps:
                    map_def = registry.get(map_name)
                    if map_def and "Metallic_Smoothness" in map_def.output_fallbacks:
                        return True

        # Implicit Logic: Disabled to prevent greedy generation
        return False

    def process(self, context: TextureProcessor) -> Optional[str]:
        existing = context.inventory.get("Metallic_Smoothness")
        if existing:
            return context.save_map(
                existing, "Metallic_Smoothness", source_images=[existing]
            )

        # Target type only — conversions derive Metallic from Specular etc.;
        # a raw spec file must never stand in for metallic data verbatim.
        metallic = context.resolve_map("Metallic", allow_conversion=True)
        if not metallic:
            return None

        alpha_map, invert = context.resolve_smoothness_channel()

        if not alpha_map:
            return context.save_map(metallic, "Metallic", source_images=[metallic])

        try:
            combined = _factory().pack_smoothness_into_metallic(
                metallic, alpha_map, invert_alpha=invert, save=False
            )
            if context.logger:
                context.logger.info(
                    "Packed smoothness into metallic", extra={"preset": "highlight"}
                )
            sources = [img for img in [metallic, alpha_map] if img]
            return context.save_map(
                combined, "Metallic_Smoothness", source_images=sources
            )
        except Exception as e:
            if context.logger:
                context.logger.error(f"Error packing metallic/smoothness: {str(e)}")
            return context.save_map(metallic, "Metallic", source_images=[metallic])

    def get_consumed_types(self) -> List[str]:
        return [
            "Metallic",
            "Metallic_Smoothness",
            "Roughness",
            "Smoothness",
            "Glossiness",
            "Specular",
        ]


class PackedMapHandler(WorkflowHandler):
    """Writes each packing a run asks for that no other handler writes, from its
    declaration alone: ``MapType.channels`` names what each channel holds and
    ``config_key`` the flag that asks for it.

    What a packing registered as data needs (``MapRegistry.register``). One with
    rules of its own takes a handler of its own.

    A channel's map follows the rules the built-in packings share: roughness is
    found from a stored smoothness and the reverse, an absent one stores its
    type's absent value, and one that would pass for authored (anything but an
    occlusion or a channel marked optional) is written only as the Missing Maps
    rule allows.
    """

    #: Found together, so one packed is none written loose.
    _SAME_MAP = {
        "Roughness": ("Smoothness", "Glossiness"),
        "Smoothness": ("Roughness", "Glossiness"),
        "Metallic": ("Specular",),
    }

    def __init__(self) -> None:
        self._consumed: set = set()

    def _wanted(self, context: TextureProcessor) -> List[Any]:
        """The packings this run asks for that are this handler's to write."""
        if not self.packing_enabled(context):
            return []
        owned = {
            name
            for handler in _factory()._workflow_handlers
            for name in getattr(handler, "PACKS", ())
        }
        registry = MapRegistry()
        return [
            entry
            for entry in map(registry.get, registry.get_map_types())
            if entry.is_packed
            and context.config.get(entry.config_key)
            and entry.name not in owned
            and entry.name not in context.written
        ]

    def can_handle(self, context: TextureProcessor) -> bool:
        return bool(self._wanted(context))

    def process(self, context: TextureProcessor) -> List[str]:
        """Returns a list: a run may ask for several packings."""
        return [path for path in (self._write(e, context) for e in self._wanted(context)) if path]

    def _write(self, entry: Any, context: TextureProcessor) -> Optional[str]:
        """*entry*'s packed map written; ``None``, and why logged, when it is not."""

        def refused(why: str) -> None:
            if context.logger:
                context.logger.warning(f"{entry.name} not packed: {why}")

        existing = context.inventory.get(entry.name)
        if existing:
            self._consumed.update((entry.name, *entry.replaces))
            return context.save_map(existing, entry.name, source_images=[existing])

        layout = {channel: name.rstrip("?") for channel, name in entry.channels.items()}
        if not set(layout) <= set("RGBA"):
            return refused(
                f"its layout ({', '.join(layout)}) is not one map per channel, which "
                "takes a handler of its own (MapFactory.register_handler)"
            )
        if "A" in layout and entry.mode not in ("RGBA", None):
            return refused(f"it fills an alpha its mode ({entry.mode}) does not have")

        # Occlusion last: it is never converted, and one packed in another map
        # is in the inventory only once a channel beside it was asked for.
        found = {
            channel: self._source(context, name)
            for channel, name in sorted(
                layout.items(), key=lambda item: item[1] == "Ambient_Occlusion"
            )
        }
        sources = [image for image, _invert in found.values() if image]
        missing = [
            name
            for channel, name in entry.channels.items()
            if not found[channel][0] and name != "Ambient_Occlusion" and not name.endswith("?")
        ]
        if not sources:
            return refused("the set has none of its maps")
        if missing and not MapRegistry.allow_incomplete_pack(context.config, sources):
            return refused(f"no {' or '.join(missing)} map")
        try:
            image = ImgUtils.pack_channels(
                channel_files={channel: image for channel, (image, _) in found.items()},
                out_mode="RGBA" if "A" in layout else "RGB",
                fill_values=MapRegistry.absent_fills(layout),
                invert_channels=[c for c, (image, invert) in found.items() if image and invert],
            )
            path = context.save_map(image, entry.name, source_images=sources)
        except Exception as e:
            if context.logger:
                context.logger.error(f"Error creating {entry.name} map: {str(e)}")
            return None
        self._consumed.update((entry.name, *entry.replaces, *layout.values()))
        return path

    @staticmethod
    def _source(context: TextureProcessor, map_type: str) -> Tuple[Any, bool]:
        """``(map, whether it is stored inverted)`` for a channel of *map_type*."""
        if map_type == "Roughness":
            return context.resolve_roughness_channel()
        if map_type == "Smoothness":
            return context.resolve_smoothness_channel()
        # An occlusion no file holds is white, never one made from another map.
        convert = map_type != "Ambient_Occlusion"
        return context.resolve_map(map_type, allow_conversion=convert), False

    def get_consumed_types(self) -> List[str]:
        alike = (name for used in self._consumed for name in self._SAME_MAP.get(used, ()))
        return sorted(self._consumed.union(alike))


class SeparateMetallicRoughnessHandler(WorkflowHandler):
    """Handles separate metallic and roughness maps."""

    def can_handle(self, context: TextureProcessor) -> bool:
        # This is the default/fallback handler
        return True

    def process(self, context: TextureProcessor) -> List[str]:
        """Returns list since this produces multiple maps."""
        output_maps = []

        # Request the target type only. Listing "Smoothness"/"Specular" as
        # preferred types would return those raw files verbatim under the
        # target name (an un-inverted Smoothness saved as "_Roughness");
        # the conversion registry performs the correct derivations.
        if "Metallic" not in context.used_maps:
            metallic = context.resolve_map("Metallic", allow_conversion=True)
            if metallic:
                output_maps.append(
                    context.save_map(metallic, "Metallic", source_images=[metallic])
                )
                context.mark_used("Metallic", "Specular")

        if "Roughness" not in context.used_maps:
            roughness = context.resolve_map("Roughness", allow_conversion=True)
            if roughness:
                output_maps.append(
                    context.save_map(roughness, "Roughness", source_images=[roughness])
                )
                context.mark_used("Roughness", "Smoothness", "Glossiness")

        return output_maps

    def get_consumed_types(self) -> List[str]:
        return ["Metallic", "Roughness", "Smoothness", "Glossiness", "Specular"]


class BaseColorHandler(WorkflowHandler):
    """Handles base color / albedo with optional packing."""

    PACKS = ("Albedo_Transparency",)

    def can_handle(self, context: TextureProcessor) -> bool:
        return True  # Always processes if base color exists

    def process(self, context: TextureProcessor) -> Optional[str]:
        # Check if we have a pre-existing Albedo_Transparency map
        if "Albedo_Transparency" in context.inventory:
            if context.logger:
                context.logger.info(
                    "Processing existing Albedo_Transparency map",
                    extra={"preset": "highlight"},
                )
            context.mark_used("Albedo_Transparency")
            return context.save_map(
                context.inventory["Albedo_Transparency"], "Albedo_Transparency"
            )

        # Resolve base color
        base_color = context.resolve_map("Base_Color", allow_conversion=False)
        if not base_color:
            return None

        # Check if we should create Albedo_Transparency
        # Only if explicitly requested AND we have opacity data (separate or packed)
        create_albedo_transparency = False
        opacity = None

        if self.is_explicitly_requested(context, "Albedo_Transparency"):
            # Check for separate opacity map
            opacity = context.resolve_map("Opacity", allow_conversion=False)
            if opacity:
                create_albedo_transparency = True
            else:
                # Check if base color has alpha channel
                try:
                    if isinstance(base_color, str):
                        img = context.get_cached_image(base_color)
                    else:
                        img = base_color
                    if "A" in img.getbands():
                        # Check if alpha is not fully opaque
                        # This might be expensive for large images, but necessary
                        # Optimization: Just assume if A exists, it's intended?
                        # Or check extrema?
                        extrema = img.getextrema()
                        if len(extrema) == 4:  # RGBA
                            alpha_min, alpha_max = extrema[3]
                            if alpha_min < 255:
                                create_albedo_transparency = True
                except Exception:
                    pass

        if create_albedo_transparency:
            if context.logger:
                context.logger.info(
                    "Processing albedo with transparency", extra={"preset": "highlight"}
                )
            if opacity:
                try:
                    combined = _factory().pack_transparency_into_albedo(
                        base_color, opacity, save=False
                    )
                    if context.logger:
                        context.logger.info(
                            "Packed transparency into albedo",
                            extra={"preset": "highlight"},
                        )
                    context.mark_used(
                        "Base_Color",
                        "Diffuse",
                        "Opacity",
                        "Transparency",
                        "Albedo_Transparency",
                    )
                    sources = [img for img in [base_color, opacity] if img]
                    return context.save_map(
                        combined, "Albedo_Transparency", source_images=sources
                    )
                except Exception as e:
                    if context.logger:
                        context.logger.error(
                            f"Error packing transparency: {str(e)}",
                            extra={"preset": "error"},
                        )
                    # Packing failed, but the caller explicitly requested an
                    # Albedo_Transparency output. Preserve that output contract
                    # by saving the un-packed base color under the requested
                    # slot instead of silently falling through to a plain
                    # Base_Color map (wrong filename, no signal). Opacity is left
                    # un-marked so a separate Opacity map still passes through to
                    # its own slot.
                    context.mark_used("Base_Color", "Diffuse", "Albedo_Transparency")
                    return context.save_map(
                        base_color, "Albedo_Transparency", source_images=[base_color]
                    )
            else:
                # Base color already has alpha, just save it as Albedo_Transparency
                # Practical Lens: We only rename Base_Color to Albedo_Transparency if it
                # actually contains transparency data. Otherwise, we keep it as Base_Color
                # to avoid misleading filenames.
                context.mark_used("Base_Color", "Diffuse", "Albedo_Transparency")
                return context.save_map(
                    base_color, "Albedo_Transparency", source_images=[base_color]
                )

        # Fallback to standard Base Color processing
        if context.logger:
            context.logger.info("Processing base color", extra={"preset": "highlight"})

        # Clean up base color if requested
        if context.config.get("cleanup_base_color", False):
            metallic = context.resolve_map("Metallic", allow_conversion=False)
            if metallic:
                try:
                    base_img = ImgUtils.ensure_image(base_color)
                    metallic_img = ImgUtils.ensure_image(metallic)
                    cleaned = _factory().convert_base_color_to_albedo(
                        base_img, metallic_img
                    )
                    if context.logger:
                        context.logger.info(
                            "Cleaned base color to true albedo",
                            extra={"preset": "highlight"},
                        )
                    context.mark_used("Base_Color", "Diffuse")
                    sources = [img for img in [base_color, metallic] if img]
                    return context.save_map(
                        cleaned, "Base_Color", source_images=sources
                    )
                except Exception as e:
                    if context.logger:
                        context.logger.error(
                            f"Error cleaning base color: {str(e)}",
                            extra={"preset": "error"},
                        )

        context.mark_used("Base_Color", "Diffuse")
        return context.save_map(base_color, "Base_Color", source_images=[base_color])

    def get_consumed_types(self) -> List[str]:
        # Opacity/Transparency are deliberately absent: they are only consumed
        # when actually packed into Albedo_Transparency (marked in process());
        # otherwise a separate Opacity map must pass through to its own slot.
        return [
            "Base_Color",
            "Diffuse",
            "Albedo_Transparency",
        ]


class NormalMapHandler(WorkflowHandler):
    """Handles normal map format conversion."""

    def can_handle(self, context: TextureProcessor) -> bool:
        return True  # Always processes if normal exists

    def process(self, context: TextureProcessor) -> Optional[str]:
        target_format = context.config.get("normal_type", "OpenGL")
        target_key = f"Normal_{target_format}"

        # 1. Try exact match (e.g. Normal_OpenGL)
        if target_key in context.inventory:
            if context.logger:
                context.logger.info(
                    f"Processing existing {target_format} normal map",
                    extra={"preset": "highlight"},
                )
            context.mark_used(target_key)
            return context.save_map(
                context.inventory[target_key],
                target_key,
                source_images=[context.inventory[target_key]],
            )

        # 2. Try opposite match (e.g. Normal_DirectX) -> Convert
        opposite_key = f"Normal_{self._opposite(target_format)}"
        if opposite_key in context.inventory:
            # Check if conversion is allowed
            # Legacy support: 'convert' implies type conversion
            # New support: 'convert_type' explicitly controls type conversion
            allow_conversion = context.config.get(
                "convert_type", context.config.get("convert", True)
            )

            if allow_conversion:
                # Let resolve_map handle the conversion via registry
                normal = context.resolve_map(target_key, allow_conversion=True)
                if normal:
                    if context.logger:
                        context.logger.info(
                            f"Converted {self._opposite(target_format)} to {target_format}",
                            extra={"preset": "highlight"},
                        )
                    context.mark_used(opposite_key)
                    return context.save_map(
                        normal,
                        target_key,
                        source_images=[context.inventory[opposite_key]],
                    )
            else:
                # If conversion not allowed, just save the opposite map as is (or skip?)
                # Usually we want to save it even if wrong format if conversion is disabled
                if context.logger:
                    context.logger.info(
                        f"Skipping conversion of {self._opposite(target_format)} to {target_format} (convert_type=False)",
                        extra={"preset": "highlight"},
                    )
                context.mark_used(opposite_key)
                return context.save_map(
                    context.inventory[opposite_key],
                    opposite_key,
                    source_images=[context.inventory[opposite_key]],
                )

        # 3. Try generic Normal
        if "Normal" in context.inventory:
            normal_map = context.inventory["Normal"]

            # Attempt to detect format
            detected_format = _factory().detect_normal_map_format(normal_map)

            if detected_format:
                if context.logger:
                    context.logger.info(
                        f"Detected {detected_format} format from generic normal map",
                        extra={"preset": "highlight"},
                    )

                # If detected format matches target, save as target
                if detected_format == target_format:
                    context.mark_used("Normal")
                    return context.save_map(
                        normal_map, target_key, source_images=[normal_map]
                    )

                # If detected format is opposite, convert
                else:
                    # Check if conversion is allowed
                    allow_conversion = context.config.get(
                        "convert_type", context.config.get("convert", True)
                    )

                    if allow_conversion:
                        if context.logger:
                            context.logger.info(
                                f"Converting detected {detected_format} to {target_format}",
                                extra={"preset": "highlight"},
                            )
                        # We can use the registry converters if we temporarily treat it as the detected type
                        # Or just call MapFactory directly
                        if detected_format == "DirectX":  # Target is OpenGL
                            converted = _factory().convert_normal_map_format(
                                normal_map, target_format="opengl", save=False
                            )
                        else:  # Detected OpenGL, Target is DirectX
                            converted = _factory().convert_normal_map_format(
                                normal_map, target_format="directx", save=False
                            )

                        context.mark_used("Normal")
                        return context.save_map(
                            converted, target_key, source_images=[normal_map]
                        )
                    else:
                        if context.logger:
                            context.logger.info(
                                f"Skipping conversion of detected {detected_format} to {target_format} (convert_type=False)",
                                extra={"preset": "highlight"},
                            )
                        # Save as generic Normal or target key?
                        # If we know it's wrong, maybe save as generic Normal to preserve it?
                        # Or save as target key but warn?
                        # Let's save as generic Normal
                        context.mark_used("Normal")
                        return context.save_map(
                            normal_map, "Normal", source_images=[normal_map]
                        )

            # Fallback: Format unknown
            # Practical Lens: If we can't detect the format, keep it generic "Normal"
            if context.logger:
                context.logger.info(
                    "Processing generic normal map (format indeterminate)",
                    extra={"preset": "highlight"},
                )
            context.mark_used("Normal")
            return context.save_map(normal_map, "Normal", source_images=[normal_map])

        # 4. Fallback (Bump, Height, etc) -> Convert to target_key
        # These are safe to convert because we know they are NOT normal maps
        normal = context.resolve_map(target_key, allow_conversion=True)

        if normal:
            if context.logger:
                context.logger.info(
                    "Generated normal map from Bump/Height",
                    extra={"preset": "highlight"},
                )
            # Mark only the map the conversion actually consumed (Bump is
            # preferred by the registered conversions). Height drives its own
            # engine slot (parallax/displacement) — marking it used when the
            # normal came from Bump would swallow a real Height map that must
            # still pass through.
            if context.inventory.get("Bump"):
                context.mark_used("Bump")
                source = context.inventory["Bump"]
            else:
                context.mark_used("Height")
                source = context.inventory.get("Height")
            sources = [source] if source else []
            return context.save_map(normal, target_key, source_images=sources)

        return None

    @staticmethod
    def _opposite(format_type: str) -> str:
        return "DirectX" if format_type == "OpenGL" else "OpenGL"

    def get_consumed_types(self) -> List[str]:
        # Bump/Height are deliberately absent: they are only consumed when a
        # normal map is actually generated from them (marked in process()).
        # Height drives its own engine slot (parallax/displacement), so
        # processing an existing normal map must not swallow it.
        # Read from the registry so a normal type added there is consumed here
        # too, instead of leaking through as an unhandled passthrough map.
        return list(MapRegistry.NORMAL_TYPES)


class OutputFallbackHandler(WorkflowHandler):
    """Handles outputting fallback maps for failed requests."""

    def can_handle(self, context: TextureProcessor) -> bool:
        return True

    def process(self, context: TextureProcessor) -> List[str]:
        if not context.config.get("use_output_fallbacks", True):
            return []

        output_maps = []
        registry = MapRegistry()

        # Identify all requested maps
        requested_maps = []
        for map_name in registry.get_map_types():
            if self.is_explicitly_requested(context, map_name):
                requested_maps.append(map_name)

        # Helper to recursively get fallbacks
        def get_all_fallbacks(map_type):
            fallbacks = []

            def _recurse(mt):
                m = registry.get(mt)
                if m and m.output_fallbacks:
                    for fb in m.output_fallbacks:
                        if fb not in fallbacks:
                            fallbacks.append(fb)
                            _recurse(fb)

            _recurse(map_type)
            return fallbacks

        for req in requested_maps:
            # If the requested map was generated (or its inputs consumed), we assume success.
            # But checking inputs is hard for packed maps.
            # Instead, we just check if the fallbacks are present and unused.

            fallbacks = get_all_fallbacks(req)
            for fb in fallbacks:
                if fb in context.inventory and fb not in context.used_maps:
                    # Special check: Don't output if it's a packed map that wasn't generated
                    # (Packed maps in inventory are usually just paths, but if they exist they should be used)
                    # If it's a component map (Metallic, Smoothness), output it.

                    path = context.save_map(
                        context.inventory[fb], fb, source_images=[context.inventory[fb]]
                    )
                    output_maps.append(path)
                    context.mark_used(fb)
                    if context.logger:
                        context.logger.info(
                            f"Outputting fallback map: {fb} (fallback for {req})",
                            extra={"preset": "highlight"},
                        )

        return output_maps

    def get_consumed_types(self) -> List[str]:
        return []  # Dynamic

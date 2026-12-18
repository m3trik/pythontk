import logging
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple, Union
from pythontk.core_utils.singleton_mixin import SingletonMixin
from pythontk.file_utils.tiled_path import TiledPath

logger = logging.getLogger(__name__)


class WF:
    """Workflow identifiers.

    One entry per *material model* — which maps get packed, and by what normal
    convention. Delivery concerns (container, bit depth, size budget) are a
    separate axis, owned by ``output_template.OutputTemplates``.

    WebXR has no entry of its own: the WebXR runtime material model *is* glTF 2.0
    (ORM packing, +Y normals), so :attr:`GLTF` is the profile for it, and the
    web/headset delivery ceiling rides on that profile's ``DeliveryBudget``. A
    second key would resolve to a byte-identical config under a different name.
    """

    STD = "PBR Metallic/Roughness"
    URP = "Unity URP Lit"
    HDRP = "Unity HDRP"
    UE = "Unreal Engine"
    GLTF = "glTF 2.0"
    GODOT = "Godot"
    SPEC = "PBR Specular/Glossiness"

    # Groups
    ALL_ENGINES = [URP, HDRP, UE, GLTF, GODOT]


@dataclass
class _WorkflowPreset:
    """Internal configuration for workflow presets."""

    albedo_transparency: bool = False
    metallic_smoothness: bool = False
    mask_map: bool = False
    orm_map: bool = False
    mrao_map: bool = False
    opacity: bool = False
    emissive: bool = False
    ambient_occlusion: bool = False
    convert_specgloss_to_pbr: bool = False
    normal_type: str = "OpenGL"
    cleanup_base_color: bool = False
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MapType:
    """Defines the properties of a texture map type."""

    name: str
    aliases: List[str]
    color_space: str = "Linear"  # "sRGB" or "Linear"
    mode: Optional[str] = "RGB"  # "RGB", "RGBA", "L"; None = preserve natural mode
    # What an empty map of this type holds: the value a map that is not
    # there stands for -- dielectric, matte, unoccluded, opaque. A composite
    # fills a map's empty area with it, and every packing fills a channel it
    # has no map for with that channel's type's (MapRegistry.absent_fills),
    # so an absent channel never reads as a mirror or a metal. A packed
    # type's own is its channels' (pinned by test_map_registry).
    default_background: Optional[Tuple[int, ...]] = (
        0,
        0,
        0,
        255,
    )
    is_packed: bool = False  # Is this a packed map (e.g. ORM, MSAO)?
    scale_as_mask: bool = False  # Should this map be scaled down by mask_map_scale?
    resolution_critical: bool = False  # Surface detail depends on full resolution (color, normals, emissive). Others may be downscaled as a fraction.
    input_fallbacks: List[str] = field(
        default_factory=list
    )  # Safe substitutes for INPUT (e.g. Bump -> Normal)
    output_fallbacks: List[str] = field(
        default_factory=list
    )  # Safe substitutes for OUTPUT (e.g. MSAO -> AO)
    replaces: List[str] = field(
        default_factory=list
    )  # Maps that this map renders redundant
    config_key: Optional[str] = (
        None  # SSoT for the config flag gating this packed map as a desired OUTPUT (note MSAO -> "mask_map", not "msao_map"). filter_redundant_maps consults it (where the map declares `replaces`) to choose packed vs. separate maps, and `packed_precedence` reads it to rank RIVAL packings (a set with both an ORM and an MSAO) — the flag is what says which one this workflow wants.
    )
    channels: Dict[str, str] = field(
        default_factory=dict
    )  # Packed maps only: what each channel carries in the CANONICAL layout, e.g. ORM {"R": "Ambient_Occlusion", "G": "Roughness", "B": "Metallic"}. A trailing "?" marks an optional/filler channel (MSAO's Detail) that redundancy coverage must not demand. SSoT for coverage-aware filtering and channel extraction.
    workflows: List[str] = field(default_factory=list)  # Workflows that use this map

    @staticmethod
    def compose_aliases(
        stems: Tuple[str, ...],
        tags: Tuple[str, ...],
        separators: Tuple[str, ...] = ("_", ""),
    ) -> List[str]:
        """Every ``<stem><separator><tag>`` spelling, order-preserving and de-duped.

        For map types whose name is a base token plus a *qualifier* — the normal
        conventions (``NRML_OGL``, ``NormalDX``, ``N_GL``) are the only ones in
        PBR — the spellings multiply out faster than a hand-written list stays
        complete, and each gap costs twice:

        - classification misses the file entirely (``rock_NRML_OGL`` resolved to
          nothing while its ``_DX`` twin resolved fine), and
        - :meth:`MapRegistry.get_suffix_strip_pattern` strips ONE trailing alias,
          so an unregistered compound leaves its first token welded to the base
          name (``rock_NRML_DX`` -> ``rock_NRML``) and the map lands in a
          different texture set than the rest of its bake.

        Enumerating the product is deliberate: the alternative — stripping
        suffixes in a loop until none match — eats material names, because most
        map-type tokens are also ordinary words (``Gold_Metal_Diffuse`` ->
        ``Gold``).

        Parameters:
            stems: Base tokens, e.g. ``("Normal", "NRM", "N")``.
            tags: Qualifiers appended to each stem, e.g. ``("GL", "OpenGL")``.
            separators: Joiners between the two, in preference order. The
                default is the conventional pair; the built-in table passes
                :attr:`MapRegistry._TOKEN_JOINERS` (every delimiter in
                ``MapRegistry.SEPARATORS``, plus glued) so a compound suffix is
                stripped whole no matter which delimiter the file uses.

        Returns:
            list[str]: The composed aliases, first occurrence order preserved.
        """
        composed = [
            f"{stem}{sep}{tag}" for stem in stems for tag in tags for sep in separators
        ]
        return list(dict.fromkeys(composed))

    def carried_types(self, include_optional: bool = False) -> List[str]:
        """The map types this packed map's channels carry.

        Parameters:
            include_optional: Include channels marked optional (trailing ``"?"``).

        Returns:
            list[str]: Canonical map-type names, in channel order.
        """
        types = []
        for carried in self.channels.values():
            optional = carried.endswith("?")
            if optional and not include_optional:
                continue
            types.append(carried.rstrip("?"))
        return types

    def __post_init__(self):
        # A partial packed-map contract is a latent wiring bug, not a valid
        # definition. `filter_redundant_maps` keys its precedence rules off
        # `replaces` (not `is_packed`), reads `config_key` for direction, and
        # `channels` for per-channel coverage/extraction — so each omission
        # fails differently, and silently:
        #   - `is_packed` without `replaces`/`config_key`: nothing ever retires
        #     the separate maps the packed map absorbed; both wire into the same
        #     material slots (the shipped example: packing opacity into
        #     Albedo_Transparency left the old Opacity map connected).
        #   - `replaces` without `config_key`: the direction gate is skipped and
        #     the map supersedes its components in EVERY preset, unpacked ones
        #     included.
        #   - `replaces` without `is_packed`: the marker lies to sweeps/tools
        #     that enumerate packed maps.
        #   - missing `channels`: coverage-aware filtering can't know what the
        #     map carries, so dropping it in an unpacked workflow silently
        #     loses the channels no loose map covers.
        # Fail at definition time so the next packed map type can't repeat any
        # of them. Loose maps (none of these fields) are untouched.
        if self.is_packed or self.replaces or self.channels:
            missing = [
                f
                for f, v in (
                    ("is_packed", self.is_packed),
                    ("replaces", self.replaces),
                    ("config_key", self.config_key),
                    ("channels", self.channels),
                )
                if not v
            ]
            if missing:
                raise ValueError(
                    f"Map type '{self.name}' declares a partial packed-map contract "
                    f"(missing {' and '.join(missing)}): a map that packs others "
                    "must set `is_packed=True`, declare the maps it `replaces`, "
                    "name the `config_key` that directs packed-vs-separate per "
                    "workflow, and declare its per-channel `channels` layout."
                )
            # Consistency: every carried type must be in `replaces`, or the
            # loose map a channel duplicates would never be retired when the
            # packed map wins (found live: MSAO carried Smoothness in its alpha
            # but didn't replace it, so a loose Smoothness stayed wired).
            unreplaced = [t for t in self.carried_types() if t not in self.replaces]
            if unreplaced:
                raise ValueError(
                    f"Map type '{self.name}' carries {unreplaced} in its channels "
                    "but does not list them in `replaces` — the loose map a "
                    "channel duplicates must be retired when the packed map wins."
                )


@dataclass(frozen=True)
class TextureTarget:
    """What a texture set is made for, as data: the maps a target (an engine, a
    renderer, a studio's own standard) reads, and how it wants them.

    Registered (:meth:`MapRegistry.register_target`), it is offered and resolved
    as the built-in targets are.

    Parameters:
        name: What a config's ``preset`` and an ``output_profile`` name it by.
        maps: The map types it reads, packed ones included
            (``("Base_Color", "ORM")``).
        description: What a panel says of it.
        normal_type: ``"OpenGL"`` or ``"DirectX"``: the green channel's sign.
        output: The ``OutputTemplate`` its files are written by (container, bit
            depth, budget); ``None`` for the default one.

    Raises:
        ValueError: *normal_type* is neither.
    """

    NORMAL_TYPES: ClassVar[Tuple[str, ...]] = ("OpenGL", "DirectX")

    name: str
    maps: Tuple[str, ...]
    description: str = ""
    normal_type: str = "OpenGL"
    output: Optional[Any] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "maps", tuple(self.maps))
        if self.normal_type not in self.NORMAL_TYPES:
            raise ValueError(
                f"Target {self.name!r}: normal_type is {self.normal_type!r}, not "
                f"{' or '.join(map(repr, self.NORMAL_TYPES))}."
            )


class MapRegistry(SingletonMixin):
    """Central registry for map type definitions."""

    # Policy for a packed map (ORM / MRAO / MSAO) whose source channels aren't
    # all resolvable — config key ``missing_map_rule``. Shared vocabulary with
    # the Map Packer's 'Missing Maps' control, so a set that packs there packs
    # the same way here. See :meth:`resolve_missing_map_rule`.
    MISSING_SKIP = "skip"  # default: don't write an incomplete packed map
    MISSING_MULTI = "multi"  # write it only if 2+ source channels resolved
    MISSING_FORCE = "force"  # always write; absent channels take their fill
    # Resolved source channels each rule needs before an incomplete packed map
    # is still written. SKIP needs them all, i.e. never writes an incomplete one.
    MISSING_MAP_MINIMUMS = {MISSING_SKIP: 0, MISSING_MULTI: 2, MISSING_FORCE: 1}

    _precedence_rules = None
    _workflow_settings = {
        # Each description ends with the platforms the profile actually ships to —
        # it is the string every tool renders as its preset tooltip (game_shader,
        # converter, compositor all read it from here), and "which one is right for
        # me" is answered by the target, not by the packing scheme.
        # Plain text only: Qt auto-detects rich text in tooltips, so angle brackets
        # would be parsed as markup and silently swallow the word inside them.
        # STD is also the OpenPBR profile: OpenPBR is a loose-map metal/rough
        # model with +Y normals, so a key of its own would resolve to this
        # config byte for byte (the WebXR precedent in `WF`). Its extra lobes
        # (coat, sheen/fuzz, transmission, subsurface, thin film) are loose maps
        # every profile passes through; the DCC builders wire them.
        WF.STD: {
            "description": (
                "Standard PBR workflow (Metallic/Roughness) with separate maps, "
                "including the OpenPBR lobes (coat, sheen, transmission, "
                "subsurface, thin film). Best for general use. Targets: Maya "
                "OpenPBR Surface and Standard Surface, Blender Principled BSDF, "
                "MaterialX / USD, offline rendering, Marmoset Toolbag, Substance, "
                "and any engine that takes loose maps."
            )
        },
        WF.URP: {
            "description": (
                "Unity Universal Render Pipeline. Packs Metallic (R) and Smoothness "
                "(A). Targets: Unity mobile, standalone VR (Quest), Switch, and "
                "mid-tier PC."
            )
        },
        WF.HDRP: {
            "description": (
                "Unity High Definition Render Pipeline. Uses Mask Map (Metallic, AO, "
                "Detail, Smoothness). Targets: Unity high-end PC, PS5 / Xbox Series, "
                "tethered VR, and virtual production."
            )
        },
        WF.UE: {
            "normal_type": "DirectX",
            "description": (
                "Unreal Engine. Uses ORM (Occlusion, Roughness, Metallic) and DirectX "
                "Normals. Targets: UE4 / UE5 on PC, console, mobile, and virtual "
                "production."
            ),
        },
        WF.GLTF: {
            "description": (
                "glTF 2.0 / GLB, the open runtime format. Uses ORM (Occlusion, "
                "Roughness, Metallic) and OpenGL (+Y) Normals. Targets: WebXR "
                "(Quest browser, headset and mobile XR), three.js, Babylon.js, "
                "Google model-viewer, and Blender / Godot import."
            )
        },
        WF.GODOT: {
            "normal_type": "OpenGL",
            "description": (
                "Godot Engine. Uses ORM and OpenGL Normals. Targets: Godot 4 on PC, "
                "mobile, and HTML5 / web export."
            ),
        },
        WF.SPEC: {
            "convert_specgloss_to_pbr": True,
            "description": (
                "Converts Specular/Glossiness maps to PBR Metallic/Roughness. "
                "Targets: legacy source sets — Unity Built-in Standard (Specular) "
                "and older Substance / Quixel libraries."
            ),
        },
    }
    #: Characters that count as an explicit suffix delimiter. Shared by
    #: :meth:`_alias_boundary`, :meth:`get_suffix_strip_pattern`,
    #: :attr:`_TOKEN_JOINERS` and ``MapFactory.resolve_map_type(key=False)`` —
    #: four readings of "does this filename end in a map-type suffix" that must
    #: agree, and did not while each carried its own idea of what a separator is.
    SEPARATORS = "_-. "

    # Tokens that mean "tangent-space normal map", and the tags that qualify one
    # with its handedness convention. Crossed into aliases by
    # `MapType.compose_aliases` below — see that docstring for why the product is
    # enumerated rather than matched with a repeating stripper.
    _NORMAL_TOKENS = ("Normal", "NormalMap", "Norm", "NRML", "NRM", "NML", "N")
    _OPENGL_TAGS = ("GL", "OGL", "OpenGL")
    _DIRECTX_TAGS = ("DX", "DirectX")
    # Joiners INSIDE a compound suffix, derived from `SEPARATORS` rather than
    # picked: a filename delimits the suffix and the two tokens within it the
    # same way, so covering only `_` and glued left `rock-nrml-ogl` classifying
    # as Normal_OpenGL while it based to `rock-nrml` — the very split this
    # enumeration exists to prevent, surviving under a different delimiter.
    _TOKEN_JOINERS = tuple(SEPARATORS) + ("",)

    _maps: Dict[str, MapType] = {
        "Base_Color": MapType(
            name="Base_Color",
            aliases=[
                "BaseColor",
                "BaseColour",
                "Base_Map",
                "BaseMap",
                "BaseColorMap",
                "Base_ColorMap",
                "Albedo",
                "AlbedoMap",
                "BaseColorTexture",
                "BaseMapTexture",
                "ColorMap",
                "Color",
                "Col",
                "Alb",
                "BC",
            ],
            color_space="sRGB",
            mode="RGB",
            default_background=(127, 127, 127, 255),
            input_fallbacks=["Albedo_Transparency", "Diffuse"],
            resolution_critical=True,
        ),
        "Diffuse": MapType(
            name="Diffuse",
            aliases=[
                "DiffuseMap",
                "Diff",
                "D",
            ],
            color_space="sRGB",
            mode="RGB",
            default_background=(127, 127, 127, 255),
            input_fallbacks=["Base_Color"],
            resolution_critical=True,
        ),
        "Albedo_Transparency": MapType(
            name="Albedo_Transparency",
            aliases=[
                "AlbedoTransparency",
                "AlbedoAlpha",
                "AlbedoOpacity",
                "BaseColorTransparency",
                "BaseColorAlpha",
                "BaseMapAlpha",
                "AT",
            ],
            color_space="sRGB",
            mode="RGBA",
            default_background=(127, 127, 127, 255),
            is_packed=True,
            input_fallbacks=["Base_Color"],
            # The albedo it packs and the alpha it packs both drive slots the
            # separate maps drive; without this, packing opacity into the albedo
            # leaves the old Opacity map wired alongside it.
            replaces=["Base_Color", "Diffuse", "Opacity"],
            channels={"RGB": "Base_Color", "A": "Opacity"},
            config_key="albedo_transparency",
            workflows=WF.ALL_ENGINES,
            resolution_critical=True,
        ),
        "Roughness": MapType(
            name="Roughness",
            aliases=[
                "RoughnessMap",
                "Rough",
                "RoughMap",
                "Ruff",
                "Rgh",
                "R",
            ],
            color_space="Linear",
            mode="L",
            default_background=(255, 255, 255, 255),
            input_fallbacks=["Glossiness", "Smoothness"],
        ),
        "Metallic": MapType(
            name="Metallic",
            aliases=[
                "MetallicMap",
                "Metal",
                "MetalMap",
                "Metalness",
                "Met",
                "MTL",
                "M",
            ],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
            input_fallbacks=["Specular", "Metalness"],
        ),
        "Normal": MapType(
            name="Normal",
            aliases=[
                "NormalMap",
                "Normal_Map",
                "Normals",
                "Norm",
                "NRML",
                "NRM",
                "NML",
                "N",
                "TangentSpaceNormal",
                "TSN",
            ],
            color_space="Linear",
            mode="RGB",
            default_background=(127, 127, 255, 255),
            input_fallbacks=["Normal_OpenGL", "Normal_DirectX", "Bump", "Height"],
            resolution_critical=True,
        ),
        "Normal_OpenGL": MapType(
            name="Normal_OpenGL",
            # The bare tags come first so a file named for the convention alone
            # ("rock_OGL") still classifies; the composed spellings follow.
            # BOTH orders: `NormalGL` and `GL_Normal` are equally real
            # spellings, and enumerating only one left the other falling
            # through to the untagged `Normal` type -- an inverted green
            # channel, and a suffix strip that welded the tag to the base name
            # so the map joined a different texture set than the rest of its
            # bake. A tag DETACHED from the token still does not count: these
            # are suffixes, so the two must be adjacent.
            aliases=["GL", "OGL", "OpenGL", "Normal_Tangent_GL"]
            + MapType.compose_aliases(_NORMAL_TOKENS, _OPENGL_TAGS, _TOKEN_JOINERS)
            + MapType.compose_aliases(_OPENGL_TAGS, _NORMAL_TOKENS, _TOKEN_JOINERS),
            color_space="Linear",
            mode="RGB",
            default_background=(127, 127, 255, 255),
            input_fallbacks=["Normal", "Normal_DirectX", "Bump", "Height"],
            resolution_critical=True,
        ),
        "Normal_DirectX": MapType(
            name="Normal_DirectX",
            # Both orders -- see `Normal_OpenGL`. The hand-listed `DXN` is the
            # tell that tag-first spellings were already known to exist; it was
            # the abbreviation alone that got patched, so `DXN` classified
            # while `DXNormal` did not.
            aliases=["DX", "DXN", "DirectX", "Normal_Tangent_DX"]
            + MapType.compose_aliases(_NORMAL_TOKENS, _DIRECTX_TAGS, _TOKEN_JOINERS)
            + MapType.compose_aliases(_DIRECTX_TAGS, _NORMAL_TOKENS, _TOKEN_JOINERS),
            color_space="Linear",
            mode="RGB",
            default_background=(127, 127, 255, 255),
            input_fallbacks=["Normal", "Normal_OpenGL", "Bump", "Height"],
            resolution_critical=True,
        ),
        # --- Non-tangent-space normal bakes -------------------------------
        # Registered so they do NOT classify as `Normal`. Every one of these ends
        # in the token "Normal", and longest-first matching had no longer
        # candidate to prefer, so an object-space or bent-normal bake was wired
        # into the tangent-normal slot and rendered wrong with no warning.
        # Deliberately absent from `NORMAL_TYPES`: `select_normal_type` must
        # never offer one of these as the shader's normal map — they need a
        # different shading setup, not a different handedness.
        "Normal_Object": MapType(
            name="Normal_Object",
            aliases=[
                "NormalObject",
                "ObjectNormal",
                "Object_Normal",
                "ObjectSpaceNormal",
                "Object_Space_Normal",
                "NormalOS",
                "Normal_OS",
                "OSNormal",
                "OSN",
            ],
            color_space="Linear",
            mode="RGB",
            default_background=(127, 127, 255, 255),
            resolution_critical=True,
        ),
        "Normal_World": MapType(
            name="Normal_World",
            aliases=[
                "NormalWorld",
                "WorldNormal",
                "World_Normal",
                "WorldSpaceNormal",
                "World_Space_Normal",
                "NormalWS",
                "Normal_WS",
                "WSNormal",
                "WSN",
            ],
            color_space="Linear",
            mode="RGB",
            default_background=(127, 127, 255, 255),
            resolution_critical=True,
        ),
        "Bent_Normal": MapType(
            name="Bent_Normal",
            # No bare "Bent": aliases longer than 3 chars match without a
            # boundary check, so it claimed every word ending in those letters
            # ("mat_absorbent", "mat_unbent"). The convention spells it out.
            aliases=[
                "BentNormal",
                "Normal_Bent",
                "NormalBent",
                "BentNormalMap",
            ],
            color_space="Linear",
            mode="RGB",
            default_background=(127, 127, 255, 255),
            resolution_critical=True,
        ),
        "ORM": MapType(
            name="ORM",
            aliases=[
                "OcclusionRoughnessMetallic",
                "Occlusion_Roughness_Metallic",
                "ORMMap",
            ],
            color_space="Linear",
            mode="RGB",
            default_background=(255, 255, 0, 255),
            is_packed=True,
            scale_as_mask=True,
            output_fallbacks=["Ambient_Occlusion", "Roughness", "Metallic"],
            replaces=["Metallic", "Ambient_Occlusion", "Roughness"],
            channels={"R": "Ambient_Occlusion", "G": "Roughness", "B": "Metallic"},
            config_key="orm_map",
            workflows=[WF.UE, WF.GLTF, WF.GODOT],
        ),
        "MSAO": MapType(
            name="MSAO",
            aliases=[
                "Metallic_SmoothnessAO",
                "MetallicSmoothnessAO",
                "MetallicSmoothAO",
                "MetallicSmoothness_AO",
                "MetallicSmoothnessAmbientOcclusion",
                "MetallicSmoothnessOcclusion",
                "MaskMap",
                "Mask_Map",
                "MSA",
            ],
            color_space="Linear",
            # mode=None: preserve the natural mode produced by pack_msao_texture
            # (RGBA for the default HDRP Mask Map layout, RGB for the 3-channel parallel layout).
            mode=None,
            default_background=(0, 255, 0, 0),
            is_packed=True,
            scale_as_mask=True,
            output_fallbacks=[
                "Metallic_Smoothness",
                "Ambient_Occlusion",
                "Detail_Mask",
            ],
            replaces=[
                "Metallic",
                "Ambient_Occlusion",
                "Roughness",
                # Carried in the alpha channel — omitting it left a loose
                # Smoothness map wired alongside the mask map (the channels
                # consistency check in __post_init__ now enforces this).
                "Smoothness",
                "Specular",
                "Glossiness",
                "Detail",
                "Detail_Mask",
                "Metallic_Smoothness",
            ],
            # Canonical HDRP Mask Map layout; Detail is a filler channel
            # ("?") — coverage must not demand a loose Detail_Mask for it.
            channels={
                "R": "Metallic",
                "G": "Ambient_Occlusion",
                "B": "Detail_Mask?",
                "A": "Smoothness",
            },
            config_key="mask_map",
            workflows=[WF.HDRP],
        ),
        "MRAO": MapType(
            name="MRAO",
            aliases=[
                "Metallic_RoughnessAO",
                "MetallicRoughnessAO",
                "MetallicRoughAO",
                "MetallicRoughness_AO",
                "MetallicRoughnessAmbientOcclusion",
                "MetallicRoughnessOcclusion",
                "MetalRoughAO",
                "MetalRoughAmbientOcclusion",
                "MRA",
            ],
            color_space="Linear",
            # mode=None: preserve the natural mode produced by pack_mrao_texture
            # (RGB for the default 3-channel layout, RGBA for the MSAO mirror).
            mode=None,
            default_background=(0, 255, 255, 255),
            is_packed=True,
            scale_as_mask=True,
            output_fallbacks=[
                "ORM",
                "Ambient_Occlusion",
                "Roughness",
                "Metallic",
            ],
            replaces=[
                "Metallic",
                "Ambient_Occlusion",
                "Roughness",
                "Smoothness",
                "Glossiness",
            ],
            channels={"R": "Metallic", "G": "Roughness", "B": "Ambient_Occlusion"},
            config_key="mrao_map",
            workflows=[],
        ),
        "Metallic_Smoothness": MapType(
            name="Metallic_Smoothness",
            aliases=[
                "MetallicSmoothness",
                "MetalSmooth",
                "Metal_Smooth",
                "Metal_Smoothness",
                "MetallicSmoothnessMap",
                "Metallic_SmoothnessMap",
                "MetallicGloss",
                "MetalGloss",
                "MetallicGlossMap",
                "MS",
            ],
            color_space="Linear",
            mode="RGBA",
            default_background=(0, 0, 0, 0),
            is_packed=True,
            scale_as_mask=True,
            output_fallbacks=["Metallic", "Smoothness"],
            replaces=["Metallic", "Roughness", "Smoothness", "Glossiness"],
            channels={"RGB": "Metallic", "A": "Smoothness"},
            config_key="metallic_smoothness",
            workflows=[WF.URP, WF.SPEC],
        ),
        "Ambient_Occlusion": MapType(
            name="Ambient_Occlusion",
            aliases=[
                "AmbientOcclusion",
                "Ambient",
                "Amb",
                "AO",
                "Occlusion",
                "Occ",
                "AO_Map",
                "AOMap",
                "Mixed_AO",
                "MixedAO",
            ],
            color_space="Linear",
            mode="L",
            default_background=(255, 255, 255, 255),
            input_fallbacks=["AO", "Occlusion"],
            workflows=[WF.STD],
        ),
        "Height": MapType(
            name="Height",
            aliases=[
                "HeightMap",
                "Height_Map",
                "High",
                "HGT",
                "Parallax",
                "ParallaxMap",
                "ParallaxOcclusion",
                "POM",
                "H",
            ],
            color_space="Linear",
            mode="L",
            default_background=(128, 128, 128, 255),
            input_fallbacks=["Displacement", "Bump", "Normal"],
        ),
        "Bump": MapType(
            name="Bump",
            aliases=[
                "BumpMap",
                "Bump_Map",
                "Bumpiness",
                "BumpinessMap",
                "BP",
                "B",
            ],
            color_space="Linear",
            mode="L",
            default_background=(128, 128, 128, 255),
            input_fallbacks=["Normal", "Normal_OpenGL", "Normal_DirectX", "Height"],
        ),
        "Emissive": MapType(
            name="Emissive",
            aliases=[
                "EmissiveMap",
                "Emission",
                "EmissionMap",
                # OpenPBR `emission_color` / Substance `emissiveColor`. Without
                # them the longest match was `Color`: an emission map classified
                # as the BASE COLOR and split off into a set of its own.
                "Emissive_Color",
                "EmissiveColor",
                "Emission_Color",
                "EmissionColor",
                "Emit",
                "Glow",
                "GlowMap",
                "EMI",
                "E",
                "EM",
            ],
            color_space="sRGB",
            mode="RGB",
            default_background=(0, 0, 0, 255),
            input_fallbacks=["Emission"],
            workflows=[WF.STD],
            resolution_critical=True,
        ),
        "Emissive_Mask": MapType(
            name="Emissive_Mask",
            # The retired emissive-group gate mask (``_EMask``: per-channel
            # group coverage, not color data). Kept as a type so an old
            # scene's mask still classifies as a linear mask -- never packed,
            # never wired as an emission color map -- after its groups
            # became materials (``EmissiveGroupsModel.convert_legacy``).
            aliases=[
                "EmissiveMask",
                "EmissiveGroups",
                "EMask",
            ],
            color_space="Linear",
            mode="RGBA",
            default_background=(0, 0, 0, 0),
            scale_as_mask=True,
        ),
        "Detail_Mask": MapType(
            name="Detail_Mask",
            aliases=[
                "DetailMask",
                "Detail_Map",
                "DetailMap",
                "Detail",
                "DTL",
            ],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
            scale_as_mask=True,
        ),
        "Mask": MapType(
            name="Mask",
            # The canonical name is always a resolution candidate; no aliases.
            aliases=[],
            color_space="Linear",
            mode="L",
            default_background=(255, 255, 255, 255),
            scale_as_mask=True,
            output_fallbacks=["Metallic_Smoothness", "Ambient_Occlusion"],
        ),
        "Specular": MapType(
            name="Specular",
            aliases=["SpecularMap", "Specularity", "Spec", "SPC", "S"],
            color_space="sRGB",
            mode="RGB",
            default_background=(0, 0, 0, 255),
            input_fallbacks=["Metallic", "Metalness"],
        ),
        "Glossiness": MapType(
            name="Glossiness",
            aliases=[
                "GlossinessMap",
                "Gloss",
                "Gls",
                "G",
            ],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
            input_fallbacks=["Roughness", "Smoothness"],
        ),
        "Smoothness": MapType(
            name="Smoothness",
            aliases=["SmoothnessMap", "Smooth"],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
            input_fallbacks=["Roughness", "Glossiness"],
        ),
        "Opacity": MapType(
            name="Opacity",
            aliases=["OpacityMap", "Transparency", "Alpha"],
            color_space="Linear",
            mode="L",
            default_background=(255, 255, 255, 255),
            input_fallbacks=["Transparency", "Alpha"],
            workflows=[WF.STD],
        ),
        "Displacement": MapType(
            name="Displacement",
            aliases=["DisplacementMap", "Disp", "DSP"],
            color_space="Linear",
            mode="L",
            default_background=(128, 128, 128, 255),
            input_fallbacks=["Height"],
        ),
        "Vector_Displacement": MapType(
            name="Vector_Displacement",
            # Its own type because the mode differs, not just the name: a VDM
            # carries an XYZ offset per texel, and classifying it as
            # `Displacement` (mode "L") flattened it to grayscale — silently
            # discarding two of the three axes.
            aliases=[
                "VectorDisplacement",
                "Vector_Disp",
                "VectorDisp",
                "VDisplacement",
                "VDisp",
                "VDM",
            ],
            color_space="Linear",
            mode="RGB",
            default_background=(128, 128, 128, 255),
            resolution_critical=True,
        ),
        "Refraction": MapType(
            name="Refraction",
            aliases=["RefractionMap", "Refr"],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
        ),
        "Reflection": MapType(
            name="Reflection",
            aliases=["ReflectionMap", "Refl"],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
        ),
        "Thickness": MapType(
            name="Thickness",
            aliases=["ThicknessMap", "Thick"],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
            scale_as_mask=True,
        ),
        # --- OpenPBR lobes ------------------------------------------------
        # One type per texturable OpenPBR input that tools export as a map.
        # Canonical names follow glTF (`Clearcoat`, `Sheen`) because those
        # types predate OpenPBR here; the OpenPBR (`Coat_*`, `Fuzz_*`) and
        # Substance / Adobe Standard Material spellings are aliases. Every
        # compound spelling must be registered WHOLE: its trailing token is an
        # ordinary map-type alias (`Roughness`, `Normal`, `Color`), so an
        # unregistered `rock_Coat_Roughness` classified as the base Roughness
        # and based to `rock_Coat` -- the set split, and the coat roughness
        # drove the material's own roughness. `LOBE_TYPE_CHANNELS` (below)
        # names the shader input each one drives.
        "Diffuse_Roughness": MapType(
            name="Diffuse_Roughness",
            # OpenPBR `base_diffuse_roughness` (Oren-Nayar); 0 = Lambertian.
            aliases=[
                "DiffuseRoughness",
                "Base_Diffuse_Roughness",
                "BaseDiffuseRoughness",
            ],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
        ),
        "Specular_Level": MapType(
            name="Specular_Level",
            # The AUTHORING convention -- Substance `specularLevel`, Blender
            # `Specular IOR Level`, Unreal `Specular`: 0.5 is the neutral 4%
            # dielectric F0. OpenPBR's `specular_weight` is neutral at 1.0, so
            # a DCC wiring this into a weight doubles it (mayatk:
            # `ShaderAttributeMap.TEXTURE_GAINS`). No `Specular_Weight` alias
            # for that reason: a file spelled after the weight claims the
            # other scale.
            aliases=[
                "SpecularLevel",
                "Specular_IOR_Level",
                "SpecularIORLevel",
            ],
            color_space="Linear",
            mode="L",
            default_background=(127, 127, 127, 255),
        ),
        "Specular_Color": MapType(
            name="Specular_Color",
            # The specular TINT of OpenPBR / Standard Surface (`specular_color`,
            # neutral white) and Substance's `specularEdgeColor`. Not the
            # spec/gloss workflow's F0 color, which is `Specular` and which
            # the metal/rough conversion consumes.
            aliases=[
                "SpecularColor",
                "Specular_Tint",
                "SpecularTint",
                "Specular_Edge_Color",
                "SpecularEdgeColor",
            ],
            color_space="sRGB",
            mode="RGB",
            default_background=(255, 255, 255, 255),
        ),
        "Anisotropy": MapType(
            name="Anisotropy",
            # OpenPBR `specular_roughness_anisotropy`; 0 = isotropic.
            aliases=[
                "AnisotropyMap",
                "Aniso",
                "Anisotropy_Level",
                "AnisotropyLevel",
                "Anisotropic",
                "Specular_Anisotropy",
                "SpecularAnisotropy",
                "Roughness_Anisotropy",
                "RoughnessAnisotropy",
            ],
            color_space="Linear",
            mode="L",
            default_background=(127, 127, 127, 255),
        ),
        "Anisotropy_Angle": MapType(
            name="Anisotropy_Angle",
            # A rotation in turns (1.0 = a full circle: Substance, Blender's
            # `Anisotropic Rotation`). OpenPBR itself orients anisotropy by a
            # tangent VECTOR and has no angle input, so a Maya openPBRSurface
            # reports this map as having no slot; it is registered so the set
            # stays whole and Blender can wire it.
            aliases=[
                "AnisotropyAngle",
                "Anisotropy_Rotation",
                "AnisotropyRotation",
                "Anisotropic_Rotation",
                "AnisotropicRotation",
                "Specular_Rotation",
                "SpecularRotation",
            ],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
        ),
        "Transmission": MapType(
            name="Transmission",
            # OpenPBR `transmission_weight` / glTF KHR_materials_transmission.
            # No `Translucency` alias: Megascans ships foliage "Translucency"
            # as an RGB backlight COLOR, which this mode would flatten.
            aliases=[
                "TransmissionMap",
                "Transmission_Weight",
                "TransmissionWeight",
                "Transmissive",
            ],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
            scale_as_mask=True,
        ),
        "Transmission_Color": MapType(
            name="Transmission_Color",
            aliases=[
                "TransmissionColor",
                "Transmission_Tint",
                "TransmissionTint",
                "TransmissiveColor",
                "Absorption_Color",
                "AbsorptionColor",
            ],
            color_space="sRGB",
            mode="RGB",
            default_background=(255, 255, 255, 255),
        ),
        "Subsurface_Scattering": MapType(
            name="Subsurface_Scattering",
            # The subsurface WEIGHT -- OpenPBR `subsurface_weight`, Substance's
            # grayscale `Scattering` channel, Principled `Subsurface Weight`
            # (which blendertk already wires it to). The color is
            # `Subsurface_Color`. Declared sRGB RGB until the color had a type
            # of its own, which sRGB-decoded every weight map read through it.
            aliases=[
                "SSS",
                "Subsurface",
                "Scattering",
                "Subsurface_Weight",
                "SubsurfaceWeight",
                "SSS_Weight",
                "SSSWeight",
                "Scattering_Weight",
                "ScatteringWeight",
            ],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
            scale_as_mask=True,
        ),
        "Subsurface_Color": MapType(
            name="Subsurface_Color",
            aliases=[
                "SubsurfaceColor",
                "SSS_Color",
                "SSSColor",
                "Scattering_Color",
                "ScatteringColor",
            ],
            color_space="sRGB",
            mode="RGB",
            default_background=(255, 255, 255, 255),
        ),
        "Subsurface_Radius": MapType(
            name="Subsurface_Radius",
            # OpenPBR `subsurface_radius`: the scalar mean free path, which is
            # Standard Surface's `subsurface_scale` and Principled's
            # `Subsurface Scale` (their per-channel `radius` is OpenPBR's
            # `subsurface_radius_scale`).
            aliases=[
                "SubsurfaceRadius",
                "SSS_Radius",
                "SSSRadius",
                "Scattering_Radius",
                "ScatteringRadius",
            ],
            color_space="Linear",
            mode="L",
            default_background=(255, 255, 255, 255),
            scale_as_mask=True,
        ),
        "Sheen": MapType(
            name="Sheen",
            # The sheen WEIGHT: OpenPBR `fuzz_weight` (OpenPBR renamed sheen to
            # fuzz), Substance `sheenOpacity`.
            aliases=[
                "SheenMap",
                "Sheen_Weight",
                "SheenWeight",
                "Sheen_Opacity",
                "SheenOpacity",
                "Fuzz",
                "Fuzz_Weight",
                "FuzzWeight",
            ],
            color_space="Linear",
            mode="L",
            default_background=(127, 127, 127, 255),
            scale_as_mask=True,
        ),
        "Sheen_Color": MapType(
            name="Sheen_Color",
            aliases=[
                "SheenColor",
                "Sheen_Tint",
                "SheenTint",
                "Fuzz_Color",
                "FuzzColor",
            ],
            color_space="sRGB",
            mode="RGB",
            default_background=(255, 255, 255, 255),
        ),
        "Sheen_Roughness": MapType(
            name="Sheen_Roughness",
            aliases=[
                "SheenRoughness",
                "Fuzz_Roughness",
                "FuzzRoughness",
            ],
            color_space="Linear",
            mode="L",
            default_background=(127, 127, 127, 255),
        ),
        "Clearcoat": MapType(
            name="Clearcoat",
            # The coat WEIGHT: OpenPBR `coat_weight`, Substance `coatOpacity`.
            aliases=[
                "ClearcoatMap",
                "Coat",
                "Clear_Coat",
                "Clear_Coat_Weight",
                "Clearcoat_Weight",
                "ClearcoatWeight",
                "Coat_Weight",
                "CoatWeight",
                "Coat_Opacity",
                "CoatOpacity",
            ],
            color_space="Linear",
            mode="L",
            default_background=(127, 127, 127, 255),
            scale_as_mask=True,
        ),
        "Clearcoat_Color": MapType(
            name="Clearcoat_Color",
            aliases=[
                "ClearcoatColor",
                "Clear_Coat_Color",
                "Clearcoat_Tint",
                "ClearcoatTint",
                "Coat_Color",
                "CoatColor",
                "Coat_Tint",
                "CoatTint",
            ],
            color_space="sRGB",
            mode="RGB",
            default_background=(255, 255, 255, 255),
        ),
        "Clearcoat_Roughness": MapType(
            name="Clearcoat_Roughness",
            aliases=[
                "ClearcoatRoughness",
                "Clear_Coat_Roughness",
                "Coat_Roughness",
                "CoatRoughness",
                "Coat_Rough",
                "CoatRough",
            ],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
        ),
        "Clearcoat_Normal": MapType(
            name="Clearcoat_Normal",
            # The coat's own tangent-space normal (OpenPBR
            # `geometry_coat_normal`). Deliberately absent from `NORMAL_TYPES`:
            # it must never be offered as the base surface's normal.
            aliases=[
                "ClearcoatNormal",
                "Clear_Coat_Normal",
                "Coat_Normal",
                "CoatNormal",
            ],
            color_space="Linear",
            mode="RGB",
            default_background=(127, 127, 255, 255),
            resolution_critical=True,
        ),
        "Thin_Film": MapType(
            name="Thin_Film",
            # The thin-film WEIGHT: OpenPBR `thin_film_weight`, glTF
            # KHR_materials_iridescence `iridescenceTexture`.
            aliases=[
                "ThinFilm",
                "Thin_Film_Weight",
                "ThinFilmWeight",
                "Iridescence",
                "IridescenceMap",
            ],
            color_space="Linear",
            mode="L",
            default_background=(0, 0, 0, 255),
            scale_as_mask=True,
        ),
        "Thin_Film_Thickness": MapType(
            name="Thin_Film_Thickness",
            # OpenPBR units: 1.0 = 1 micrometer (OpenPBR's default film is
            # 0.5). Blender's `Thin Film Thickness` takes nanometers.
            aliases=[
                "ThinFilmThickness",
                "Iridescence_Thickness",
                "IridescenceThickness",
            ],
            color_space="Linear",
            mode="L",
            default_background=(127, 127, 127, 255),
            scale_as_mask=True,
        ),
    }

    # Derived-view caches. Built lazily on first call and held until the next
    # register() call invalidates them (see _invalidate_caches).
    _sorted_candidates: Optional[list] = None
    _resolve_cache: Optional[dict] = None
    _suffix_strip_pattern: Optional[str] = None
    _map_types_cache: Optional[dict] = None
    _aliases_by_len_desc: Optional[list] = None

    def get(self, name: str) -> Optional[MapType]:
        """Get a map type by name."""
        return self._maps.get(name)

    @classmethod
    def _invalidate_caches(cls) -> None:
        """Reset every derived-view cache after the map table changes."""
        cls._sorted_candidates = None
        cls._resolve_cache = None
        cls._suffix_strip_pattern = None
        cls._precedence_rules = None
        cls._map_types_cache = None
        cls._aliases_by_len_desc = None

    def register(self, map_type: MapType, overwrite: bool = False) -> MapType:
        """Register a new map type (or replace an existing one) at runtime.

        The extension point that completes the factory's plug-in story: a
        custom :class:`MapType` registered here is picked up everywhere the
        engine consults the taxonomy — filename resolution, base-name suffix
        stripping, inventory building in ``MapFactory.prepare_maps``, and
        passthrough — so custom conversions/handlers can receive inputs the
        built-in table doesn't know about.

        Registration is process-wide (the registry is a singleton backed by
        class state) and invalidates all derived caches. Longer names/aliases
        win over shorter ones during filename resolution, exactly as with the
        built-in types.

        Idempotent under module reload: re-registering a definition equal to
        the current one is a no-op (dataclass value equality), so module-level
        ``register()`` calls survive the reload cycles DCC tooling lives by.
        A *different* definition under an existing name raises unless
        ``overwrite`` is set, so two tools can't silently fight over a name.

        Parameters:
            map_type: The map type definition to add.
            overwrite: Allow replacing an already-registered type of the same
                name with a different definition.

        Returns:
            MapType: The registered definition (for chaining).

        Raises:
            TypeError: ``map_type`` is not a :class:`MapType`.
            ValueError: A different definition is already registered under
                this name and ``overwrite`` is False.
        """
        if not isinstance(map_type, MapType):
            raise TypeError(f"Expected a MapType, got {type(map_type).__name__!r}")
        existing = self._maps.get(map_type.name)
        if existing is not None and not overwrite:
            if existing == map_type:
                return existing  # no-op: identical definition, caches stay warm
            raise ValueError(
                f"Map type {map_type.name!r} is already registered with a "
                "different definition. Pass overwrite=True to replace it."
            )
        self._maps[map_type.name] = map_type
        self._invalidate_caches()
        return map_type

    #: The targets registered beside the built-in ones
    #: (:attr:`_workflow_settings`), by name; class state, as :attr:`_maps` is.
    _targets: Dict[str, TextureTarget] = {}

    def register_target(
        self, target: TextureTarget, overwrite: bool = False
    ) -> TextureTarget:
        """Register a target of your own, offered and resolved as a built-in
        one is: a preset (:meth:`resolve_config`), an output profile
        (``OutputTemplates``) and the packings native to it
        (:meth:`shares_workflow`).

        A packing only it reads is registered first (:meth:`register`), as data
        too: its ``channels`` are all ``MapFactory`` needs to write it.
        Process-wide and idempotent, as :meth:`register` is.

        Parameters:
            target: The target.
            overwrite: Replace a registered one of its name that differs.

        Returns:
            TextureTarget: The registered target.

        Raises:
            TypeError: *target* is not a :class:`TextureTarget`.
            ValueError: It reads a map no type is registered for, its name is a
                built-in target's, or one that differs has it and *overwrite*
                is False.
        """
        if not isinstance(target, TextureTarget):
            raise TypeError(f"Expected a TextureTarget, got {type(target).__name__!r}")
        unknown = [name for name in target.maps if name not in self._maps]
        if unknown:
            raise ValueError(
                f"Target {target.name!r} reads maps no type is registered for: "
                f"{', '.join(unknown)}."
            )
        if target.name in self._workflow_settings:
            raise ValueError(f"{target.name!r} is a built-in target's name.")
        if not overwrite and self._targets.get(target.name, target) != target:
            raise ValueError(
                f"Target {target.name!r} is already registered with a different "
                "definition. Pass overwrite=True to replace it."
            )
        self._targets[target.name] = target
        return target

    def target(self, name: Optional[str]) -> Optional[TextureTarget]:
        """The registered target *name*; ``None`` for a built-in or unknown one."""
        return self._targets.get(name)

    def workflows_of(self, entry: MapType) -> List[str]:
        """Every target that reads *entry*: the built-in ones its declaration
        names (:attr:`MapType.workflows`), and each registered one naming it."""
        return [name for name in entry.workflows if name not in self._targets] + [
            target.name for target in self._targets.values() if entry.name in target.maps
        ]

    def _get_sorted_candidates(self):
        """Return the pre-computed sorted alias→map_name list."""
        if self._sorted_candidates is None:
            candidates = []
            for name, m in self._maps.items():
                candidates.append((name, name))
                for alias in m.aliases:
                    candidates.append((alias, name))
            candidates.sort(key=lambda x: len(x[0]), reverse=True)
            self.__class__._sorted_candidates = candidates
            self.__class__._resolve_cache = {}
        return self._sorted_candidates

    # The OpenPBR lobe inputs a DCC wires straight from a loose map: map type ->
    # logical channel. Logical names follow OpenPBR's parameters (`coat`,
    # `subsurfaceRadius`); the per-shader attribute is each DCC's business
    # (mayatk `ShaderAttributeMap`, blendertk's Principled table), so both wire
    # an OpenPBR set from this one vocabulary and cannot drift.
    LOBE_TYPE_CHANNELS = {
        "Diffuse_Roughness": "diffuseRoughness",
        "Specular_Level": "specularWeight",
        "Specular_Color": "specular",
        "Anisotropy": "anisotropy",
        "Transmission": "transmission",
        "Transmission_Color": "transmissionColor",
        "Subsurface_Scattering": "subsurface",
        "Subsurface_Color": "subsurfaceColor",
        "Subsurface_Radius": "subsurfaceRadius",
        "Clearcoat": "coat",
        "Clearcoat_Color": "coatColor",
        "Clearcoat_Roughness": "coatRoughness",
        "Clearcoat_Normal": "coatNormal",
        "Sheen": "sheen",
        "Sheen_Color": "sheenColor",
        "Sheen_Roughness": "sheenRoughness",
        "Thin_Film": "thinFilm",
        "Thin_Film_Thickness": "thinFilmThickness",
    }

    # A lobe parameter channel -> the WEIGHT channel that switches its lobe on.
    # Every OpenPBR lobe weight defaults to 0 (Principled's too), so a coat
    # color, roughness or normal wired onto a coat of weight 0 renders nothing
    # -- connected, correct-looking, invisible. A builder handed a lobe's
    # parameter map but no weight map opens the weight at 1.0, the way an
    # emissive map opens the emission weight. A wired weight map always wins.
    LOBE_GATES = {
        "coatColor": "coat",
        "coatRoughness": "coat",
        "coatNormal": "coat",
        "sheenColor": "sheen",
        "sheenRoughness": "sheen",
        "transmissionColor": "transmission",
        "subsurfaceColor": "subsurface",
        "subsurfaceRadius": "subsurface",
        "thinFilmThickness": "thinFilm",
    }

    # Logical PBR channel -> canonical map type. The join between "what socket a
    # shader read this texture from" (the DCCs' vocabulary) and "what kind of map
    # it is" (this registry's). Both live above pythontk and cannot import each
    # other, so the table belongs here.
    #
    # Deliberately conservative: a channel says only which INPUT consumed the
    # file, never how it is packed. An MSAO wired into a metallic slot is still an
    # MSAO, and only its FILENAME reveals that. So this is the fallback for files
    # that classify to nothing -- never a replacement for filename classification.
    #
    # The OpenPBR lobe channels come from LOBE_TYPE_CHANNELS (above) rather than
    # a second hand-kept list. The core entries win a shared channel:
    # `Specular_Color` drives the same input the `specular` channel already
    # names, and a file found there keeps its long-standing `Specular` reading.
    LOGICAL_CHANNEL_TYPES = {
        **{channel: map_type for map_type, channel in LOBE_TYPE_CHANNELS.items()},
        "baseColor": "Base_Color",
        "emission": "Emissive",
        "specular": "Specular",
        "roughness": "Roughness",
        "metallic": "Metallic",
        "opacity": "Opacity",
        "normal": "Normal",
        "ambientOcclusion": "Ambient_Occlusion",
        # Blender-side only: a Bump node and a Normal Map node feed the SAME
        # Principled input, so that producer can tell the two apart where Maya's
        # single ``normalCamera`` plug cannot. Kept in the shared vocabulary so
        # one table serves both directions.
        "bump": "Bump",
        "height": "Height",
    }

    # Every tangent-space normal map type, in the order a shader should PREFER
    # them. An explicitly tagged map outranks the ambiguous generic one: its
    # convention is known, so it can be corrected, while "Normal" can only be
    # guessed at (and flipping a guess inverts a map that may already be right).
    #
    # Lives here for the same reason LOGICAL_CHANNEL_TYPES does: mayatk and
    # blendertk both need this exact ordering and cannot import each other, so
    # two hardcoded copies would be free to drift (measured: they already had —
    # blendertk tried "Normal" FIRST, shadowing a labeled map with an unlabeled
    # one). Also the membership set for "is this a normal map type".
    NORMAL_TYPES = ("Normal_OpenGL", "Normal_DirectX", "Normal")

    # Every map type that stores tangent-space normal VECTORS: the base normal's
    # conventions plus the coat's own (OpenPBR `geometry_coat_normal`). The
    # ENCODING membership -- resampled as unit vectors, RDO-capped as a normal,
    # written to a profile's normal-map container. Never the shader's base
    # normal: that choice is NORMAL_TYPES / select_normal_type. Reading
    # NORMAL_TYPES for encoding would resize and compress a coat normal as color.
    TANGENT_NORMAL_TYPES = NORMAL_TYPES + ("Clearcoat_Normal",)

    # Handedness spellings that pair 1:1 across the two tangent-space
    # conventions, longest tag first. This is the ONLY positional relationship in
    # the taxonomy; the alias LISTS must never be read positionally against each
    # other, which is exactly what both callers of
    # :meth:`counterpart_normal_spelling` used to do — walking `index(typ)` in one
    # tuple and subscripting the other. That contract silently required the two
    # lists to stay the same length and in lockstep order, which they never were
    # (`DXN` had no counterpart and ran off the end), and which the generated
    # convention spellings broke outright (`NDX` -> `NRMGL`).
    _CONVENTION_TAG_PAIRS = (("OpenGL", "DirectX"), ("GL", "DX"), ("OGL", "DX"))

    @classmethod
    def counterpart_normal_spelling(cls, spelling: str, dst_type: str) -> str:
        """The same normal-map spelling, written for the other handedness convention.

        Swaps the trailing convention tag and keeps everything before it verbatim,
        so a converted map keeps the naming style of the file it came from
        (``rock_NormalDX`` -> ``rock_NormalGL``, ``rock_NDX`` -> ``rock_NGL``)
        instead of being renamed to the canonical spelling.

        Parameters:
            spelling: A registered name or alias of the SOURCE convention, as it
                appears in the filename. Anything that carries no recognizable
                tag (``DXN``) falls back to ``dst_type`` — always a valid,
                resolvable spelling.
            dst_type: ``"Normal_OpenGL"`` or ``"Normal_DirectX"``.

        Returns:
            str: The counterpart spelling, or ``dst_type`` when none applies.
        """
        if dst_type == "Normal_OpenGL":
            src_index, dst_index = 1, 0
        elif dst_type == "Normal_DirectX":
            src_index, dst_index = 0, 1
        else:
            return dst_type

        for pair in sorted(
            cls._CONVENTION_TAG_PAIRS, key=lambda p: len(p[src_index]), reverse=True
        ):
            src_tag = pair[src_index]
            if spelling and spelling.lower().endswith(src_tag.lower()):
                return spelling[: len(spelling) - len(src_tag)] + pair[dst_index]
        return dst_type

    @classmethod
    def select_normal_type(cls, available) -> Optional[str]:
        """The single normal map type a shader should wire, out of those present.

        `Normal`, `Normal_OpenGL` and `Normal_DirectX` are three distinct map
        types, so redundancy filtering never collapses them — a set carrying two
        drives one shader input twice and the last connection silently wins.
        Callers use this to pick exactly one.

        Parameters:
            available: Any container of map-type names (a dict keyed by type
                works — membership is all that is tested).

        Returns:
            str | None: The winning type, or None when none is present.
        """
        return next((t for t in cls.NORMAL_TYPES if t in available), None)

    @classmethod
    def alpha_is_transparency(cls, map_type: Optional[str]) -> bool:
        """Whether a map of *map_type* holds coverage in its alpha: its
        declared ``channels`` layout puts Opacity there (an
        Albedo_Transparency). The color under its holes is never seen, only
        read by a filter, so a resize fills it from the nearest visible texel
        first (``ImgUtils.resize_image(alpha_is_transparency=True)``); any
        other alpha is data (a packed smoothness, a mask) and resamples
        straight. ``False`` for a type whose layout has no alpha, or no type.
        """
        found = cls.instance().get(str(map_type)) if map_type else None
        layout = getattr(found, "channels", None) or {}
        return str(layout.get("A", "")).rstrip("?") == "Opacity"

    # Map types that are another spelling of a logical channel's map: the
    # channel, and whether the file holds its inverse (a gloss map is the
    # roughness inverted). A height map reaches a surface as its bump.
    CHANNEL_ALTERNATES = {
        "Diffuse": ("baseColor", False),
        "Normal_OpenGL": ("normal", False),
        "Normal_DirectX": ("normal", False),
        "Height": ("bump", False),
        "Glossiness": ("roughness", True),
        "Smoothness": ("roughness", True),
    }

    @classmethod
    def channel_reads(cls, map_type: Optional[str]) -> Dict[str, Dict[str, Any]]:
        """``{logical channel: how it is read}`` for a file of *map_type*: what
        a file's name says of it, in the terms a material's reading states a
        map (``UsdUVTexture``'s: ``{}`` the whole image, ``{"output": "g"}`` one
        component, with ``"scale": -1.0, "bias": 1.0`` where the file holds the
        channel's inverse).

        The join :attr:`LOGICAL_CHANNEL_TYPES` makes from a channel to its map
        type, read the other way, a packed type by its declared ``channels``
        layout. A type no reading has a channel for (a displacement), or a
        name that is no type, reads as ``{}``.
        """

        def one(name: str) -> Optional[Tuple[str, bool]]:
            """``(channel, inverted)`` of an unpacked type."""
            if name in cls.CHANNEL_ALTERNATES:
                return cls.CHANNEL_ALTERNATES[name]
            if name in cls.LOBE_TYPE_CHANNELS:
                return cls.LOBE_TYPE_CHANNELS[name], False
            for channel, held in cls.LOGICAL_CHANNEL_TYPES.items():
                if held == name:
                    return channel, False
            return None

        def read(found: Tuple[str, bool], component: str = "RGB") -> Dict[str, Any]:
            stated: Dict[str, Any] = {} if component.upper() == "RGB" else {"output": component.lower()}
            if found[1]:
                stated.update(scale=-1.0, bias=1.0)
            return stated

        if not map_type:
            return {}
        entry = cls().get(map_type)
        layout = dict(getattr(entry, "channels", None) or {})
        if not layout:
            found = one(str(map_type))
            return {found[0]: read(found)} if found else {}
        reads: Dict[str, Dict[str, Any]] = {}
        for component, carried in layout.items():
            found = one(str(carried).rstrip("?"))
            if found:
                reads[found[0]] = read(found, component)
        return reads

    @classmethod
    def resolve_type_from_channel(cls, channel: str) -> Optional[str]:
        """Canonical map type for a logical shader channel, or None if unmapped.

        Case-insensitive. Use ONLY for a file whose filename carries no map-type
        token -- see :attr:`LOGICAL_CHANNEL_TYPES` for why this must not override
        a successful filename classification.
        """
        if not channel:
            return None
        wanted = str(channel).strip().lower()
        for name, map_type in cls.LOGICAL_CHANNEL_TYPES.items():
            if name.lower() == wanted:
                return map_type
        return None

    # A trailing UDIM / UV-tile token, with its leading separator. Three forms:
    #   .1001        4-digit UDIM, restricted to the real range 1001-1999
    #                (1000 + u+1 + v*10, u 0-9). DOT-delimited only -- see below.
    #   .<UDIM>      an unexpanded placeholder -- <UDIM>, <UVTILE>, <u>_<v> --
    #                from the one token table (``TiledPath.tile_token_pattern``)
    #   .u1_v1       Mari/Mudbox explicit UV tile
    # The bare-digit form is deliberately dot-only: `_1024` / `_2048` is the
    # everyday resolution tag, and 1024 sits squarely inside the UDIM range, so
    # accepting `_####` would silently rename every `wall_Normal_1024.png`.
    # The token forms that cannot be confused with anything else (`<UDIM>`,
    # `u#_v#`) are accepted after either separator.
    _TILE_TOKEN_PATTERN = re.compile(
        r"(?:"
        r"\.1[0-9]{3}"
        r"|[._](?:" + TiledPath.tile_token_pattern() + r")"
        r"|[._]u[0-9]+_v[0-9]+"
        r")$",
        re.IGNORECASE,
    )

    @classmethod
    def split_tile_token(cls, name_only: str) -> Tuple[str, str]:
        """Split a trailing UDIM / UV-tile token off an extension-less filename.

        ``os.path.splitext`` removes only the extension, so a tiled filename
        reaches alias matching as ``rock_Normal.1001`` — ending in no map-type
        alias at all. Every consumer of the taxonomy (classification, base-name
        grouping, the factory's inventory) therefore has to strip the tile token
        first, and re-append it when naming outputs so two tiles can't collide.

        Parameters:
            name_only: A filename with its extension already removed.

        Returns:
            tuple[str, str]: ``(stem_without_token, token)``. The token keeps its
            leading separator so ``stem + token`` is the input verbatim; it is
            ``""`` when the name carries no tile token.
        """
        match = cls._TILE_TOKEN_PATTERN.search(name_only)
        if not match:
            return name_only, ""
        return name_only[: match.start()], match.group(0)

    # A trailing DUPLICATE marker, with its leading separator: the ``_1`` /
    # ``_2`` a tool appends when it will not overwrite a same-named file
    # (``MatUtils.stage_textures_relative``'s collision fallback, Substance
    # Painter re-exports, a plain file-manager copy). Bounded to 1-2 digits and
    # only ever applied as a FALLBACK (see :meth:`resolve_type_from_path`), so
    # the everyday resolution tag it resembles -- ``_1024``, ``_2048``, and the
    # ``_512`` end of it -- is out of range AND could not change a name that
    # already classifies.
    _DUPLICATE_TOKEN_PATTERN = re.compile(r"[_-](\d{1,2})$")

    # Two-digit tails that are a TECHNICAL tag rather than a copy index: bit
    # depth and the channel/format counts that land in the same position.
    # "im_Height_16" is a 16-BIT height map, not the sixteenth copy of one, and
    # collapsing it onto its 8-bit sibling would hand a network builder two
    # Height maps for one material. The resolution tags (_512, _1024, _2048)
    # need no entry -- they are already past the two-digit bound, which is why
    # the pattern stops there.
    _TECHNICAL_TAIL_VALUES = frozenset({8, 16, 24, 32, 48, 64})

    @classmethod
    def split_duplicate_token(cls, name_only: str) -> Tuple[str, str]:
        """Split a trailing duplicate marker off an extension-less filename.

        A suffix appended AFTER the map-type token hides that token from every
        consumer of the taxonomy: ``rock_Base_Color_1`` ends in ``_1``, not in
        any alias, so it classifies as nothing and is silently left unwired.
        Our own tools put such a marker on the BASE name for exactly that
        reason (``rock_1_Base_Color``); this is the safety net for the files
        that arrive from everything else.

        Parameters:
            name_only: A filename with its extension already removed.

        Consumed by :meth:`resolve_type_from_path` alone -- deliberately NOT
        by ``MapFactory.resolve_map_type(key=False)``, whose answer is spliced
        back into a filename (see the note on that parameter).

        Returns:
            tuple[str, str]: ``(stem_without_token, token)``, the token keeping
            its leading separator so ``stem + token`` is the input verbatim.
            The token is ``""`` when the name carries none.
        """
        match = cls._DUPLICATE_TOKEN_PATTERN.search(name_only)
        if not match or int(match.group(1)) in cls._TECHNICAL_TAIL_VALUES:
            return name_only, ""
        return name_only[: match.start()], match.group(0)

    @staticmethod
    def _alias_boundary(name_only: str, index: int) -> Optional[str]:
        """What kind of word boundary an alias starting at *index* sits on.

        Returns:
            str | None: ``"separator"`` for an explicit delimiter (``rock_AO``)
            or the alias standing alone (``N.png``); ``"camel"`` for a
            lowercase->uppercase step (``rockN``); ``None`` for a digit or
            uppercase predecessor, which is what a model/part number looks like
            (``Agilent_E4419B``, ``Agilent_PSG``, ``Agilent_8757D``).

        The two boundary kinds carry different evidence, and the caller demands
        different things of each. A separator is an explicit authoring decision,
        so the alias may be spelled in any case (``rock_ao``). A CamelCase step
        is inferred from case alone, so it only counts when the alias actually
        starts with a capital -- otherwise every ordinary word ending in an
        alias letter would classify (``wood_green`` -> ``n`` -> Normal).
        """
        if index <= 0:
            return "separator"
        prev = name_only[index - 1]
        if prev in MapRegistry.SEPARATORS:
            return "separator"
        return "camel" if prev.islower() else None

    def resolve_type_from_path(self, path: str) -> Optional[str]:
        """Resolve the map type key from a file path.

        Prioritizes longer matches to prevent short aliases (e.g. 'S') from
        matching longer names (e.g. 'Smoothness').

        A trailing UDIM / UV-tile token is stripped first (see
        :meth:`split_tile_token`) so a tiled map classifies exactly like its
        untiled twin; a trailing duplicate marker is retried the same way (see
        :meth:`split_duplicate_token`) when nothing matched without it.
        """
        filename = os.path.basename(path)
        name_only, _ = os.path.splitext(filename)
        name_only, _tile = self.split_tile_token(name_only)

        # Check cache first
        if self._resolve_cache is not None and name_only in self._resolve_cache:
            return self._resolve_cache[name_only]

        result = self._match_alias(name_only)

        if result is None:
            # Last resort: a duplicate marker appended after the map-type token
            # ("rock_Base_Color_1") leaves the name ending in no alias at all.
            # Retried only on a MISS, so a name that already classifies keeps
            # its answer and this can add matches but never change one. The
            # duplicate token comes off before the tile token, because the
            # marker is appended last ("rock_Normal.1001_1").
            #
            # Matched through _match_alias rather than by re-entering this
            # method: `base` is already a STEM, and splitext on a stem eats any
            # dotted tail ("rock.v2_Base_Color" -> "rock"), which silently lost
            # every dotted version / LOD name.
            base, token = self.split_duplicate_token(name_only)
            if token:
                base, _dup_tile = self.split_tile_token(base)
                if base:
                    result = self._match_alias(base)

        # Cache the result (including None for misses)
        if self._resolve_cache is not None:
            self._resolve_cache[name_only] = result
        return result

    def _match_alias(self, name_only: str) -> Optional[str]:
        """The map-type key *name_only* ends in, or None.

        The alias-matching half of :meth:`resolve_type_from_path`, split out so
        that method can retry it against a reduced stem without re-entering its
        path handling. Takes an extension-less, tile-token-less name and does no
        caching of its own -- the caller owns the cache key.
        """
        all_candidates = self._get_sorted_candidates()
        result = None

        for alias, map_name in all_candidates:
            if not name_only.lower().endswith(alias.lower()):
                continue

            suffix_start_index = len(name_only) - len(alias)
            suffix_in_name = name_only[suffix_start_index:]

            # An alias glued to the tail of a word is not a suffix -- it is a
            # coincidence of spelling. "Agilent_E4419B" -> "B" -> Bump was the
            # measured case that installed this rule, but the evidence a filename
            # offers has nothing to do with how LONG the alias is: the rule was
            # applied only to aliases of 3 characters or fewer until 2026-08-20,
            # and 524 of 570 registered aliases are longer than that, so ordinary
            # asset names classified ("char_thigh" -> Height, "wall_watercolor"
            # -> Base_Color). get_suffix_strip_pattern applies the same rule, so
            # base names and classification agree about what counts as a suffix.
            boundary = self._alias_boundary(name_only, suffix_start_index)
            if boundary is None:
                continue

            # After a separator the suffix is explicit, so honor the everyday
            # lowercase spellings ("rock_ao", "rock_nrm", the classic _d/_n/_s
            # convention). A CamelCase boundary is inferred from case alone and
            # keeps demanding the capital: without it every word ending in an
            # alias would classify ("wood_green" -> "n", "cloth_lipgloss" ->
            # "gloss"). That capital is also what keeps "mat_SpecularGloss"
            # working, which is why a bare non-alphabetic-predecessor rule is
            # NOT the alternative it looks like -- it would kill that spelling.
            if boundary == "separator" or suffix_in_name[0].isupper():
                result = map_name
                break

        return result

    def get_suffix_strip_pattern(self) -> Optional[str]:
        """Regex matching one trailing map-type suffix (any registered alias).

        Single source of truth for base-name resolution —
        ``MapFactory.get_base_texture_name`` consumes this pattern (and
        ``ImgUtils.get_base_texture_name`` is a facade over it; the two once
        carried drifted copies).

        Matching rules:
        - Delimited suffixes match case-insensitively at any length
          (``brick_ao`` → ``brick``) — an explicit boundary makes false positives
          unlikely. The delimiter set is :attr:`SEPARATORS`, the same one
          :meth:`_alias_boundary` accepts; when this branch was ``_``-only,
          ``rock-ao`` classified as Ambient_Occlusion but based to ``rock-ao``,
          and ``rock-basecolor`` based to ``rock-`` (the attached branch matched
          instead, leaving the delimiter behind), so three spellings of one
          texture set became three sets.
        - Attached suffixes require a capital first letter AND a lowercase
          character immediately before them, at EVERY alias length (``brickAO``
          and ``mat_SpecularGloss``, but not ``brickao``, not ``Agilent_E4419B``
          and not ``char_thigh``) so ordinary words and model numbers aren't
          misread as map types. That lowercase-boundary rule is the same one
          :meth:`resolve_type_from_path` applies, so base names and classification
          agree about what counts as a suffix. The rule was applied only to
          aliases of 3 characters or fewer until 2026-08-20; since 524 of the
          registered aliases are longer than that, ordinary asset names both
          classified AND lost the false suffix from their base name, splitting
          one material across two texture sets.

        Returns:
            str | None: The compiled-ready pattern, or None when no maps are
            registered.
        """
        if self._suffix_strip_pattern is None:
            all_aliases = sorted(
                {a for aliases in self.get_map_types().values() for a in aliases},
                key=len,
                reverse=True,
            )
            if not all_aliases:
                return None

            p_delimited = "|".join(re.escape(s) for s in all_aliases)
            pattern_delimited = (
                f"[{re.escape(''.join(self.SEPARATORS))}](?i:{p_delimited})$"
            )

            attached_parts = []
            for s in all_aliases:
                if s and s[0].isalpha():
                    attached_parts.append(f"{s[0].upper()}(?i:{re.escape(s[1:])})")
                else:
                    attached_parts.append(re.escape(s))

            # Require a CamelCase step down from lowercase ("rockN",
            # "mat_SpecularGloss"), matching _match_alias's boundary rule. This
            # applies at EVERY alias length: when it was short-aliases-only, a
            # long alias glued to an ordinary word was stripped as a suffix while
            # the resolver agreed it was one, so ONE material based to two stems
            # ("char_thigh.png" -> "char_t" but "char_thigh_Normal.png" ->
            # "char_thigh") and group_textures_by_set saw two texture sets.
            pattern_attached = f"(?<=[a-z])(?:{'|'.join(attached_parts)})$"

            # Delimited first: `re.sub` scans left to right, so at the delimiter
            # position this branch consumes the separator along with the suffix
            # before the attached branch can match one character later and leave
            # it stranded (`rock-basecolor` -> `rock-`).
            self.__class__._suffix_strip_pattern = (
                f"(?:{pattern_delimited}|{pattern_attached})"
            )
        return self._suffix_strip_pattern

    def split_map_suffix(self, name_only: str) -> Tuple[str, str]:
        """Split an extension-less filename into ``(base, tail)`` at its map-type suffix.

        The composition of :meth:`split_tile_token` and
        :meth:`get_suffix_strip_pattern`, in the one order that works: the tile
        token sits AFTER the map-type suffix, so it has to come off before the
        suffix is reachable at all (``rock_Normal.1001`` ends in no alias).

        *tail* is everything that identifies WHICH map a texture file is — the
        registered suffix plus any tile token — and ``base + tail`` is the input
        verbatim, so a caller that renames the base can re-attach it and keep a
        whole texture set together (``rock_Normal``, ``rock_AO`` and
        ``rock_ORM.1001`` all base to ``rock``).

        This is the composition every consumer needs; take it rather than the
        raw pattern. :meth:`get_suffix_strip_pattern` documents itself as the
        single source of truth precisely because hand-rolled copies of this
        sequence drifted once already, and each caller that re-derives it is the
        next chance to drift.

        Parameters:
            name_only: A filename with its extension already removed.

        Returns:
            tuple[str, str]: ``(base, tail)``; ``tail`` is ``""`` when the name
            carries neither a map-type suffix nor a tile token.
        """
        name, tile = self.split_tile_token(name_only)
        pattern = self.get_suffix_strip_pattern()
        match = re.search(pattern, name) if pattern else None
        cut = match.start() if match else len(name)
        return name[:cut], name[cut:] + tile

    def shares_workflow(self, name: str, other: str) -> Optional[bool]:
        """Whether two map types declare any target workflow in common.

        The registry's own answer to "is this source map the right packing for
        that target?", so a consumer never hardcodes an engine name to find
        out. Asked between two MAP TYPES rather than against a workflow
        constant because that is what a converter actually knows: a writer
        emitting an ORM can ask whether the map it was handed targets the same
        engines ORM does, without caring which of UE/glTF/Godot this particular
        run is for.

        Returns ``None`` when either map declares no workflows at all. An
        **absent** declaration is not an incompatible one -- ``MRAO`` ships with
        an empty list today, and every loose map does -- so a caller warning on
        a mismatch must test ``is False``, not falsiness, or it cries wolf on
        everything unlabeled.
        """
        entry, against = self.get(name), self.get(other)
        if entry is None or against is None:
            return None
        own, other_own = self.workflows_of(entry), self.workflows_of(against)
        if not own or not other_own:
            return None
        return bool(set(own) & set(other_own))

    def get_workflow_presets(self) -> Dict[str, Dict[str, Any]]:
        """Generate the workflow presets dictionary: the built-in targets, then
        the registered ones (:meth:`register_target`)."""
        presets = {}

        declared = dict(self._workflow_settings)
        for target in self._targets.values():
            declared[target.name] = {
                "description": target.description,
                "normal_type": target.normal_type,
            }
        for workflow_name, settings in declared.items():
            # Create preset with defaults
            preset = _WorkflowPreset(**settings)
            registered = {}  # a registered packing's own flag, no field of it

            # Enable the flag for every map this workflow uses. config_key is
            # the SSoT for the flag gating a packed map (e.g. MSAO ->
            # "mask_map"); loose maps fall back to name inference.
            for m in self._maps.values():
                if workflow_name in self.workflows_of(m):
                    key = m.config_key or m.name.lower()
                    if hasattr(preset, key):
                        setattr(preset, key, True)
                    elif hasattr(preset, f"{key}_map"):
                        setattr(preset, f"{key}_map", True)
                    elif m.is_packed:
                        registered[key] = True

            presets[workflow_name] = {**preset.to_dict(), **registered}

        return presets

    def get_map_types(self) -> Dict[str, Tuple[str, ...]]:
        """Return ``{canonical_key: (canonical, *aliases)}`` for every registered map."""
        if self._map_types_cache is None:
            self.__class__._map_types_cache = {
                name: tuple([name] + m.aliases) for name, m in self._maps.items()
            }
        return self._map_types_cache

    def get_aliases_by_len_desc(self) -> List[str]:
        """Every registered canonical name and alias, sorted longest-first.

        Cached alongside the other derived views (and invalidated with them);
        consumed by ``MapFactory.resolve_map_type(key=False)`` for verbatim
        suffix matching.
        """
        if self._aliases_by_len_desc is None:
            self.__class__._aliases_by_len_desc = sorted(
                {a for v in self.get_map_types().values() for a in v},
                key=len,
                reverse=True,
            )
        return self._aliases_by_len_desc

    def get_fallbacks(self) -> Dict[str, Tuple[str, ...]]:
        """Generate the input fallback dictionary."""
        return {
            name: tuple(m.input_fallbacks)
            for name, m in self._maps.items()
            if m.input_fallbacks
        }

    def get_output_fallbacks(self) -> Dict[str, Tuple[str, ...]]:
        """Generate the output fallback dictionary."""
        return {
            name: tuple(m.output_fallbacks)
            for name, m in self._maps.items()
            if m.output_fallbacks
        }

    def get_precedence_rules(self) -> Dict[str, List[str]]:
        """Generate the precedence rules dictionary."""
        if self._precedence_rules is None:
            # Write through the class: an instance attribute would shadow the
            # class-level cache and survive _invalidate_caches().
            self.__class__._precedence_rules = {
                name: m.replaces for name, m in self._maps.items() if m.replaces
            }
        return self._precedence_rules

    def packed_precedence(self, config: Dict[str, Any] = None) -> List[str]:
        """Packed map types ranked most- to least-wanted for ``config``'s target.

        Two packings can carry the same channels — ORM and the HDRP mask map
        both drive metallic / roughness / AO — so an inventory holding both
        wires those slots twice. :attr:`MapType.replaces` cannot express that
        conflict: it lists the LOOSE maps a packing absorbs, and no packing
        absorbs another. This is the missing ordering, and it is *total*, so
        the survivor never depends on registration order or on which rival
        happened to be judged first.

        Ranked by, in order:

        1. **Requested by name** — ``config`` sets the map's ``config_key``.
           That is the workflow speaking: the glTF 2.0 preset sets ``orm_map``
           and leaves ``mask_map`` off, so its ORM outranks an MSAO.
        2. **Requested by force** — any ``missing_map_rule`` past
           :attr:`MISSING_SKIP` (including the legacy ``force_packed_maps``).
           It means "emit a packed map even with a source channel missing", so
           it is weaker evidence than a named flag and must never let a foreign
           packing tie with the one the preset asked for.
        3. **Declared breadth** — how many workflows the packing targets. With
           nothing requested (the compositor calls with no config at all) the
           broadly-targeted packing beats the engine-specific one: ORM ships to
           UE / glTF / Godot, MSAO only to HDRP.
        4. **Registration order** — a stable last resort, so two runs over the
           same inventory can never disagree.

        Parameters:
            config: A resolved workflow config, or None for "no stated target"
                (which ranks by declared breadth alone).

        Returns:
            list[str]: Every registered packed map type, most-preferred first.
        """
        cfg = config or {}
        forced = self.resolve_missing_map_rule(cfg) != self.MISSING_SKIP

        def rank(item: Tuple[int, str]) -> Tuple[int, int, int]:
            index, name = item
            m = self._maps[name]
            if m.config_key and cfg.get(m.config_key):
                level = 2
            elif forced:
                level = 1
            else:
                level = 0
            return (-level, -len(self.workflows_of(m)), index)

        packed = [
            (i, name) for i, (name, m) in enumerate(self._maps.items()) if m.is_packed
        ]
        return [name for _, name in sorted(packed, key=rank)]

    def get_scale_as_mask_types(self) -> List[str]:
        """Get list of map types that should be scaled as masks."""
        return [name for name, m in self._maps.items() if m.scale_as_mask]

    def get_resolution_critical_types(self) -> List[str]:
        """Get list of map types whose surface detail requires full resolution."""
        return [name for name, m in self._maps.items() if m.resolution_critical]

    def is_resolution_critical(self, name: str) -> bool:
        """True when surface detail for ``name`` requires full resolution.

        Unknown names default to True (treat as critical) so callers don't
        silently downscale maps the registry doesn't recognize.
        """
        m = self._maps.get(name)
        return True if m is None else m.resolution_critical

    def is_lossy_safe(self, name: str) -> bool:
        """True when ``name`` may be written to a lossy container.

        Only *perceptual* maps qualify — those read as color through a
        display transform, where a DCT/VP8 codec's error lands where the
        human visual system is least sensitive. That is exactly
        ``color_space == "sRGB"`` and not :attr:`MapType.is_packed`:

        - **Linear maps carry geometry or coefficients, not color.** A lossy
          codec spends its bit budget on chroma it assumes is correlated;
          in a normal map the channels are an X/Y vector, so the error
          becomes visible faceting on specular highlights. Measured on a
          4K normal at WebP q95: max deviation 122/255, versus 9/255 for a
          base color at the same setting.
        - **Packed maps are three unrelated masks sharing a container.** ORM
          / MSAO / Metallic_Smoothness have no cross-channel correlation to
          exploit, so the codec's core assumption is simply false — and an
          error in the metallic channel is not "slightly wrong color", it
          is a different material.

        Unknown names default to False for the same reason
        :meth:`is_resolution_critical` defaults to True: an unrecognized map
        must not be degraded on a guess.

        Parameters:
            name: Canonical map-type key (e.g. "Base_Color", "Normal").

        Returns:
            bool: True only for unpacked sRGB maps.
        """
        m = self._maps.get(name)
        if m is None:
            return False
        return m.color_space == "sRGB" and not m.is_packed

    def estimate_gpu_bytes(
        self, width: int, height: int, name: Optional[str] = None, tiles: int = 1
    ) -> Tuple[float, float]:
        """Estimated GPU memory of a *width* x *height* map of type *name*.

        What a scene's textures cost once a game build loads them -- the
        number a texture budget is about, which neither the file size (PNG
        compression) nor the pixel count alone gives.

        The compressed figure assumes the block format a build gives the map,
        keyed off the type's own :attr:`MapType.mode` so a new map type needs
        no entry: single-channel and RGB maps take BC4 / BC1 (0.5 B/px),
        normal maps BC5 and maps with alpha BC7 / BC3 (1 B/px); an unknown
        type is assumed BC7. A packed type that keeps its packer's mode
        (``mode=None``) has alpha when its channel layout names an ``A``
        channel. An estimate for budgeting, not a promise: the
        engine picks per platform (ASTC on mobile; a KTX2 pipeline transcodes
        UASTC to whichever the GPU takes).

        Parameters:
            width: Map width in pixels.
            height: Map height in pixels.
            name: Canonical map-type key, or None when unknown.
            tiles: Tiles a UDIM / tile set holds (each the given size).

        Returns:
            tuple[float, float]: ``(block_compressed, uncompressed_rgba8)``
            bytes, both with a full mip chain (x 4/3).
        """
        texels = max(0, width) * max(0, height) * max(1, tiles) * (4.0 / 3.0)
        m = self._maps.get(name) if name else None
        if m is None or "Normal" in name:  # the NORMAL_TYPES and Bent_Normal
            bytes_per_texel = 1.0
        else:
            mode = m.mode or ("RGBA" if "A" in m.channels else "RGB")
            bytes_per_texel = 0.5 if mode in ("L", "RGB") else 1.0
        return texels * bytes_per_texel, texels * 4.0

    def get_passthrough_maps(self) -> List[str]:
        """Get list of maps that should be passed through if not consumed."""
        # Return all registered maps so anything not consumed by a handler is passed through
        return list(self._maps.keys())

    def get_map_backgrounds(self) -> Dict[str, Tuple[int, int, int, int]]:
        """Generate the map backgrounds dictionary."""
        return {
            name: m.default_background
            for name, m in self._maps.items()
            if m.default_background is not None
        }

    @classmethod
    def absent_value(cls, map_type: str) -> Optional[float]:
        """The value (0-1) a map of *map_type* that is not there stands for
        -- its :attr:`MapType.default_background`, read as the gray the
        map holds: metallic 0, roughness 1, smoothness 0, occlusion 1. What a
        packing fills its channel with, and what a reader takes for a map it
        was promised and cannot find. ``None`` for an unknown type."""
        found = cls.instance().get(str(map_type).rstrip("?"))
        if found is None or found.default_background is None:
            return None
        return found.default_background[0] / 255.0

    @classmethod
    def absent_fills(cls, layout: Mapping[str, Optional[str]]) -> Dict[str, int]:
        """``{channel: 0-255}`` -- what a packing with *layout* fills each
        channel it has no map for with: each channel's map type's
        :meth:`absent_value`, so every packing -- ORM, a Mask Map, a
        Metallic-Smoothness, any layout a tool assigns -- leaves an absent
        channel dielectric, matte, unoccluded and opaque, never a mirror or a
        metal.

        Parameters:
            layout: ``{channel: map type}`` -- ``"R"``, ``"G"``, ``"B"``,
                ``"A"`` or ``"RGB"`` (each of the three) to a type name; a
                ``None`` or ``"None"`` type, or an unknown one, fills 0 (255
                for ``"A"``: opaque).

        Returns:
            One entry per channel the layout names.
        """
        fills: Dict[str, int] = {}
        for key, map_type in layout.items():
            value = (
                cls.absent_value(map_type)
                if map_type and str(map_type) != "None"
                else None
            )
            for channel in str(key).upper():
                if value is None:
                    fills[channel] = 255 if channel == "A" else 0
                else:
                    fills[channel] = int(round(value * 255))
        return fills

    def get_map_modes(self) -> Dict[str, str]:
        """Generate the map modes dictionary."""
        return {name: m.mode for name, m in self._maps.items() if m.mode is not None}

    @classmethod
    def resolve_missing_map_rule(cls, config: Dict[str, Any] = None) -> str:
        """The 'Missing Maps' policy ``config`` asks for.

        ``missing_map_rule`` names it outright (:attr:`MISSING_SKIP` /
        :attr:`MISSING_MULTI` / :attr:`MISSING_FORCE`). The older boolean
        ``force_packed_maps`` still resolves — True is :attr:`MISSING_FORCE` —
        so configs and scripts written against it keep their behavior.

        Anything unset or unrecognized lands on :attr:`MISSING_SKIP`, the safe
        end: an incomplete set writes nothing rather than a packed map whose
        absent channels are a constant fill, indistinguishable downstream from
        a legitimately flat channel.

        Parameters:
            config: A resolved workflow config, or None.

        Returns:
            str: One of the ``MISSING_*`` rules.
        """
        cfg = config or {}
        rule = cfg.get("missing_map_rule")
        if isinstance(rule, str) and rule.lower() in cls.MISSING_MAP_MINIMUMS:
            return rule.lower()
        return cls.MISSING_FORCE if cfg.get("force_packed_maps") else cls.MISSING_SKIP

    @classmethod
    def allow_incomplete_pack(
        cls, config: Dict[str, Any], components: List[Any]
    ) -> bool:
        """Whether an incomplete packed map may still be written.

        Applied at the points where a packing has already failed to resolve a
        channel whose fill value isn't neutral, so the answer is purely the
        rule's minimum measured against what *did* resolve.

        Parameters:
            config: A resolved workflow config (see
                :meth:`resolve_missing_map_rule`).
            components: The packing's source channels — any iterable whose
                falsy entries are the ones that failed to resolve.

        Returns:
            bool: True when the rule tolerates the missing channels.
        """
        minimum = cls.MISSING_MAP_MINIMUMS[cls.resolve_missing_map_rule(config)]
        return bool(minimum) and sum(1 for c in components if c) >= minimum

    def resolve_config(
        self, config: Union[str, Dict[str, Any]] = None, **kwargs
    ) -> Dict[str, Any]:
        """Resolve configuration from presets, dicts, and kwargs.

        Args:
            config: Configuration preset name (str) or dictionary. A name no
                preset has adds nothing and is warned about.
            **kwargs: Configuration overrides.

        Returns:
            Dict[str, Any]: Fully resolved configuration dictionary.
        """
        cfg = {}
        presets = self.get_workflow_presets()

        # A preset by name, alone or inherited by a dict.
        name = config.get("preset") if isinstance(config, dict) else config
        if isinstance(name, str) and name in presets:
            cfg = presets[name].copy()
        elif name and isinstance(name, str):
            logger.warning(
                "Unknown texture preset %r: nothing of it is applied. Known presets: %s.",
                name,
                ", ".join(presets),
            )

        if isinstance(config, dict):
            # Apply overrides from dict. "preset" is consumed above — it is
            # not itself a config option and must not leak into the result.
            overrides = {
                k: v for k, v in config.items() if v is not None and k != "preset"
            }
            cfg.update(overrides)

        # Apply kwargs overrides
        overrides = {k: v for k, v in kwargs.items() if v is not None}
        cfg.update(overrides)

        # --- Standardization Logic (DRY) ---

        # Handle aliases
        if "output_type" in cfg:
            cfg["output_extension"] = cfg.pop("output_type")

        # Derive resize from max_size
        if "max_size" in cfg and "resize" not in cfg:
            cfg["resize"] = cfg["max_size"] is not None

        # Derive convert_format from output_extension
        if "output_extension" in cfg and "convert_format" not in cfg:
            cfg["convert_format"] = cfg["output_extension"] is not None

        return cfg


if __name__ == "__main__":
    registry = MapRegistry()

    print("Map Types:")
    for name, m in registry._maps.items():
        print(f"{name}: {m}")

    print("\nWorkflow Presets:")
    presets = registry.get_workflow_presets()
    for wf_name, config in presets.items():
        print(f"{wf_name}: {config}")

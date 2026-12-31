# !/usr/bin/python
# coding=utf-8
"""Maya's shaders as data: what each calls a material's channels and its values.

One table for every reader and builder: a scene open in Maya, a ``.ma`` read or written with
none, a delivery.
"""

from collections import namedtuple
from typing import Dict, Optional, Tuple

from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.engines.textures.map_registry import MapRegistry

_CORE_CHANNELS = (
    "baseColor",  # Albedo/Diffuse/Base Color
    "emission",  # Emissive/Glow
    "specular",  # Specular/F0 -- the specular color (tint) on the PBR surfaces
    "roughness",  # Roughness/Gloss/Eccentricity
    "metallic",  # Metalness/Metallic
    "opacity",  # Opacity/Transparency
    "normal",  # Normal/Bump
    "ambientOcclusion",  # Ambient Occlusion
)

#: The OpenPBR lobe channels: pythontk's ``MapRegistry.LOBE_TYPE_CHANNELS`` (the
#: vocabulary every builder of a surface wires from), less the core channel the
#: specular tint shares. Derived, not listed, so a lobe pythontk adds is a field
#: here with no edit. Only the physically-based surfaces declare them, so they
#: default to None and the classic shaders need not spell them out.
LOBE_CHANNELS = tuple(
    channel
    for channel in dict.fromkeys(MapRegistry.LOBE_TYPE_CHANNELS.values())
    if channel not in _CORE_CHANNELS
)

ShaderAttrs = namedtuple(
    "ShaderAttrs",
    [*_CORE_CHANNELS, *LOBE_CHANNELS],
    defaults=(None,) * len(LOBE_CHANNELS),
)


class MaShaders:
    """Each shader type's attribute, and the output of an image it takes, by logical channel.

    Example:
        >>> MaShaders.get_attr("standardSurface", "roughness")
        ('specularRoughness', 'outColorR')
    """

    #: One shader type's attributes by channel: what a type added to a table is stated as.
    Attrs = ShaderAttrs
    #: A shader's channels past the core ones.
    LOBE_CHANNELS = LOBE_CHANNELS
    SHADER_ATTRS: Dict[str, ShaderAttrs] = {
        # The classic shaders express the channel INVERTED, as ``transparency``
        # (0 = opaque), so they read ``outTransparency`` -- the file node's own
        # ``1 - alpha``, already a float3 to match the attribute. Declaring
        # ``outColor`` here (as this did) wired the image's RGB into
        # transparency: the alpha was ignored entirely and a white opacity map
        # made the surface fully SEE-THROUGH rather than fully opaque.
        #
        # ``incandescence`` and ``normalCamera`` are lambert's own attributes,
        # inherited by blinn, phong and phongE: each declares both (a ``None``
        # here dropped a lambert's normal map on a retype).
        "lambert": ShaderAttrs(
            baseColor=("color", "outColor"),
            emission=("incandescence", "outColor"),
            specular=None,
            roughness=None,
            metallic=None,
            opacity=("transparency", "outTransparency"),
            normal=("normalCamera", "outColor"),
            ambientOcclusion=None,
        ),
        "blinn": ShaderAttrs(
            baseColor=("color", "outColor"),
            emission=("incandescence", "outColor"),
            specular=("specularColor", "outColor"),
            roughness=("eccentricity", "outColorR"),  # expects .outColorR from file
            metallic=None,
            opacity=("transparency", "outTransparency"),
            normal=("normalCamera", "outColor"),
            ambientOcclusion=None,
        ),
        "phong": ShaderAttrs(
            baseColor=("color", "outColor"),
            emission=("incandescence", "outColor"),
            specular=("specularColor", "outColor"),
            roughness=("cosinePower", "outColorR"),
            metallic=None,
            opacity=("transparency", "outTransparency"),
            normal=("normalCamera", "outColor"),
            ambientOcclusion=None,
        ),
        # Phong E keeps its highlight in its own ``roughness`` (0..1, default
        # 0.5) -- a width, as blinn's ``eccentricity`` is, so it reads as a
        # roughness with no transform (``highlightSize`` and ``whiteness`` shape
        # the highlight; no channel holds them). Undeclared, a textured phongE
        # named no map: the materials record states the type, and a map it
        # leaves out is CLEARED from the GLB and the materials its importer writes.
        "phongE": ShaderAttrs(
            baseColor=("color", "outColor"),
            emission=("incandescence", "outColor"),
            specular=("specularColor", "outColor"),
            roughness=("roughness", "outColorR"),
            metallic=None,
            opacity=("transparency", "outTransparency"),
            normal=("normalCamera", "outColor"),
            ambientOcclusion=None,
        ),
        # The PBR trio reads its scalar maps off ``outColorR``, never the alpha:
        # a gray map carries its value in every channel, and a PACKED one keeps
        # the scalar in RGB and something else in A -- a
        # MetallicSmoothness map puts smoothness there, so ``outAlpha`` turned a
        # non-metal ~78% metal (a transferred table rendered at a third of its
        # source's brightness). R is also the channel StingrayPBS samples.
        #
        # The lobes: Standard Surface (and Arnold's, which shares its names --
        # probed on Maya 2025.3 + MtoA) carries every OpenPBR lobe but thin
        # film's weight. ``subsurfaceRadius`` is OpenPBR's SCALAR radius, which
        # is Standard Surface's ``subsurfaceScale``; its float3
        # ``subsurfaceRadius`` is OpenPBR's ``subsurfaceRadiusScale``. Thin film
        # stays undeclared: Standard Surface measures it in nanometers with no
        # weight (thickness 0 is off), so OpenPBR's default 0.5 um film -- off
        # only by its weight -- would arrive switched on.
        "aiStandardSurface": ShaderAttrs(
            baseColor=("baseColor", "outColor"),
            emission=("emissionColor", "outColor"),
            specular=("specularColor", "outColor"),
            roughness=("specularRoughness", "outColorR"),
            metallic=("metalness", "outColorR"),
            opacity=("opacity", "outAlpha"),
            normal=(
                "normalCamera",
                "outColor",
            ),  # connect to aiNormalMap.outValue, not file.outColor
            ambientOcclusion=None,
            diffuseRoughness=("diffuseRoughness", "outColorR"),
            specularWeight=("specular", "outColorR"),
            anisotropy=("specularAnisotropy", "outColorR"),
            transmission=("transmission", "outColorR"),
            transmissionColor=("transmissionColor", "outColor"),
            subsurface=("subsurface", "outColorR"),
            subsurfaceColor=("subsurfaceColor", "outColor"),
            subsurfaceRadius=("subsurfaceScale", "outColorR"),
            coat=("coat", "outColorR"),
            coatColor=("coatColor", "outColor"),
            coatRoughness=("coatRoughness", "outColorR"),
            coatNormal=("coatNormal", "outColor"),
            sheen=("sheen", "outColorR"),
            sheenColor=("sheenColor", "outColor"),
            sheenRoughness=("sheenRoughness", "outColorR"),
        ),
        "standardSurface": ShaderAttrs(
            baseColor=("baseColor", "outColor"),
            emission=("emissionColor", "outColor"),
            specular=("specularColor", "outColor"),
            roughness=("specularRoughness", "outColorR"),
            metallic=("metalness", "outColorR"),
            opacity=("opacity", "outAlpha"),
            normal=("normalCamera", "outColor"),
            ambientOcclusion=None,
            diffuseRoughness=("diffuseRoughness", "outColorR"),
            specularWeight=("specular", "outColorR"),
            anisotropy=("specularAnisotropy", "outColorR"),
            transmission=("transmission", "outColorR"),
            transmissionColor=("transmissionColor", "outColor"),
            subsurface=("subsurface", "outColorR"),
            subsurfaceColor=("subsurfaceColor", "outColor"),
            subsurfaceRadius=("subsurfaceScale", "outColorR"),
            coat=("coat", "outColorR"),
            coatColor=("coatColor", "outColor"),
            coatRoughness=("coatRoughness", "outColorR"),
            coatNormal=("coatNormal", "outColor"),
            sheen=("sheen", "outColorR"),
            sheenColor=("sheenColor", "outColor"),
            sheenRoughness=("sheenRoughness", "outColorR"),
        ),
        "StingrayPBS": ShaderAttrs(
            baseColor=("TEX_color_map", "outColor"),
            emission=("TEX_emissive_map", "outColor"),
            specular=None,
            # ``outColor`` (compound), NOT ``outColorR``: a ShaderFX ``TEX_*``
            # slot only binds a texture sampler when its COMPOUND plug is
            # driven by the file node. A scalar source can only be wired per
            # child (``TEX_metallic_mapX/Y/Z``), and VP2 then samples NOTHING
            # -- probed with ``ogsRender`` on Maya 2025: a per-child wired
            # color map renders identically to no map. Grayscale roughness /
            # metallic maps carry the value in every channel, so the compound
            # connection reads the same data (and is what GameShader and
            # an exported texture set's scenes wire). A per-child restore is the bug
            # that made transferred Stingray materials lose their metallic.
            roughness=("TEX_roughness_map", "outColor"),
            metallic=("TEX_metallic_map", "outColor"),
            # NOT "TEX_opacity_map" -- verified live against Maya 2025: neither
            # ShaderFX graph exposes that attribute. Standard_Transparent.sfx
            # carries a SCALAR "opacity" (plus the "use_opacity_map" toggle);
            # Standard.sfx has no opacity slot at all, which get_attr callers
            # handle as a missing attribute.
            opacity=("opacity", "outAlpha"),
            normal=("TEX_normal_map", "outColor"),
            ambientOcclusion=("TEX_ao_map", "outColor"),
        ),
        # Every OpenPBR lobe, named as the spec names it (probed on Maya
        # 2025.3). ``geometryOpacity`` is a scalar there, not a color.
        "openPBRSurface": ShaderAttrs(
            baseColor=("baseColor", "outColor"),
            emission=("emissionColor", "outColor"),
            specular=("specularColor", "outColor"),
            roughness=("specularRoughness", "outColorR"),
            metallic=("baseMetalness", "outColorR"),
            opacity=("geometryOpacity", "outAlpha"),
            normal=("geometryNormal", "outColor"),
            ambientOcclusion=None,
            diffuseRoughness=("baseDiffuseRoughness", "outColorR"),
            specularWeight=("specularWeight", "outColorR"),
            anisotropy=("specularRoughnessAnisotropy", "outColorR"),
            transmission=("transmissionWeight", "outColorR"),
            transmissionColor=("transmissionColor", "outColor"),
            subsurface=("subsurfaceWeight", "outColorR"),
            subsurfaceColor=("subsurfaceColor", "outColor"),
            subsurfaceRadius=("subsurfaceRadius", "outColorR"),
            coat=("coatWeight", "outColorR"),
            coatColor=("coatColor", "outColor"),
            coatRoughness=("coatRoughness", "outColorR"),
            coatNormal=("geometryCoatNormal", "outColor"),
            sheen=("fuzzWeight", "outColorR"),
            sheenColor=("fuzzColor", "outColor"),
            sheenRoughness=("fuzzRoughness", "outColorR"),
            thinFilm=("thinFilmWeight", "outColorR"),
            thinFilmThickness=("thinFilmThickness", "outColorR"),
        ),
        # Maya's unlit model: the color IS what shows, and transparency is
        # the inverted channel, as on the classic shaders. Declared so a
        # texture on it is a base color to the manifest and the materials
        # record (which states it unlit -- ``MaterialRecords``).
        "surfaceShader": ShaderAttrs(
            baseColor=("outColor", "outColor"),
            emission=None,
            specular=None,
            roughness=None,
            metallic=None,
            opacity=("outTransparency", "outTransparency"),
            normal=None,
            ambientOcclusion=None,
        ),
        # UsdPreviewSurface (mayaUsd's node, what Maya's USD import builds): a
        # metallic-roughness surface, wired as mayaUsd's import wires it
        # (probed 2026-12-09): a scalar map off one component, the opacity off
        # the alpha, the normal off the image's color (TANGENT_NORMAL_INPUTS).
        # ``specularColor`` is no tint: it is the F0 of its specular workflow
        # alone (black by default), so it is left undeclared.
        "usdPreviewSurface": ShaderAttrs(
            baseColor=("diffuseColor", "outColor"),
            emission=("emissiveColor", "outColor"),
            specular=None,
            roughness=("roughness", "outColorR"),
            metallic=("metallic", "outColorR"),
            opacity=("opacity", "outAlpha"),
            normal=("normal", "outColor"),
            ambientOcclusion=("occlusion", "outColorR"),
            coat=("clearcoat", "outColorR"),
            coatRoughness=("clearcoatRoughness", "outColorR"),
        ),
    }

    #: Maya's unlit model: what it draws is its color, whatever lights it.
    UNLIT = "surfaceShader"

    #: Channels whose input is a VECTOR (a tangent-space normal), never a
    #: value: an undriven one means the surface's own normal, and its literal
    #: (``normalCamera`` reads (1, 1, 1), ``geometryCoatNormal`` (0, 0, 0)) is
    #: no tangent-space value. See :meth:`constant_attr`.
    VECTOR_CHANNELS = ("normal", "coatNormal")

    # Fallback slots for a logical channel when the DECLARED one is absent from
    # the live node. StingrayPBS: its attributes come from the loaded ShaderFX
    # graph, so one node type has three different opacity answers --
    # `Standard_Transparent.sfx` the scalar `opacity` declared above,
    # `Standard_Masked.sfx` a float3 `TEX_mask_map` (alpha cutout), and
    # `Standard.sfx` neither. Declaring only the first silently dropped the
    # channel on every masked material.
    # ``outColor``, the COMPOUND plug: a ShaderFX sampler binds only through
    # it. The scalar ``outAlpha`` this used to declare can only land per child
    # (``TEX_mask_mapX/Y/Z``), and VP2 then reads an UNBOUND sampler -- 0 --
    # and discards every fragment. The masked graph reads the RED channel of
    # the bound texture (a grayscale opacity map carries its value there).
    # openPBRSurface: the spec's ``geometryNormal`` is what a newer Maya may
    # expose; Maya 2025's node has the classic ``normalCamera`` instead (probed
    # -- GameShader tries both), so the declaration alone dropped every normal.
    SLOT_ALTERNATES: Dict[Tuple[str, str], Tuple[Tuple[str, str], ...]] = {
        ("StingrayPBS", "opacity"): (("TEX_mask_map", "outColor"),),
        ("openPBRSurface", "normal"): (("normalCamera", "outColor"),),
    }

    #: A channel a shader samples off ANOTHER slot's image, by a selector and
    #: with no plug of its own: ``{(shader type, channel): (the selector, the
    #: value that selects it, the slot whose image is read, the output read)}``.
    #: Both ShaderFX opacity graphs read the color map's alpha while
    #: ``use_opacity_map`` is 1, and pass their own opacity slots by (above).
    #: The one statement of it: a reader's table states the channel by this
    #: row (``MatManifest.NODE_TABLE``) and :meth:`select_color_alpha` sets it.
    SELECTED_SOURCES: Dict[Tuple[str, str], Tuple[str, int, str, str]] = {
        ("StingrayPBS", "opacity"): ("use_opacity_map", 1, "TEX_color_map", "a"),
    }

    # Per shader type, the attribute holding a channel's value when no map is
    # wired, where that is NOT the slot itself. StingrayPBS keeps its uniforms
    # apart from its ``TEX_*`` samplers, and a sampler's own literal is no value
    # at all: an undriven ``TEX_color_map`` reads (0, 0, 0).
    CONSTANT_ATTRS: Dict[str, Dict[str, str]] = {
        "StingrayPBS": {
            "baseColor": "base_color",
            "emission": "emissive",
            "roughness": "roughness",
            "metallic": "metallic",
            "opacity": "opacity",
        },
    }

    # Shaders that scale emission by a SEPARATE scalar, measured on Maya
    # 2025 + MtoA -- ``{node_type: attribute}``. The scalar times its
    # :attr:`VALUE_SCALES` scale is the emission weight (OpenPBR's luminance,
    # in nits, x 0.001).
    #
    # This is an explicit table rather than a list of candidate attribute names
    # tried against every shader, which is what it replaced. Of the three names
    # guessed there, ``emissionWeight`` and ``emissive_intensity`` matched
    # nothing at all, and guessing is actively unsafe: a graph-built shader
    # (StingrayPBS attributes are graph-dependent) can expose a same-named
    # attribute with different semantics and a 0 default, which would silently
    # drop a material that had been previewing correctly.
    EMISSION_WEIGHT_ATTRS: Dict[str, str] = {
        "aiStandardSurface": "emission",
        "standardSurface": "emission",
        "openPBRSurface": "emissionLuminance",
        # Autodesk's Stingray PBS graph multiplies its emissive by this uniform
        # (default 0 -- see `open_emission_gate`). Unread, a dimmed fixture
        # shipped at full glow: moody-room ceiling panels lit WebXR at 1.0
        # where the scene asked for less (2026-10-16). A graph without the
        # uniform reads ungated, as before.
        "StingrayPBS": "emissive_intensity",
    }

    #: Shaders whose base color is scaled by a SEPARATE weight --
    #: ``{node_type: attribute}``: the diffuse albedo is weight x color.
    #: Maya's FBX exporter folds the legacy models' ``diffuse`` weight into
    #: their color and maps these not at all, so a reader of the color
    #: alone ran ``1 / weight`` too bright wherever an artist lowered it (the
    #: three default to 1.0, over a 0.8 color).
    BASE_WEIGHT_ATTRS: Dict[str, str] = {
        "aiStandardSurface": "base",
        "standardSurface": "base",
        "openPBRSurface": "baseWeight",
    }

    #: The shader types a reading states the values of, in the ``pbr``
    #: family's vocabulary (``ptk.MaterialFamilies.VALUE_CHANNELS``): the
    #: surface shaders, and a StingrayPBS by its graph's uniforms. A Lambert,
    #: a Phong or a Blinn is FBX's own model, whose values an FBX holds as
    #: they are (a file read with no FBX between states them itself:
    #: ``MaMaterials.NODE_TABLE``); the unlit model holds none of the family's.
    VALUE_TYPES = (
        "standardSurface",
        "aiStandardSurface",
        "openPBRSurface",
        "StingrayPBS",
        "usdPreviewSurface",
    )

    #: ``{shader type: {attribute: value}}`` for the values no channel's slot
    #: and no weight table holds: the indices of refraction, and a film's thickness (an
    #: OpenPBR's is in another unit, behind a weight). A
    #: UsdPreviewSurface's one ``ior`` is its specular's (its coat's is 1.5).
    INDEX_ATTRS: Dict[str, Dict[str, str]] = {
        "openPBRSurface": {"specularIOR": "specular_ior", "coatIOR": "coat_ior"},
        **{
            shader_type: {"specularIOR": "specular_ior", "coatIOR": "coat_ior", "thinFilmThickness": "thin_film_thickness", "thinFilmIOR": "thin_film_ior"}
            for shader_type in ("standardSurface", "aiStandardSurface")
        },
        "usdPreviewSurface": {"ior": "specular_ior"},
    }

    #: ``{shader type: {value: scale}}``: a value the shader keeps in another
    #: unit than the family's, by what its number is multiplied by to state
    #: it. OpenPBR's emission luminance is in nits, and Arnold renders 1000 of
    #: them as a Standard Surface's emission weight of 1 (measured 2026-12-03,
    #: mtoa 5.4.5, a white emitter baked to a texture: 0.979 at luminance 1000
    #: and at weight 1, 0.00098 at luminance 1; linear between). MaterialX's
    #: OpenPBR declares the luminance in nits, 1000 its soft maximum, and its
    #: translation to Standard Surface copies the number as it is, which
    #: Arnold does not render alike; what the artist sees is what crosses.
    VALUE_SCALES: Dict[str, Dict[str, float]] = {"openPBRSurface": {"emission_weight": 0.001}}

    @staticmethod
    def is_level(path: str) -> bool:
        """Whether the image at *path* is named as a specular level: 0.5 is the common
        reflection there, where the shader's weight has 1, so its file node doubles it."""
        from pythontk.core_utils.engines.textures.map_factory._map_factory import MapFactory

        return MapFactory.resolve_map_type(path) == "Specular_Level"

    @staticmethod
    def group_name(shader: str) -> str:
        """What Maya names the shading group it makes for the shader *shader*.

        Example:
            >>> MaShaders.group_name("brass")
            'brassSG'
        """
        return f"{shader}SG"

    #: The mark on a shader that stands for one a file states only with a plug-in's help (a
    #: StingrayPBS, Arnold's), or for one another app alone has: that one's type. In a file, and in the other app's scene
    #: (``NodeUtils.MAYA_NODE_TYPE_PROP``), it is what the material returns as.
    SOURCE = "sourceShader"

    @classmethod
    def logical_channels(cls) -> Tuple[str, ...]:
        """Returns the logical channel names as a tuple."""
        return ShaderAttrs._fields

    @classmethod
    def get_attr(cls, shader_type: str, logical: str) -> Optional[Tuple[str, str]]:
        """Return (attribute, plug) tuple for shader type and logical channel, or None."""
        attrs = cls.SHADER_ATTRS.get(shader_type)
        if attrs is None or logical not in cls.logical_channels():
            return None
        return getattr(attrs, logical)

    @classmethod
    def constant_attr(cls, shader_type: str, logical: str) -> Optional[str]:
        """The attribute holding *logical*'s value on an unmapped *shader_type*.

        :attr:`CONSTANT_ATTRS` where the type keeps it apart, else the declared
        slot. None where no attribute holds a VALUE: a ShaderFX ``TEX_*``
        sampler with no uniform (``TEX_ao_map``, ``TEX_normal_map``), and the
        :attr:`VECTOR_CHANNELS` everywhere -- an undriven normal input means the
        surface's own normal, and its literal (standardSurface's
        ``normalCamera`` is (1, 1, 1)) is not a tangent-space value.

        Parameters:
            shader_type (str): Maya node type.
            logical (str): Logical channel name.

        Returns:
            str | None: The attribute name.
        """
        if logical in cls.VECTOR_CHANNELS:
            return None
        attr = cls.CONSTANT_ATTRS.get(shader_type, {}).get(logical)
        if attr:
            return attr
        slot = cls.get_attr(shader_type, logical)
        if not slot or slot[0].startswith("TEX_"):
            return None
        return slot[0]

    @classmethod
    def value_attrs(cls, shader_type: str) -> Dict[str, str]:
        """The attribute of a *shader_type* that holds each value a hand-off
        carries: ``{attribute: value}``, the value by its name in the ``pbr``
        family (``ptk.MaterialFamilies.VALUE_CHANNELS``).

        Nothing here is named twice: a value with a channel is on that
        channel's :meth:`constant_attr`, the weights on
        :attr:`BASE_WEIGHT_ATTRS` and :attr:`EMISSION_WEIGHT_ATTRS`, and the
        indices on :attr:`INDEX_ATTRS`. Each is the number as the attribute
        holds it, which is OpenPBR's (MaterialX's own translation between
        Standard Surface and OpenPBR copies each of them across), but one a
        shader keeps in another unit, which :attr:`VALUE_SCALES` states: an
        OpenPBR surface's emission luminance (a delivery reads it through
        the same scale, :meth:`emission_weight`).

        Parameters:
            shader_type (str): Maya node type.

        Returns:
            dict: Empty for a type outside :attr:`VALUE_TYPES`.
        """
        if shader_type not in cls.VALUE_TYPES:
            return {}
        held: Dict[str, str] = {}
        for value, channel in MaterialFamilies.VALUE_CHANNELS["pbr"].items():
            attr = cls.constant_attr(shader_type, channel) if channel else None
            if attr:
                held[attr] = value
        base = cls.BASE_WEIGHT_ATTRS.get(shader_type)
        if base:
            held[base] = "base_weight"
        emission = cls.EMISSION_WEIGHT_ATTRS.get(shader_type)
        if emission:
            held[emission] = "emission_weight"
        held.update(cls.INDEX_ATTRS.get(shader_type, {}))
        return held


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

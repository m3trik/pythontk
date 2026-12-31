# !/usr/bin/python
# coding=utf-8
"""The ``materials`` record: its payload, declared once, and the one model that
states a material in it.

A deliverable states its materials as LITERAL glTF 2.0 (:class:`MaterialRecord`):
a glTF document holding only ``materials``, ``textures``, ``images`` and
``samplers``, with the ``asset`` and ``extensionsUsed`` glTF requires and the
record's ``version`` beside them. Metal and roughness are PACKED into one
image, glTF's own layout (roughness G, metal B, occlusion R when packed with
them); a UV transform rides ``KHR_texture_transform``, an unlit surface
``KHR_materials_unlit``, and emission above 1 ``KHR_materials_emissive_strength``
(``emissiveFactor`` is capped at 1). Images are named by file name (``uri``),
the files traveling with the delivery. So the Khronos glTF Validator checks
the record as it stands, any glTF reader reads it, and the GLB build copies
it (``MeshConvert.apply_glb_materials``) instead of translating it: an FBX
carries the record by name on its carrier, each material's ``name`` the FBX
material it describes, and a GLB's materials ARE its native glTF materials,
built from the same record (one layout, two containers).

Version 1 (2026-10-20) stated the same values flat, with separate metal and
roughness maps and emission above 1 in its factor, which glTF forbids; every
reader refuses it, and the cure is a re-export.

:class:`MaterialFamilies` is the model every statement comes from: plain values
in, a STATEMENT out (:meth:`MaterialFamilies.entry`: a material's glTF values
flat, its maps by path or file name), and the statements built into the
record (:meth:`MaterialFamilies.payload`), packing each material's metal and
roughness maps into one image through a packer the caller hands it -- the
producer's writes the packed image into the pack store, a delivery file the
export embeds with its other maps and never a file in a source folder
(:meth:`MaterialFamilies.pack_metallic_roughness`), the GLB build's into its
own scratch folder. The hosts' export producers read the live scene into it
(mayatk / blendertk ``MaterialRecords``), and the FBX reader reads a file
that carries no record into the same families (``MeshConvert.fbx_materials``)
-- one set of rules, so a file read back states what its producer did.

The record is a typed :class:`~pythontk.SchemaSpec`: this one definition
validates a payload (``MaterialRecord.validate(payload)``), publishes its JSON
Schema, and is what ``m3trik/scripts/sync_scene_records.py`` generates
the C# record types from. Change a field together with
:class:`MaterialFamilies` and bump ``SceneRecords.MATERIALS.version``.

Adopted, not built (CODE_STANDARD section 15): glTF 2.0's own material model
and its ratified extensions, rather than a vocabulary of ours; the packing is
``MapFactory.pack_orm_texture``. Weighed and left: keeping the flat shape (the
validator cannot read it, and every reader translated it its own way).
"""

import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
)

from pythontk.core_utils.schema_spec import SchemaSpec

_field = SchemaSpec.spec_field

#: glTF 2.0's alpha modes, the record's vocabulary for a material's opacity.
ALPHA_MODES = ("OPAQUE", "MASK", "BLEND")

#: glTF's sampler vocabulary (WebGL's enums): filters and wraps.
MAG_FILTERS = (9728, 9729)
MIN_FILTERS = (9728, 9729, 9984, 9985, 9986, 9987)
WRAP_MODES = (33071, 33648, 10497)


# ---------------------------------------------------------------- the shape
@dataclass
class MaterialTextureTransform(SchemaSpec):
    """``KHR_texture_transform``: how a map's UVs are offset and scaled, in
    glTF's UV space (origin top left)."""

    TYPED = True

    offset: Tuple[float, float] = _field(
        help="The UV offset, applied after the scale; [0, 0] is none."
    )
    scale: Tuple[float, float] = _field(help="The UV scale; [1, 1] is none.")


@dataclass
class MaterialTextureExtensions(SchemaSpec):
    """The extensions a map's binding carries."""

    TYPED = True

    KHR_texture_transform: MaterialTextureTransform = _field(
        help="The map's UV transform; absent when it has none."
    )


@dataclass
class MaterialTextureInfo(SchemaSpec):
    """A map's binding: the texture it samples, through UV set 0."""

    TYPED = True

    index: int = _field(help="The texture, by its index in 'textures'.", required=True)
    extensions: MaterialTextureExtensions = _field(
        help="KHR_texture_transform, when the map's UVs are transformed."
    )


@dataclass
class MaterialNormalTextureInfo(SchemaSpec):
    """The normal map's binding: tangent space, +Y up (glTF's convention)."""

    TYPED = True

    index: int = _field(help="The texture, by its index in 'textures'.", required=True)
    scale: float = _field(
        help="Scales the normal map's X and Y; absent (1) is the map as authored."
    )
    extensions: MaterialTextureExtensions = _field(
        help="KHR_texture_transform, when the map's UVs are transformed."
    )


@dataclass
class MaterialOcclusionTextureInfo(SchemaSpec):
    """The occlusion map's binding, read from R: it darkens only the
    environment's light. A lightmap holds its object's occlusion, so the
    producer exports a material only lightmapped objects wear without one; a
    material that lightmapped and unbaked objects share keeps it, the export
    warned with the fix: no reader rule applies."""

    TYPED = True

    index: int = _field(
        help=(
            "The texture, by its index in 'textures': the packed "
            "metallicRoughness image when occlusion is packed with them."
        ),
        required=True,
    )
    extensions: MaterialTextureExtensions = _field(
        help="KHR_texture_transform, when the map's UVs are transformed."
    )


@dataclass
class MaterialPbr(SchemaSpec):
    """glTF's metallic-roughness model: each factor linear and multiplied by
    its map."""

    TYPED = True

    baseColorFactor: Tuple[float, float, float, float] = _field(
        help="Linear RGBA, each 0-1; A is the opacity.", required=True
    )
    baseColorTexture: MaterialTextureInfo = _field(
        help="The color map (sRGB); its alpha is the opacity."
    )
    metallicFactor: float = _field(help="0 dielectric to 1 metal.", required=True)
    roughnessFactor: float = _field(help="0 mirror to 1 matte.", required=True)
    metallicRoughnessTexture: MaterialTextureInfo = _field(
        help=(
            "The packed map (linear): roughness in G, metal in B -- and the "
            "occlusion in R where the material's occlusion map is packed with "
            "them. A channel the material does not map is white, so its factor "
            "carries it."
        )
    )


@dataclass
class MaterialEmissiveStrength(SchemaSpec):
    """``KHR_materials_emissive_strength``: emission above 1."""

    TYPED = True

    emissiveStrength: float = _field(
        help="Multiplies emissiveFactor (whose peak is then 1); above 1.",
        required=True,
    )


@dataclass
class MaterialUnlit(SchemaSpec):
    """``KHR_materials_unlit``: an empty object."""

    TYPED = True


@dataclass
class MaterialExtensions(SchemaSpec):
    """The extensions a material carries."""

    TYPED = True

    KHR_materials_unlit: MaterialUnlit = _field(
        help=(
            "Shows its base color and opacity alone: no light, reflection or "
            "emission (metallic 0 and roughness 1 for a reader that lights it "
            "anyway)."
        )
    )
    KHR_materials_emissive_strength: MaterialEmissiveStrength = _field(
        help="Emission above 1, carried as the strength."
    )


@dataclass
class MaterialEntry(SchemaSpec):
    """One material, as a glTF 2.0 ``material``."""

    TYPED = True

    name: str = _field(
        help=(
            "The material's name as the file names it, namespace included "
            "('ns:name'): the join key to the imported material (the FBX "
            "material this describes; in a GLB, the material itself). A reader "
            "whose import drops the namespace matches the name after the last "
            "':'."
        ),
        required=True,
    )
    pbrMetallicRoughness: MaterialPbr = _field(
        help="Its metallic-roughness values.", required=True
    )
    normalTexture: MaterialNormalTextureInfo = _field(
        help="The tangent-space normal map (linear)."
    )
    occlusionTexture: MaterialOcclusionTextureInfo = _field(
        help="The ambient-occlusion map (linear), read from R."
    )
    emissiveTexture: MaterialTextureInfo = _field(help="The emission map (sRGB).")
    emissiveFactor: Tuple[float, float, float] = _field(
        help=(
            "Linear RGB emission, each 0-1: emission above 1 is this times "
            "KHR_materials_emissive_strength."
        ),
        required=True,
    )
    alphaMode: str = _field(
        help=(
            "OPAQUE ignores the opacity; MASK cuts at alphaCutoff; BLEND blends "
            "(sorted, no depth write)."
        ),
        required=True,
        choices=ALPHA_MODES,
    )
    alphaCutoff: float = _field(help="MASK only: the opacity below which a pixel is cut.")
    doubleSided: bool = _field(help="Both faces render.", required=True)
    extensions: MaterialExtensions = _field(
        help="KHR_materials_unlit and KHR_materials_emissive_strength, when used."
    )


@dataclass
class MaterialTexture(SchemaSpec):
    """A glTF ``texture``: an image and how it is sampled."""

    TYPED = True

    source: int = _field(help="The image, by its index in 'images'.", required=True)
    sampler: int = _field(
        help="The sampler, by its index in 'samplers'; absent: repeat, auto filtering."
    )


@dataclass
class MaterialImage(SchemaSpec):
    """A glTF ``image``, named by the file the delivery carries."""

    TYPED = True

    uri: str = _field(
        help=(
            "The image's file name (no folder): the file travels with the "
            "delivery (embedded in an FBX under this name; in a GLB, in its "
            "buffer)."
        ),
        required=True,
    )


@dataclass
class MaterialSampler(SchemaSpec):
    """A glTF ``sampler``."""

    TYPED = True

    magFilter: int = _field(help="NEAREST 9728 or LINEAR 9729.", choices=MAG_FILTERS)
    minFilter: int = _field(help="A WebGL minification filter.", choices=MIN_FILTERS)
    wrapS: int = _field(
        help="CLAMP_TO_EDGE 33071, MIRRORED_REPEAT 33648 or REPEAT 10497.",
        choices=WRAP_MODES,
    )
    wrapT: int = _field(help="As wrapS, for V.", choices=WRAP_MODES)


@dataclass
class MaterialAsset(SchemaSpec):
    """glTF's ``asset``: the version of glTF the record is."""

    TYPED = True

    version: str = _field(help="The glTF version: '2.0'.", required=True)


@dataclass
class MaterialRecord(SchemaSpec):
    """The ``materials`` record's payload: a glTF 2.0 document holding every
    material the file's meshes use, and the record's version."""

    TYPED = True

    version: int = _field(
        help=(
            "The record's schema version (SceneRecords.MATERIALS.version): 2. "
            "Not glTF's: a reader reading the record as a glTF document leaves "
            "it out. A reader refuses 1 (the flat shape); the cure is a "
            "re-export."
        ),
        required=True,
    )
    asset: MaterialAsset = _field(help="glTF's asset: version '2.0'.", required=True)
    extensionsUsed: List[str] = _field(
        help="The glTF extensions the materials and textures use; absent when none."
    )
    materials: List[MaterialEntry] = _field(
        help="Every material, in the file's order.",
        required=True,
        nested=[MaterialEntry],
        default_factory=list,
    )
    textures: List[MaterialTexture] = _field(
        help="The textures the materials sample; absent when none.",
        nested=[MaterialTexture],
    )
    images: List[MaterialImage] = _field(
        help="The images the textures read, by file name; absent when none.",
        nested=[MaterialImage],
    )
    samplers: List[MaterialSampler] = _field(
        help="The samplers the textures name; absent when every one repeats.",
        nested=[MaterialSampler],
    )


#: What a packer is handed and returns: ``(occlusion, roughness, metallic)``
#: map paths (``None`` where the material maps none), and a keyword ``name``
#: (the file name to write under, ``None`` for its own) when the record
#: already names another pack the one it would choose -> the packed image's
#: path or file name, or ``None`` when its maps are not to hand (the GLB
#: build's: a map the FBX does not carry). A pack that cannot be WRITTEN
#: raises ``OSError``: the producer's export fails, saying why.
Packer = Callable[..., Optional[str]]


# ---------------------------------------------------------------- the model
class MaterialFamilies:
    """A material, read in its shading family's own terms, as the record states it.

    The host-free model under every statement of a material (module
    docstring). A family is a shading model's vocabulary and the rules that
    turn it into glTF's: :meth:`entry` takes the family's name, the
    material's values in that vocabulary (``props``) and the images bound to
    it by logical channel (``maps``: :attr:`MAP_CHANNELS`, the slot names of
    mayatk's ``ShaderAttributeMap`` and both hosts' ``MatManifest``), and
    returns the material's STATEMENT: its glTF values flat (each map by the
    path or name it was handed, metal and roughness apart, emission whole).
    :meth:`payload` builds statements into the record. A new family is one
    :attr:`FAMILIES` row and its resolver; a new host reads into the families
    that exist.

    The vocabularies:

    - ``pbr`` -- a metallic-roughness surface in logical terms (Standard
      Surface, aiStandardSurface, openPBR, Blender's Principled):
      ``base_color``, ``base_weight``, ``metallic``, ``roughness``,
      ``emission_color``, ``emission_weight``, ``emission_driven`` (whether a
      state or a clip lights it later, so a map dark now is kept),
      ``opacity`` (its scalar part,
      or the opacity color: :meth:`opacity_scalar`), ``opacity_driven``,
      ``transmission`` (its weight: the record states none, and says so), and
      optionally ``alpha_mode`` / ``alpha_cutoff``, ``normal_scale`` and
      ``uv_offset`` / ``uv_scale`` (the maps' UV transform); and the lobes'
      values a hand-off carries and the record does not state, by OpenPBR's
      own parameter names (``specular_weight``, ``coat_roughness``, ...:
      :attr:`VALUE_CHANNELS`);
    - ``stingray_pbs`` -- a StingrayPBS by its own attribute names
      (``use_color_map``, ``base_color``, ``emissive_intensity``, the opacity
      graph's ``opacity`` or ``mask_threshold``, ``uv_offset``,
      ``uv_scale``, ...);
    - ``legacy`` -- FBX's own models by FBX's property names (``DiffuseColor``,
      ``DiffuseFactor``, ``TransparentColor``, ``TransparencyFactor``,
      ``EmissiveColor``, ``EmissiveFactor``, ``Shininess``) and
      ``ShadingModel``: how a Phong, Blinn or Lambert reaches every engine;
    - ``unlit`` -- a host's unlit model: ``color``, ``opacity``,
      ``opacity_driven``.

    A UV transform (``uv_offset`` / ``uv_scale``) is in the host's UV space,
    origin bottom left, as Maya's and Blender's are: the model turns it into
    glTF's (:meth:`gltf_transform`).
    """

    #: The image channels a reader hands :meth:`entry`, by logical name.
    MAP_CHANNELS: Tuple[str, ...] = (
        "baseColor",
        "metallic",
        "roughness",
        "ambientOcclusion",
        "normal",
        "emission",
        "opacity",
    )

    #: Family -> its resolver, ``(props, maps) -> statement``.
    FAMILIES: Dict[str, str] = {
        "pbr": "_pbr",
        "stingray_pbs": "_stingray_pbs",
        "legacy": "_legacy",
        "unlit": "_unlit",
    }

    #: Family -> the values it reads, by the names a reader hands them under
    #: (the class docstring says what each means). A StingrayPBS's are its
    #: graph's own attribute names, so a host reads exactly these off the
    #: node and the FBX carries the same as ``Maya|<name>``.
    PROPS: Dict[str, Tuple[str, ...]] = {
        "pbr": (
            "base_color",
            "base_weight",
            "metallic",
            "roughness",
            "emission_color",
            "emission_weight",
            "emission_driven",
            "opacity",
            "opacity_driven",
            "transmission",
            "alpha_mode",
            "alpha_cutoff",
            "normal_scale",
            "double_sided",
            "uv_offset",
            "uv_scale",
            "specular_weight",
            "specular_color",
            "specular_ior",
            "coat_weight",
            "coat_color",
            "coat_roughness",
            "coat_ior",
            "diffuse_roughness",
            "anisotropy",
            "sheen_weight",
            "sheen_color",
            "sheen_roughness",
            "thin_film_thickness",
            "thin_film_ior",
        ),
        "stingray_pbs": (
            "use_color_map",
            "base_color",
            "use_metallic_map",
            "metallic",
            "use_roughness_map",
            "roughness",
            "use_normal_map",
            "use_emissive_map",
            "emissive",
            "emissive_intensity",
            "use_ao_map",
            "use_opacity_map",
            "opacity",
            "mask_threshold",
            "uv_offset",
            "uv_scale",
        ),
        "legacy": (
            "ShadingModel",
            "DiffuseColor",
            "DiffuseFactor",
            "TransparentColor",
            "TransparencyFactor",
            "EmissiveColor",
            "EmissiveFactor",
            "Shininess",
        ),
        "unlit": ("color", "opacity", "opacity_driven"),
    }

    #: Family -> the values a hand-off carries (``MaterialWalk`` reads them off
    #: a shader by its host's table, and an engine sets them by the same), each
    #: by the logical channel whose map stands in for it: a value is never read
    #: from, or set on, a channel a map drives. ``None``: a weight or an index
    #: no channel of a reading holds, so it is carried beside any map.
    #:
    #: Each is in OpenPBR's unit and range, but the emission weight (below).
    #: The names the family had are kept; a lobe's are OpenPBR's own. Beside
    #: each: OpenPBR's parameter where the name differs, then the ratified
    #: glTF property that states the same, and where the two differ.
    VALUE_CHANNELS: Dict[str, Dict[str, Optional[str]]] = {
        "pbr": {
            "base_color": "baseColor",  # baseColorFactor's RGB
            "base_weight": None,  # glTF has none: its base color is the product
            "metallic": "metallic",  # base_metalness; metallicFactor
            "roughness": "roughness",  # specular_roughness; roughnessFactor
            "emission_color": "emission",  # emissiveFactor
            # What the emission color is multiplied by, 1 showing it as it
            # is: Standard Surface's emission weight, a Principled BSDF's
            # strength, KHR_materials_emissive_strength (a multiplier with no
            # unit). OpenPBR's emission_luminance is in nits, a thousand of
            # them rendering as a weight of 1: a host whose shader holds nits
            # states that scale in its table's row.
            "emission_weight": None,
            "opacity": "opacity",  # geometry_opacity; baseColorFactor's alpha
            # transmission_weight; KHR_materials_transmission.transmissionFactor
            "transmission": "transmission",
            # KHR_materials_specular.specularFactor (a texture holds it in its alpha)
            "specular_weight": "specularWeight",
            "specular_color": "specular",  # KHR_materials_specular.specularColorFactor
            "specular_ior": None,  # KHR_materials_ior.ior
            "coat_weight": "coat",  # KHR_materials_clearcoat.clearcoatFactor
            "coat_color": "coatColor",  # glTF has none: its coat has no color
            # KHR_materials_clearcoat.clearcoatRoughnessFactor
            "coat_roughness": "coatRoughness",
            "coat_ior": None,  # glTF has none: its coat's index is 1.5
            "diffuse_roughness": "diffuseRoughness",  # base_diffuse_roughness; glTF has none
            # specular_roughness_anisotropy; KHR_materials_anisotropy.anisotropyStrength
            "anisotropy": "anisotropy",
            "sheen_weight": "sheen",  # fuzz_weight; glTF's is in its color
            "sheen_color": "sheenColor",  # fuzz_color; KHR_materials_sheen.sheenColorFactor
            "sheen_roughness": "sheenRoughness",  # fuzz_roughness; sheenRoughnessFactor
            # In nanometers, 0 for no film, as Standard Surface, a Principled BSDF and
            # KHR_materials_iridescence have it: OpenPBR's is in micrometers and switched by a
            # weight, so its film is no value of the family's, nor a map's channel.
            "thin_film_thickness": None,
            "thin_film_ior": None,  # iridescenceIor
        },
    }

    #: The values a surface is plain at 0 of: each adds to what its base color shows, or
    #: changes how that spreads light. A shader with no input for one has none of it, but for
    #: what it is by its type alone (:meth:`beyond`).
    LOBES: Tuple[str, ...] = (
        "metallic", "specular_weight", "coat_weight", "transmission", "diffuse_roughness", "anisotropy", "sheen_weight", "thin_film_thickness",
    )  # fmt: skip
    #: Two values of a material within this are one: what a scene's single precision leaves.
    ALIKE = 1e-4

    @classmethod
    def beyond(cls, props: Mapping[str, Any], held: Iterable[str], alone: Optional[Mapping[str, float]] = None) -> List[str]:
        """The values of *props* (the ``pbr`` family's) a shader could not say: it has no input
        for one (*held*: the values it has inputs for), and what it draws by its type alone
        (*alone*; a lobe it says nothing of, 0; opaque; no glow) is not it. None: *props* can
        be written as that shader and read back.

        Example:
            >>> MaterialFamilies.beyond({"metallic": 1.0, "specular_weight": 0.0}, ["base_color"])
            ['metallic']
            >>> MaterialFamilies.beyond({"metallic": 1.0}, ["base_color"], {"metallic": 1.0})
            []
        """
        held, by_type = set(held), {**dict.fromkeys(cls.LOBES, 0.0), "opacity": 1.0, **(alone or {})}
        out = [value for value, plain in by_type.items() if value in props and value not in held and abs(cls.opacity_scalar(props[value], plain) - plain) > cls.ALIKE]
        if "emission_color" not in held and cls.as_float(props.get("emission_weight"), 1.0) * max(cls.as_floats(props.get("emission_color"), 3, 0.0)) > cls.ALIKE:
            out.append("emission_color")
        return out

    #: The conversion of FBX's legacy models: FBX2glTF's (Phong and Blinn
    #: metallic 0.4, roughness sqrt(2 / (2 + shininess)); every other model
    #: 0.2 and 0.8). Its constants are arbitrary but they are the look every
    #: approved WebXR deliverable was signed off through, so the record keeps
    #: them and an engine's import now shows the same; named so a change is a decision
    #: (and a record version), never a drift.
    LEGACY_POLICY = "fbx2gltf"
    LEGACY_SPECULAR_MODELS = frozenset({"phong", "blinn"})

    #: What a transmissive (glass) surface's entry says: the record carries no
    #: transmission, so every reader shows it as its opacity alone.
    TRANSMISSION_NOTE = (
        "its transmission is not stated (the record has no transmission); it "
        "reads as its opacity alone."
    )

    #: The statement fields that name a map, in the order a reader binds them.
    TEXTURE_FIELDS: Tuple[str, ...] = (
        "baseColorTexture",
        "metallicTexture",
        "roughnessTexture",
        "occlusionTexture",
        "normalTexture",
        "emissiveTexture",
    )

    #: Where a record material binds a map: ``(container, slot)``, the
    #: container ``None`` for the material itself.
    TEXTURE_SLOTS: Tuple[Tuple[Optional[str], str], ...] = (
        ("pbrMetallicRoughness", "baseColorTexture"),
        ("pbrMetallicRoughness", "metallicRoughnessTexture"),
        (None, "normalTexture"),
        (None, "occlusionTexture"),
        (None, "emissiveTexture"),
    )

    #: The glTF version the record is.
    GLTF_VERSION = "2.0"
    #: The extensions the record may use, by what states them.
    UNLIT_EXTENSION = "KHR_materials_unlit"
    STRENGTH_EXTENSION = "KHR_materials_emissive_strength"

    #: The ratified lobe extensions :meth:`gltf_props` reads a ``pbr`` value
    #: from (:attr:`VALUE_CHANNELS`): ``{extension: ((property, its texture,
    #: value, glTF's default, components), ...)}``.
    _GLTF_LOBES: Dict[str, Tuple[Tuple[str, Optional[str], str, float, int], ...]] = {
        "KHR_materials_transmission": (("transmissionFactor", "transmissionTexture", "transmission", 0.0, 1),),
        "KHR_materials_specular": (
            ("specularFactor", "specularTexture", "specular_weight", 1.0, 1),
            ("specularColorFactor", "specularColorTexture", "specular_color", 1.0, 3),
        ),
        "KHR_materials_ior": (("ior", None, "specular_ior", 1.5, 1),),
        "KHR_materials_clearcoat": (
            ("clearcoatFactor", "clearcoatTexture", "coat_weight", 0.0, 1),
            ("clearcoatRoughnessFactor", "clearcoatRoughnessTexture", "coat_roughness", 0.0, 1),
        ),
    }
    TRANSFORM_EXTENSION = "KHR_texture_transform"

    #: The packed image's name: its sources' base name and this suffix -- the
    #: registry's name for glTF's layout (``MapRegistry`` reads it as ORM).
    PACKED_SUFFIX = "_ORM"
    #: The PNG text key a packed image states the content hash of its
    #: sources under (:meth:`pack_metallic_roughness`): what a re-export
    #: compares before it reuses the pack.
    PACKED_FROM_KEY = "glTF metallicRoughness from"
    #: The pack store: the ``TempArtifacts`` prefix packed images live under,
    #: one folder per content hash, swept by age (:attr:`PACK_STORE_DAYS`).
    #: A packed image is a delivery file (CODE_STANDARD sections 10 and 13):
    #: the export embeds it, so nothing keeps it but the next export's reuse.
    PACK_STORE = "material_packs"
    PACK_STORE_DAYS = 7
    #: What a pack is made by, in its content hash: a change to the packing
    #: (its fills, its layout) is a new hash, so no stale pack is reused.
    PACK_FORMAT = "orm/1 fill=255"
    #: ``{file name, casefolded: path}`` of the packs the latest write wrote
    #: or reused in the pack store (:meth:`export_record` with a packer
    #: starts it afresh, so one scene's pack never answers for another's
    #: same-named file): how the delivery's dependency pass and the GLB
    #: build find a pack the record names by file name (:meth:`packed_file`).
    #: A memo of files on disk, never their content.
    _packed: Dict[str, str] = {}
    #: ``{file name, casefolded: path}`` of the maps the latest write's
    #: statements give by path (their ``sources``), started afresh with
    #: :attr:`_packed`; ``None`` for a name two statements give two files:
    #: how the delivery finds a map no folder it searches holds
    #: (:meth:`source_file`). A memo of files on disk, never their content.
    _sources: Dict[str, Optional[str]] = {}
    #: ``{record key: {file name, casefolded: path}}`` of the files the
    #: producers of other records have the latest write ship (:meth:`keep_file`,
    #: :meth:`ship_file`), each record's started afresh by its own producer
    #: (:meth:`drop_kept`). A memo of files on disk, never their content.
    _kept: Dict[str, Dict[str, str]] = {}

    # ------------------------------------------------------------- statement
    @classmethod
    def entry(
        cls,
        family: str,
        name: str,
        props: Optional[Mapping[str, Any]] = None,
        maps: Optional[Mapping[str, Any]] = None,
        *,
        unlit: bool = False,
        notes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """*name*'s statement, from its *family*'s values.

        Parameters:
            family: A :attr:`FAMILIES` key.
            name: The material's name as the file names it.
            props: Its values in the family's vocabulary (class docstring);
                a value the host does not carry is left out.
            maps: ``{logical channel: image}`` (:attr:`MAP_CHANNELS`) -- a
                path or a file name. The statement names each by file name,
                as the record does, and keeps a path in ``sources`` (``{file
                name: path}``), where a packer reads it.
            unlit: The scene shades it unlit whatever it wears (a projected
                shadow's plane): its base color and opacity alone.
            notes: Where a sentence about what the record cannot state goes
                (a glass's transmission); dropped when ``None``.

        The older spelling of :meth:`statement`: a reading whose every map
        drives its channel with the whole image.

        Raises:
            KeyError: *family* is not a :attr:`FAMILIES` key.
        """
        return cls.statement(
            {
                "name": name,
                "family": family,
                "props": props or {},
                "maps": [
                    {"channel": channel, "file": image}
                    for channel, image in (maps or {}).items()
                ],
                "unlit": unlit,
            },
            notes=notes,
        )

    #: The output of an image glTF itself reads a role from; a role not here
    #: glTF reads from the whole image.
    GLTF_OUTPUTS: Dict[str, str] = {
        "ambientOcclusion": "r",
        "roughness": "g",
        "metallic": "b",
        "opacity": "a",
    }

    #: The roles a delivery packs into one generated image, by the statement
    #: field each one's map is named in. The pack reads each as its reading
    #: states (:meth:`read_of`), so a map of these is stated however the graph
    #: reads it.
    PACKED_FIELDS: Dict[str, str] = {
        "ambientOcclusion": "occlusionTexture",
        "roughness": "roughnessTexture",
        "metallic": "metallicTexture",
    }

    @classmethod
    def read_of(cls, stated: Mapping[str, Any]) -> Dict[str, Any]:
        """How a reading's map reaches its channel, where that is more than
        the whole image as it is: the one component read (``output``: ``r``,
        ``g``, ``b`` or ``a``) and the ``scale`` and ``bias`` on it off 1 and
        0 (an inversion is -1 and 1). Empty for the whole image."""
        found: Dict[str, Any] = {}
        if stated.get("output") in ("r", "g", "b", "a"):
            found["output"] = stated["output"]
        scale = cls.as_float(stated.get("scale"), 1.0)
        bias = cls.as_float(stated.get("bias"), 0.0)
        if scale != 1.0:
            found["scale"] = scale
        if bias != 0.0:
            found["bias"] = bias
        return found

    #: A map read as its image is, nothing done to it (:meth:`turn_of`): no gain, no inversion.
    AS_IT_IS: Tuple[float, bool, float] = (1.0, False, 1.0)

    @classmethod
    def turn_of(cls, stated: Mapping[str, Any]) -> Tuple[float, bool, float]:
        """How nodes make the ``scale`` and ``bias`` of a reading's map: ``(a gain on the
        image, whether that is then inverted, a gain on that)``, each gain a multiply
        (none at 1) and the inversion ``1 - it``. So ``(1.0, False, 1.0)`` is the image
        as it is, ``(1.0, True, 1.0)`` its inverse, and the last number the map's gain,
        the one a scene may drive. Every scale and bias is some such chain:
        ``after * (1 - before * image)`` is a scale of ``-before * after`` with a bias
        of ``after``."""
        read = cls.read_of(stated)
        scale, bias = float(read.get("scale", 1.0)), float(read.get("bias", 0.0))
        if bias == 0.0:
            return 1.0, False, scale
        before = -scale / bias
        return (1.0 if math.isclose(before, 1.0, rel_tol=1e-9) else before), True, bias

    #: The factor glTF multiplies a channel's map by: ``{channel: (the statement's field,
    #: which of its components, the most one holds or ``None`` for no bound)}``. A map
    #: read with a gain alone is that map under its factor times the gain.
    FACTORED: Dict[str, Tuple[str, Tuple[int, ...], Optional[float]]] = {
        "baseColor": ("baseColorFactor", (0, 1, 2), 1.0),
        "emission": ("emissiveFactor", (0, 1, 2), None),
        "opacity": ("baseColorFactor", (3,), 1.0),
    }

    @classmethod
    def gltf_holds(cls, stated: Mapping[str, Any]) -> bool:
        """Whether glTF can state a reading's map as the graph has it: read
        whole, or by the output glTF itself reads that role from (occlusion R,
        roughness G, metal B, opacity A), with no bias on it and no scale but a
        gain its channel's factor takes (:attr:`FACTORED`) -- an inverted map,
        or a role read from another component, is no glTF map."""
        read, channel = cls.read_of(stated), stated.get("channel")
        if channel in cls.FACTORED and "bias" not in read:
            read.pop("scale", None)
        return not read or read == {"output": cls.GLTF_OUTPUTS.get(channel)}

    @classmethod
    def statement(
        cls, reading: Mapping[str, Any], *, notes: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """The STATEMENT of a material's *reading* (``MaterialReading``: its
        name, family, values and each image by the channel it drives).

        What a delivery states of it. A roughness, metal or occlusion map
        (:attr:`PACKED_FIELDS`) is stated however the graph reads it, with that
        read in ``reads`` (``{channel: read}``, :meth:`read_of`; absent for the
        whole image): the record packs those roles into a generated image, and
        the pack reads each as stated. Any other map is stated only where glTF
        holds it as the graph has it (:meth:`gltf_holds`), else left out and
        said in *notes*; a gain on one is its factor's (:attr:`FACTORED`), held at
        the factor's bound and said where it passes it; a tiled image is stated by one of its tiles, and that
        is said too; and a channel glTF's model has no role for
        (:attr:`MAP_CHANNELS` aside) is not stated, as it never was. What binds
        a reading to a scene (its objects, its carrier's name for it) is a
        hand-off's, and no part of a statement. *reading* is left as it was.

        Parameters:
            reading: A ``MaterialReading``'s mapping.
            notes: Where a sentence about what the record cannot state goes;
                dropped when ``None``.

        Raises:
            KeyError: Its family is not a :attr:`FAMILIES` key.
        """
        family, name = reading.get("family"), reading.get("name")
        props = reading.get("props") or {}
        unlit = bool(reading.get("unlit"))
        method = cls.FAMILIES.get(family)
        if method is None:
            raise KeyError(
                f"{family!r} is no material family (known: {', '.join(cls.FAMILIES)})."
            )
        given: Dict[str, str] = {}
        reads: Dict[str, Dict[str, Any]] = {}
        gains: Dict[str, float] = {}
        for stated in reading.get("maps") or ():
            channel, image = stated.get("channel"), stated.get("file")
            if channel not in cls.MAP_CHANNELS or not image:
                continue
            if channel in cls.PACKED_FIELDS:
                reads[channel] = cls.read_of(stated)
            elif not cls.gltf_holds(stated):
                if notes is not None:
                    notes.append(
                        f"Material {name}: its {channel} map {cls.file_name(image)} is read "
                        "in a way glTF cannot state (inverted, scaled, or from another "
                        "component of the image); it is left out."
                    )
                continue
            else:
                gains[channel] = cls.read_of(stated).get("scale", 1.0)
            given[channel] = cls._one_tile(str(image), channel, name, notes)
        files = {channel: cls.file_name(image) for channel, image in given.items()}
        found = getattr(cls, method)(props or {}, files)
        for channel, gain in gains.items():
            field, parts, most = cls.FACTORED.get(channel, (None, (), None))
            factor = list(found.get(field) or ())
            if gain == 1.0 or not factor:
                continue
            for part in parts:
                if part < len(factor):
                    factor[part] *= gain
            found[field] = factor
            passed = [factor[part] for part in parts if part < len(factor)]
            if notes is not None and (min(passed) < 0.0 or (most is not None and max(passed) > most + 1e-9)):
                notes.append(
                    f"Material {name}: its {channel} map {cls.file_name(given[channel])} is read with "
                    f"a gain of {gain:g}, past what glTF's factor holds; it is stated at the nearest."
                )
        found["name"] = name
        found["reads"] = reads
        sources = {
            cls.file_name(image): image
            for image in given.values()
            if cls.file_name(image) != image
        }
        if sources:
            found["sources"] = sources
        if unlit:
            found["unlit"] = True
        offset, scale = (props or {}).get("uv_offset"), (props or {}).get("uv_scale")
        if offset is not None or scale is not None:
            found["uvTransform"] = {
                "offset": cls.as_floats(offset, 2, 0.0),
                "scale": cls.as_floats(scale, 2, 1.0),
            }
        for sentence in found.pop("_notes", ()):
            if notes is not None:
                notes.append(f"Material {name}: {sentence}")
        return cls.finish(found)

    @classmethod
    def _one_tile(
        cls, image: str, channel: str, name: Any, notes: Optional[List[str]]
    ) -> str:
        """*image* as one file: itself, or the one tile a tile set is stated
        by (``TiledPath.representative``: its first on disk, else the first
        tile's name), said in *notes*. glTF holds one image per map."""
        from pythontk.file_utils.tiled_path import TiledPath

        one = TiledPath.representative(image)
        if not one or one == image:
            return image
        if notes is not None:
            notes.append(
                f"Material {name}: its {channel} map {cls.file_name(image)} is a tile "
                f"set; glTF holds one image per map, so its tile {cls.file_name(one)} "
                "alone is stated."
            )
        return one

    @classmethod
    def finish(cls, entry: Mapping[str, Any]) -> Dict[str, Any]:
        """*entry* (a statement) normalized: every factor present and in range
        (emission non-negative, unbounded: the record carries what is above 1
        as its strength), a map or an optional value only where it says
        something: an emission map at factor 0 only where something lights it
        later (``emissionDriven``: an indicator that starts dark). Unlit means
        metallic 0 and roughness 1 (glTF's fallback for a reader that lights it
        anyway)."""
        base = cls.as_floats(entry.get("baseColorFactor"), 4, 1.0)
        mode = (
            entry.get("alphaMode")
            if entry.get("alphaMode") in ALPHA_MODES
            else "OPAQUE"
        )
        unlit = bool(entry.get("unlit"))
        out: Dict[str, Any] = {
            "name": entry.get("name"),
            "baseColorFactor": [cls._unit(c) for c in base],
            "metallicFactor": 0.0
            if unlit
            else cls._unit(cls.as_float(entry.get("metallicFactor"), 1.0)),
            "roughnessFactor": 1.0
            if unlit
            else cls._unit(cls.as_float(entry.get("roughnessFactor"), 1.0)),
            "emissiveFactor": [
                max(0.0, c) for c in cls.as_floats(entry.get("emissiveFactor"), 3, 0.0)
            ],
            "alphaMode": mode,
        }
        for field in cls.TEXTURE_FIELDS:
            if entry.get(field):
                out[field] = str(entry[field])
        if out.get("emissiveTexture") and not any(out["emissiveFactor"]):
            if entry.get("emissionDriven"):
                out["emissionDriven"] = True
            else:
                out.pop("emissiveTexture")
        sources = entry.get("sources")
        if isinstance(sources, Mapping):
            named = {out[f] for f in cls.TEXTURE_FIELDS if out.get(f)}
            kept = {k: str(v) for k, v in sources.items() if k in named and v}
            if kept:
                out["sources"] = kept
        reads = entry.get("reads")
        if isinstance(reads, Mapping):
            stated = {
                channel: cls.read_of(read)
                for channel, read in reads.items()
                if isinstance(read, Mapping) and out.get(cls.PACKED_FIELDS.get(channel))
            }
            stated = {channel: read for channel, read in stated.items() if read}
            if stated:
                out["reads"] = stated
        scale = cls.as_float(entry.get("normalScale"), 1.0)
        if out.get("normalTexture") and scale != 1.0:
            out["normalScale"] = scale
        if mode == "MASK":
            out["alphaCutoff"] = cls._unit(cls.as_float(entry.get("alphaCutoff"), 0.5))
        if entry.get("doubleSided"):
            out["doubleSided"] = True
        if unlit:
            out["unlit"] = True
        transform = entry.get("uvTransform")
        if isinstance(transform, Mapping):
            offset = cls.as_floats(transform.get("offset"), 2, 0.0)
            scale_uv = cls.as_floats(transform.get("scale"), 2, 1.0)
            if offset != [0.0, 0.0] or scale_uv != [1.0, 1.0]:
                out["uvTransform"] = {"offset": offset, "scale": scale_uv}
        return out

    # ---------------------------------------------------------------- record
    @classmethod
    def payload(
        cls,
        entries: Iterable[Mapping[str, Any]],
        *,
        pack: Optional[Packer] = None,
        notes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """The record's payload for *entries* (statements; the first of a
        repeated name kept), version stamped: each a glTF material, its maps
        named by file name, its metal and roughness maps packed into one
        image (with its occlusion map, when it has one).

        Parameters:
            entries: Statements (:meth:`entry`).
            pack: Packs a material's ``(occlusion, roughness, metallic)``
                maps into one image and returns its path or name
                (:meth:`pack_metallic_roughness` writes it into the pack store).
                ``None`` writes nothing: the record names the image a pack
                would write (:meth:`packed_name`), for a reader asking what a
                record would hold. A pack that fails (returns ``None``)
                leaves the material its metal and roughness factors over
                their maps' absent values, said in *notes*.
            notes: Where a sentence about what the record cannot state goes.
        """
        return _Document(pack, notes).add_statements(entries).payload()

    @classmethod
    def without_baked_occlusion(
        cls,
        entries: Iterable[Mapping[str, Any]],
        baked: Iterable[str],
        unbaked: Iterable[str],
        *,
        notes: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """*entries* as a lightmapped scene states them: the occlusion map
        left out of each material only lightmapped objects wear.

        A lightmap is its object's whole diffuse light, its occlusion
        included (``SceneRecords.LIGHTMAPS``), so the material's own
        occlusion map would darken a lightmapped object twice. A material
        that lightmapped and unbaked objects share keeps it -- the unbaked
        ones need it -- and is said once in *notes*, with the fix: give the
        lightmapped objects their own material. The rule
        :meth:`export_record` applies before :meth:`payload`; a reader has
        no rule of its own for it.

        Parameters:
            entries: Statements (:meth:`entry`).
            baked: The names of the materials lightmapped objects wear.
            unbaked: The names of the materials the write's other objects wear.
            notes: Where the sentence about a shared material goes.

        Returns:
            The statements, each a copy; *entries* are left as they were.
        """
        baked, unbaked = set(baked), set(unbaked)
        out: List[Dict[str, Any]] = []
        for statement in entries:
            statement = dict(statement)
            name = statement.get("name")
            occlusion = statement.get("occlusionTexture")
            if occlusion and name in baked:
                if name not in unbaked:
                    del statement["occlusionTexture"]
                elif notes is not None:
                    notes.append(
                        f"Material {name}: lightmapped and unbaked objects both "
                        f"wear it, so it keeps its occlusion map "
                        f"{cls.file_name(occlusion)}, which darkens the "
                        "lightmapped ones twice (their lightmap holds their "
                        "occlusion); give the lightmapped objects their own "
                        "material."
                    )
            out.append(statement)
        return out

    @classmethod
    def export_record(
        cls,
        ctx: Any,
        entries: Iterable[Mapping[str, Any]],
        worn: Callable[[], Iterable[Tuple[Iterable[Sequence[str]], Iterable[str]]]],
        *,
        store: Any = None,
        pack: Optional[Packer] = None,
        notes: Optional[List[str]] = None,
    ) -> Optional[Any]:
        """The ``materials`` record a write ships, from what its host read:
        the producer both hosts' ``MaterialRecords.export_record`` are, each
        gathering only what needs its host.

        The occlusion rule (:meth:`without_baked_occlusion`) is decided
        against the ``lightmaps`` record THIS write ships, never the baker's
        markers: the one its assembly produced first (the materials record
        is declared ``after`` it) or, shipped as stored (a hand-off), the
        stored copy -- narrowed to the nodes the write ships, and none the
        write withholds (``ExportContext.record``) -- so a refused or absent
        record leaves every material its occlusion. A mesh SHAPE is
        lightmapped when a transform it is instanced under is one of that
        record's objects (by ``hierarchy``, else by name), and the materials
        it wears, per-face assignment included, with it. Then the record is
        built (:meth:`payload`) and every sentence said on *ctx*.

        Parameters:
            ctx: The write's ``ExportContext``.
            entries: The statements of the materials the write ships
                (:meth:`entry`).
            worn: Called only when a lightmaps record ships and some material
                carries an occlusion map: per mesh shape the write ships, the
                hierarchies of the transforms it is instanced under (each its
                path of names from the scene root, as a ``lightmaps`` entry's
                ``hierarchy`` states one) and the names of the materials it
                wears.
            store: The scene's store, read for a lightmaps record the
                assembly did not produce.
            pack: As :meth:`payload` takes it: the hosts' producers pass
                :meth:`pack_metallic_roughness`.
            notes: The host's sentences so far, said on *ctx* with the rest.

        Returns:
            The ``materials`` ``Record``, or ``None`` when nothing is stated.
        """
        from pythontk.core_utils.engines.scene_export.scene_records import (
            Record,
            SceneRecords,
        )

        notes = list(notes or [])
        entries = list(entries)
        if pack is not None:
            # A write's packs and maps are its own: the memos the delivery
            # reads a record's packed image and a map's path off
            # (:meth:`packed_file`, :meth:`source_file`) start afresh, so
            # another scene's same-named file, from an earlier write of this
            # session, never rides into this one.
            cls._packed.clear()
            cls._sources.clear()
            cls._sources.update(cls.source_paths(entries))
        baked, unbaked = cls._lightmapped(ctx, entries, worn, store)
        if baked:
            entries = cls.without_baked_occlusion(entries, baked, unbaked, notes=notes)
        payload = cls.payload(entries, pack=pack, notes=notes) if entries else None
        for note in dict.fromkeys(notes):
            ctx.note(note)
        return Record(SceneRecords.MATERIALS, payload) if payload else None

    @classmethod
    def _lightmapped(
        cls, ctx: Any, entries: List[Mapping[str, Any]], worn: Callable, store: Any
    ) -> Tuple[set, set]:
        """``(baked, unbaked)``: the names of the materials the write's
        lightmapped shapes wear and of those the rest wear
        (:meth:`export_record`); both empty when no lightmaps record ships or
        no material carries an occlusion map, *worn* then never asked."""
        from pythontk.core_utils.engines.scene_export.scene_records import (
            SceneRecords,
        )

        if not any(entry.get("occlusionTexture") for entry in entries):
            return set(), set()
        spec = SceneRecords.LIGHTMAPS
        shipped = ctx.narrowed(spec, ctx.record(spec, store=store))
        if not spec.is_current(shipped):
            return set(), set()
        paths, names = set(), set()
        for obj in shipped.get("objects") or ():
            path = tuple(obj.get("hierarchy") or ())
            if path:
                paths.add(path)
            elif obj.get("name"):
                names.add(obj["name"])
        baked: set = set()
        unbaked: set = set()
        for transforms, materials in worn():
            lit = any(
                tuple(path) in paths or (path and path[-1] in names)
                for path in transforms
            )
            (baked if lit else unbaked).update(materials)
        return baked, unbaked

    @classmethod
    def overlay(
        cls,
        record: Optional[Mapping[str, Any]],
        entries: Iterable[Mapping[str, Any]],
        *,
        pack: Optional[Packer] = None,
        notes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """*entries*' record, each material *record* names taken from it
        instead (copied whole, its maps with it): the file's own materials
        under what its carried record states. *record* must be one a reader
        reads (``SceneRecords.problems`` empty); ``None`` states nothing.
        :meth:`payload`'s *pack* and *notes* build the rest."""
        named = cls.materials_by_name(record)
        document = _Document(pack, notes)
        seen = set()
        for statement in entries:
            name = statement.get("name") if isinstance(statement, Mapping) else None
            if not name or name in seen:
                continue
            seen.add(name)
            if name in named:
                document.add_material(named[name], record)
            else:
                document.add_statement(statement)
        return document.payload()

    @classmethod
    def from_gltf(
        cls,
        gltf: Mapping[str, Any],
        names: Optional[Mapping[int, str]] = None,
        images: Optional[Mapping[int, str]] = None,
    ) -> Dict[str, Any]:
        """The record a glTF document's materials state.

        glTF leaves a default unsaid; a record states every value its readers
        require (:class:`MaterialEntry`), so each material is written out with
        glTF 2.0's defaults -- base color white, metal and roughness 1, no
        emission, ``OPAQUE``, single sided, a ``MASK``'s cutoff 0.5 -- its
        textures and samplers with it, each image by a file name. A texture
        whose image has no file name is left out. *gltf* is left as it was.

        Parameters:
            gltf: A glTF 2.0 document (a GLB's JSON, ``UsdMaterials.read``'s).
            names: ``{material index: name}``: state these materials alone,
                under these names (a converter's own names for them); every
                named material under its own name when ``None``.
            images: ``{image index: file name}`` the delivery carries each
                image as; an image it does not name takes its ``uri``'s file
                name, else its ``name``.

        Returns:
            The record's payload, version stamped (as :meth:`payload`'s).
        """
        import copy

        stated_images = []
        for index, image in enumerate(gltf.get("images") or []):
            image = image if isinstance(image, Mapping) else {}
            uri = str(image.get("uri") or "")
            own = cls.file_name(uri) if uri and not uri.startswith("data:") else str(image.get("name") or "")
            stated_images.append({"uri": (images or {}).get(index) or own})
        textures = []
        for texture in gltf.get("textures") or []:
            texture = dict(texture) if isinstance(texture, Mapping) else {}
            carried = texture.pop("extensions", None) or {}
            if "source" not in texture:  # a KTX2 / WebP source, carried decoded
                for extension in carried.values():
                    if isinstance(extension, Mapping) and "source" in extension:
                        texture["source"] = extension["source"]
                        break
            textures.append(texture)
        like = {"textures": textures, "images": stated_images, "samplers": gltf.get("samplers") or []}
        materials = gltf.get("materials") or []
        if names is None:
            names = {i: m.get("name") for i, m in enumerate(materials) if isinstance(m, Mapping)}
        document = _Document(None, None)
        for index, name in names.items():
            if not name or not 0 <= index < len(materials):
                continue
            material = copy.deepcopy(dict(materials[index]))
            material["name"] = str(name)
            pbr = material.setdefault("pbrMetallicRoughness", {})
            pbr["baseColorFactor"] = cls.as_floats(pbr.get("baseColorFactor"), 4, 1.0)
            pbr["metallicFactor"] = cls.as_float(pbr.get("metallicFactor"), 1.0)
            pbr["roughnessFactor"] = cls.as_float(pbr.get("roughnessFactor"), 1.0)
            material["emissiveFactor"] = cls.as_floats(material.get("emissiveFactor"), 3, 0.0)
            material["alphaMode"] = material.get("alphaMode") or "OPAQUE"
            if material["alphaMode"] == "MASK":
                material["alphaCutoff"] = cls.as_float(material.get("alphaCutoff"), 0.5)
            else:
                material.pop("alphaCutoff", None)
            material["doubleSided"] = bool(material.get("doubleSided"))
            document.add_material(material, like)
        return document.payload()

    @classmethod
    def gltf_props(
        cls, material: Mapping[str, Any], notes: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """A glTF material's factors as the ``pbr`` family's values (a
        reading's ``props``, :attr:`VALUE_CHANNELS`): the other way of what
        :meth:`statement` states of them, with glTF 2.0's defaults for what
        the material leaves unsaid.

        A factor with no texture is the value. A factor over its texture is
        the weight beside the map where the family holds one, by its peak
        (a statement writes the base weight over a color map, and the emission
        weight over a glow map, as a gray factor): never a value in the map's
        place. The emissive strength multiplies either. An opacity is the
        base color's alpha where the material blends and no texture gives it
        (a cutout's is its map's; an opaque material's alpha is ignored, as
        glTF says). The ratified lobe extensions the family holds a value of
        are read as the core is (:attr:`_GLTF_LOBES`); any other extension of
        the material (unlit, the archived specular-glossiness, sheen) is said,
        not carried.

        Parameters:
            material: One of a glTF 2.0 document's ``materials``.
            notes: Where a sentence goes, led by its channel or extension, for
                what no value holds: a factor over its texture (a tint, a
                metal, roughness or alpha factor other than 1), a texture's
                tiling (no map of the record states one), a lobe's texture (no
                reader carries one), an extension; dropped when ``None``.
        """
        pbr = material.get("pbrMetallicRoughness") or {}
        base = cls.as_floats(pbr.get("baseColorFactor"), 4, 1.0)
        glow = cls.as_floats(material.get("emissiveFactor"), 3, 0.0)
        blends = material.get("alphaMode") == "BLEND"
        strength = cls.as_float(
            ((material.get("extensions") or {}).get(cls.STRENGTH_EXTENSION) or {}).get("emissiveStrength"), 1.0
        )
        held: Dict[str, Any] = {}

        def unsaid(channel: str, factor: Any) -> None:
            if notes is not None:
                notes.append(f"{channel}: its factor over its texture is not carried ({factor})")

        def weight(channel: str, color: List[float]) -> float:
            """*color*'s peak, as the weight beside a map; a tint is unsaid."""
            if max(color) - min(color) > 1e-6:
                unsaid(channel, color)
            return max(color)

        if pbr.get("baseColorTexture"):
            held["base_weight"] = weight("baseColor", base[:3])
            if material.get("alphaMode", "OPAQUE") != "OPAQUE" and abs(base[3] - 1.0) > 1e-6:
                unsaid("opacity", base[3])
        else:
            held["base_color"] = base[:3]
            if blends:
                held["opacity"] = base[3]
        for value, field in (("metallic", "metallicFactor"), ("roughness", "roughnessFactor")):
            factor = cls.as_float(pbr.get(field), 1.0)
            if not pbr.get("metallicRoughnessTexture"):
                held[value] = factor
            elif abs(factor - 1.0) > 1e-6:
                unsaid(value, factor)
        for container, slot in cls.TEXTURE_SLOTS:
            texture = (pbr if container else material).get(slot) or {}
            stated = (texture.get("extensions") or {}).get("KHR_texture_transform")
            if notes is None or not isinstance(stated, Mapping):
                continue
            offset, scale = stated.get("offset") or [0, 0], stated.get("scale") or [1, 1]
            turn = stated.get("rotation") or 0
            if list(offset) != [0, 0] or list(scale) != [1, 1] or turn:
                notes.append(
                    f"{slot[: -len('Texture')]}: its texture's tiling is not carried "
                    f"(offset {list(offset)}, scale {list(scale)}, rotation {turn})"
                )
        if material.get("emissiveTexture"):
            held["emission_weight"] = strength * weight("emission", glow)
        else:
            held.update(emission_color=glow, emission_weight=strength)
        for name, extension in (material.get("extensions") or {}).items():
            if name not in cls._GLTF_LOBES:
                if name != cls.STRENGTH_EXTENSION and notes is not None:
                    notes.append(f"{name}: not carried")
                continue
            extension = extension if isinstance(extension, Mapping) else {}
            for field, texture, value, default, size in cls._GLTF_LOBES[name]:
                stated = extension.get(field)
                factor = cls.as_floats(stated, size, default) if size > 1 else cls.as_float(stated, default)
                if not (texture and extension.get(texture)):
                    held[value] = factor
                elif notes is not None:  # no reader carries a lobe's map
                    off = any(abs(f - 1.0) > 1e-6 for f in (factor if size > 1 else [factor]))
                    notes.append(
                        f"{cls.VALUE_CHANNELS['pbr'][value] or value}: its texture is not carried"
                        + (f", nor its factor over it ({factor})" if off else "")
                    )
        return held

    @classmethod
    def materials_by_name(
        cls, record: Optional[Mapping[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """``{name: material}`` of a record; the first of a repeated name."""
        found: Dict[str, Dict[str, Any]] = {}
        for material in (record or {}).get("materials") or ():
            if isinstance(material, Mapping) and material.get("name"):
                found.setdefault(str(material["name"]), dict(material))
        return found

    @classmethod
    def texture_files(cls, record: Optional[Mapping[str, Any]]) -> List[str]:
        """The file names *record*'s images name, each once, in record order."""
        names: List[str] = []
        for image in (record or {}).get("images") or ():
            uri = image.get("uri") if isinstance(image, Mapping) else None
            if isinstance(uri, str) and uri and uri not in names:
                names.append(uri)
        return names

    @classmethod
    def source_files(cls, entries: Iterable[Mapping[str, Any]]) -> List[str]:
        """The file names the maps of *entries* (statements) are, each once,
        in statement order: the scene's own maps, before a record packs any
        -- what a check of the authored maps reads (a template's mask
        packing), where :meth:`texture_files` of the record names the packed
        image glTF's layout makes of them."""
        names: List[str] = []
        for statement in entries:
            if not isinstance(statement, Mapping):
                continue
            for field in cls.TEXTURE_FIELDS:
                value = statement.get(field)
                name = cls.file_name(value) if value else None
                if name and name not in names:
                    names.append(name)
        return names

    @classmethod
    def locate(
        cls, names: Iterable[str], search_dirs: Iterable[str] = (), walk_root: str = ""
    ) -> Tuple[Dict[str, str], List[str], Dict[str, int]]:
        """Where the files a record names (by FILE NAME) are now: each a pack
        the latest write made (:meth:`packed_file`, fresher than any same-named
        file a folder holds), else the first of *search_dirs* holding it, else
        the one file of that name under *walk_root* (never a guess between
        same-named copies), else the path the latest write's statements give
        it (:meth:`source_file`: a map the scene keeps outside every folder
        searched; last, so it never displaces a file found today). The rule
        every delivery that references or embeds a record's maps resolves
        them by (``FbxMedia.embed_dependencies``, the GLB build's materials,
        a USD write's materials).

        Returns:
            ``({name: path}, [names found nowhere], {name: copies found under
            walk_root, where more than one and no statement gives its path})``.
        """
        from pythontk.file_utils.file_dependencies import FileDependencies

        dirs = [d for d in search_dirs if d]
        found: Dict[str, str] = {}
        missing: List[str] = []
        for name in names:
            path = cls.packed_file(name) or next(
                (p for d in dirs for p in [os.path.join(d, name)] if os.path.isfile(p)),
                None,
            )
            if path is None:
                missing.append(name)
            else:
                found[name] = path
        twins: Dict[str, int] = {}
        if missing and walk_root and os.path.isdir(walk_root):
            hits: Dict[str, List[str]] = {}
            for hit in FileDependencies.find_files(missing, walk_root):
                hits.setdefault(os.path.basename(hit).casefold(), []).append(hit)
            for name in list(missing):
                paths = hits.get(name.casefold()) or []
                if len(paths) == 1:
                    missing.remove(name)
                    found[name] = paths[0]
                elif paths:
                    twins[name] = len(paths)
        for name in list(missing):
            path = cls.source_file(name)
            if path:
                missing.remove(name)
                twins.pop(name, None)
                found[name] = path
        return found, missing, twins

    @classmethod
    def material_files(
        cls, record: Optional[Mapping[str, Any]], material: Mapping[str, Any]
    ) -> Dict[str, str]:
        """``{slot: file name}`` of the maps *material* (one of *record*'s)
        binds, by its glTF slot names (:attr:`TEXTURE_SLOTS`)."""
        return {
            slot: name
            for _holder, slot, name, _sampler in cls.bindings(record, material)
            if name
        }

    @classmethod
    def bindings(
        cls, record: Optional[Mapping[str, Any]], material: Mapping[str, Any]
    ) -> Iterator[Tuple[Any, str, Optional[str], Optional[Dict[str, Any]]]]:
        """Each map *material* (one of *record*'s) binds, in
        :attr:`TEXTURE_SLOTS` order: ``(holder, slot, file name, sampler)`` --
        the mapping holding the slot's texture info (the material, or its
        ``pbrMetallicRoughness``; the caller's own object, so it may rebind
        or drop the slot), the slot, the file name its texture reads
        (``None`` where *record* holds no such texture or image) and a copy
        of the sampler that texture names (``None``: glTF's default). The one
        walk of a record material's maps."""
        textures = (record or {}).get("textures") or []
        samplers = (record or {}).get("samplers") or []
        for container, slot in cls.TEXTURE_SLOTS:
            holder = material.get(container) if container else material
            if not isinstance(holder, Mapping) or not isinstance(holder.get(slot), Mapping):
                continue
            index = holder[slot].get("index")
            name = cls.texture_file(record, index)
            sampler = (textures[index] or {}).get("sampler") if name else None
            spec = (
                dict(samplers[sampler])
                if isinstance(sampler, int) and 0 <= sampler < len(samplers)
                else None
            )
            yield holder, slot, name, spec

    @classmethod
    def extensions_of(cls, material: Mapping[str, Any]) -> List[str]:
        """The glTF extensions *material* uses, its own and its maps', each
        once, in the order met: what a document's ``extensionsUsed`` states."""
        found = list((material.get("extensions") or {}).keys())
        for container, slot in cls.TEXTURE_SLOTS:
            holder = material.get(container) if container else material
            info = holder.get(slot) if isinstance(holder, Mapping) else None
            if isinstance(info, Mapping):
                found.extend((info.get("extensions") or {}).keys())
        return list(dict.fromkeys(found))

    @classmethod
    def absent_map(cls, material: MutableMapping[str, Any], slot: str) -> None:
        """Take the map in *slot* off *material* (a glTF material, changed in
        place), read as ABSENT -- the one rule every reader of a map the
        record names and cannot find applies (the GLB build, and an engine's
        record reader, which mirrors it):

        - ``metallicRoughnessTexture``: the metal factor takes its absent
          value (dielectric) only where it is 1 or more -- the map supplied
          it; a constant below 1 is the material's own. The roughness factor
          is kept: a constant is the material's, and 1 is matte, the absent
          value itself.
        - ``emissiveTexture``: no emission -- the factor would light the
          surface the map's color never reaches (a missing glow map read
          white); its strength goes with it.
        - any other slot: the map alone (a color its factor, a flat
          normal, no occlusion).
        """
        container = dict((s, c) for c, s in cls.TEXTURE_SLOTS).get(slot)
        holder = material.get(container) if container else material
        if isinstance(holder, MutableMapping):
            holder.pop(slot, None)
        if slot == "metallicRoughnessTexture" and isinstance(holder, MutableMapping):
            if cls.as_float(holder.get("metallicFactor"), 1.0) >= 1.0:
                from pythontk.core_utils.engines.textures.map_registry import (
                    MapRegistry,
                )

                holder["metallicFactor"] = MapRegistry.absent_value("Metallic")
        elif slot == "emissiveTexture":
            material["emissiveFactor"] = [0.0, 0.0, 0.0]
            extensions = material.get("extensions")
            if isinstance(extensions, MutableMapping):
                extensions.pop(cls.STRENGTH_EXTENSION, None)
                if not extensions:
                    material.pop("extensions")

    @classmethod
    def texture_file(
        cls, record: Optional[Mapping[str, Any]], index: Any
    ) -> Optional[str]:
        """The file name texture *index* of *record* reads, or ``None``."""
        textures = (record or {}).get("textures") or []
        images = (record or {}).get("images") or []
        if not isinstance(index, int) or not 0 <= index < len(textures):
            return None
        source = (textures[index] or {}).get("source")
        if not isinstance(source, int) or not 0 <= source < len(images):
            return None
        uri = (images[source] or {}).get("uri")
        return uri if isinstance(uri, str) and uri else None

    @classmethod
    def emission(cls, material: Mapping[str, Any]) -> List[float]:
        """*material*'s emission, whole: ``emissiveFactor`` times its
        ``KHR_materials_emissive_strength`` (1 without one)."""
        factor = cls.as_floats(material.get("emissiveFactor"), 3, 0.0)
        strength = (
            ((material.get("extensions") or {}).get(cls.STRENGTH_EXTENSION) or {})
        ).get("emissiveStrength", 1.0)
        return [c * cls.as_float(strength, 1.0) for c in factor]

    # --------------------------------------------------------------- packing
    @classmethod
    def packed_name(
        cls,
        occlusion: Optional[str],
        roughness: Optional[str],
        metallic: Optional[str],
        *,
        unique: bool = False,
        reads: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> Optional[str]:
        """The file name a pack of these maps is written under: their base
        name (``MapRegistry``'s, of the roughness map, else the metal, else the
        occlusion) and :attr:`PACKED_SUFFIX`, ``.png`` -- or ``None`` with no
        metal or roughness map to pack. *unique* puts a digest of the maps'
        paths, and of *reads* where they say something
        (:meth:`pack_metallic_roughness`), before the suffix: the name a
        record gives a second pack its base name would collide with."""
        if not (roughness or metallic):
            return None
        base = cls._pack_base(occlusion, roughness, metallic)
        if unique:
            key = "|".join(str(p or "") for p in (occlusion, roughness, metallic))
            key += cls._reads_key(reads)
            base = f"{base}_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:8]}"
        return f"{base}{cls.PACKED_SUFFIX}.png"

    @classmethod
    def _reads_key(cls, reads: Optional[Mapping[str, Mapping[str, Any]]]) -> str:
        """*reads* as text, one spelling per meaning: empty where every map is
        read whole, so a pack of whole images is named and hashed as it
        always was."""
        stated = {
            channel: cls.read_of(read)
            for channel, read in (reads or {}).items()
            if channel in cls.PACKED_FIELDS and isinstance(read, Mapping)
        }
        stated = {channel: read for channel, read in stated.items() if read}
        return json.dumps(stated, sort_keys=True) if stated else ""

    @classmethod
    def pack_metallic_roughness(
        cls,
        occlusion: Optional[str],
        roughness: Optional[str],
        metallic: Optional[str],
        *,
        output_dir: Optional[str] = None,
        name: Optional[str] = None,
        reads: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> Optional[str]:
        """Pack the maps into one image in glTF's layout -- occlusion R,
        roughness G, metal B, a channel with no map white (its factor carries
        it) -- and return its path, or ``None`` when there is nothing to pack.

        Each map is read as *reads* states it (a reading's own terms,
        :meth:`read_of`): one component of the image, and a scale and bias on
        it, so a gloss map packs inverted and a mask's alpha packs as the
        metal it drives. A map with no read is the whole image, as its name
        classifies it (below).

        The packed image is a DELIVERY file: written into the pack store
        (:attr:`PACK_STORE`, a ``TempArtifacts`` folder per content hash of
        its sources), or into *output_dir* (the GLB build's scratch), never
        into a source folder, as a PNG named :meth:`packed_name` (or *name*)
        that states the hash (:attr:`PACKED_FROM_KEY`). The delivery's
        dependency pass embeds it by its file name (:meth:`packed_file`).
        Re-runnable: a pack of the same content is reused as it is, and a
        source whose content changed packs anew. The packing is
        ``MapFactory.pack_orm_texture``'s (a packed source -- an MSAO, an ORM
        -- gives each channel it carries; a 16-bit or float source at its
        value).

        Parameters:
            occlusion: The occlusion map's path, or ``None``.
            roughness: The roughness map's path, or ``None``.
            metallic: The metal map's path, or ``None``.
            output_dir: Where to write; the pack store when ``None``.
            name: The file name to write under; :meth:`packed_name` when
                ``None``.
            reads: ``{channel: read}`` by the role's logical channel
                (:attr:`PACKED_FIELDS`): its ``output`` (``r``, ``g``, ``b``,
                ``a``), ``scale`` and ``bias``. A read is part of what a pack
                is: the same files read another way are another pack.

        Raises:
            FileNotFoundError: A source map is not a file.
            OSError: A source cannot be read or the pack cannot be written;
                the message says which and what to do.
        """
        sources = (occlusion, roughness, metallic)
        if not (roughness or metallic):
            return None
        for path in sources:
            if path and not os.path.isfile(path):
                raise FileNotFoundError(
                    f"The map {cls.file_name(path)} is not at {path}: relink it, or "
                    "remove it from the material, and export again."
                )
        how = cls._reads_key(reads)
        digest = cls._content_hash(sources, how)
        file_name = name or cls.packed_name(*sources)
        path = os.path.join(output_dir or cls._store_folder(digest), file_name)
        if not (cls._in_use(path) and cls._stamp_of(path) == digest):
            cls._write_pack(path, sources, digest, json.loads(how) if how else {})
        if not output_dir:
            cls._packed[file_name.casefold()] = path
        return path

    @classmethod
    def _store_folder(cls, digest: str) -> str:
        """The folder of the pack store (:attr:`PACK_STORE`) for the content
        *digest* tells, made."""
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        return TempArtifacts(
            cls.PACK_STORE,
            policy="detached",  # read after this call: by the export's embed
            max_age_days=cls.PACK_STORE_DAYS,
            sweep_interval=3600.0,
        ).dir_path(name=digest[:16])

    @staticmethod
    def _in_use(path: str) -> bool:
        """Whether there is a file at *path*, whose age then starts again."""
        try:
            os.utime(path)
        except OSError:
            pass
        return os.path.isfile(path)

    @classmethod
    def keep_file(
        cls, record: str, name: str, content: bytes, write: Callable[[str], Any]
    ) -> str:
        """Keep in the pack store a file that a producer made for the write
        alone, and answer its path. It lies in no scene's folder, where another
        scene's of the name may, and a delivery finds it as it does a pack
        (:meth:`packed_file`), until *record* is produced again.

        Parameters:
            record: The key of the record that names the file.
            name: The file name the record gives it.
            content: What tells the file from any other: one of the same is
                used as it is.
            write: Writes the whole file, handed the path of a part beside its place.

        Raises:
            OSError: The file cannot be written.
        """
        path = os.path.join(cls._store_folder(hashlib.sha256(content).hexdigest()), name)
        if not cls._in_use(path):  # whole or not there: what is there is taken as it is
            from pythontk.file_utils._file_utils import FileUtils

            FileUtils.atomic_write(path, write, typed=True)
        cls.ship_file(record, name, path)
        return path

    @classmethod
    def ship_file(cls, record: str, name: str, path: str) -> None:
        """Have the write ship the file at *path*, where it is, as *name*: a delivery
        finds it by that name (:meth:`packed_file`) before any file a folder holds,
        until *record* is produced again.

        Parameters:
            record: The key of the record that names the file.
            name: The file name the record gives it.
            path: The file; one that is gone by then is looked for as any other.
        """
        cls._kept.setdefault(record, {})[name.casefold()] = path

    @classmethod
    def drop_kept(cls, record: str) -> None:
        """Forget the files *record* has a write ship: another states it anew."""
        cls._kept.pop(record, None)

    @classmethod
    def packed_file(cls, name: str) -> Optional[str]:
        """The path of the file the latest write ships as file name *name*
        (case-insensitively), while it is on disk; ``None`` otherwise: a pack of
        its materials in the pack store (:meth:`export_record`), or a file another
        record's producer names (:meth:`keep_file`, :meth:`ship_file`). How the
        delivery's dependency pass (``FbxMedia.embed_dependencies``) and the
        GLB build find a file the records name that lives in no scene folder."""
        key = cls.file_name(name).casefold()
        paths = (held.get(key) for held in (cls._packed, *cls._kept.values()))
        return next((path for path in paths if path and os.path.isfile(path)), None)

    @classmethod
    def source_file(cls, name: str) -> Optional[str]:
        """The path the latest write's statements (:meth:`export_record`)
        give the map of file name *name* (case-insensitively), while it is on
        disk; ``None`` otherwise, and where two statements give that name two
        different files (never a guess). The record names a map by file name
        alone; this is where the scene keeps one no folder a delivery
        searches holds (:meth:`locate`'s last resort)."""
        path = cls._sources.get(cls.file_name(name).casefold())
        return path if path and os.path.isfile(path) else None

    @classmethod
    def source_paths(cls, entries: Iterable[Mapping[str, Any]]) -> Dict[str, Optional[str]]:
        """The path each map of *entries* (statements, their ``sources``) is
        at, by its file name case-folded: ``None`` for a name two statements
        give two different files on disk (never a guess;
        ``FileDependencies.choose``). What :meth:`source_file` reads off the
        latest write, for a caller holding the statements."""
        from pythontk.file_utils.file_dependencies import FileDependencies
        from pythontk.file_utils.tiled_path import TiledPath

        stated: Dict[str, List[str]] = {}
        for statement in entries:
            for name, path in ((statement or {}).get("sources") or {}).items():
                if path:
                    stated.setdefault(cls.file_name(name).casefold(), []).append(str(path))
        found: Dict[str, Optional[str]] = {}
        for key, paths in stated.items():
            there = list(filter(TiledPath.tiles, paths)) or paths[:1]
            found[key] = there[0] if FileDependencies.choose(there)[0] else None
        return found

    @classmethod
    def _content_hash(cls, sources: Tuple[Optional[str], ...], how: str = "") -> str:
        """The SHA-256 of *sources*' bytes by role (occlusion, roughness,
        metal), :attr:`PACK_FORMAT` and *how* they are read
        (:meth:`_reads_key`; empty for whole images): what a pack of them is.

        Raises:
            OSError: A source cannot be read.
        """
        digest = hashlib.sha256((cls.PACK_FORMAT + how).encode("utf-8"))
        for role, path in zip("ORM", sources):
            digest.update(role.encode("ascii"))
            if not path:
                digest.update(b"-")
                continue
            digest.update(b"+")
            with open(path, "rb") as fh:
                for block in iter(lambda: fh.read(1048576), b""):
                    digest.update(block)
        return digest.hexdigest()

    @classmethod
    def _write_pack(
        cls,
        path: str,
        sources: Tuple[Optional[str], ...],
        stamp: str,
        reads: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        """Write the pack of *sources* to *path*, stamped, atomically, each
        read as *reads* states it (:meth:`_read_band`).

        Raises:
            OSError: A source cannot be read as an image, or *path* cannot be
                written; the message names the file and the fix.
        """
        from PIL import PngImagePlugin

        from pythontk.core_utils.engines.textures.map_factory import MapFactory
        from pythontk.file_utils._file_utils import FileUtils

        try:
            image = MapFactory.pack_orm_texture(
                *(
                    cls._read_band(source, (reads or {}).get(channel))
                    for channel, source in zip(cls.PACKED_FIELDS, sources)
                ),
                save=False,
                fill_values={"R": 255, "G": 255, "B": 255},
            )
        except Exception as error:  # noqa: BLE001 -- Pillow raises its own kinds
            raise OSError(
                "The maps "
                + ", ".join(cls.file_name(p) for p in sources if p)
                + f" could not be read as images ({error}): save each as a PNG, "
                "TGA, TIFF or JPEG and export again."
            ) from error
        info = PngImagePlugin.PngInfo()
        info.add_text(cls.PACKED_FROM_KEY, stamp)
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            FileUtils.atomic_write(
                path, lambda part: image.save(part, format="PNG", pnginfo=info)
            )
        except OSError as error:
            raise OSError(
                f"The packed metal / roughness image {path} could not be written "
                f"({error}): free space, or point PYTHONTK_TEMP_ROOT at a writable "
                "folder, and export again."
            ) from error

    @classmethod
    def _read_band(cls, path: Optional[str], read: Optional[Mapping[str, Any]]) -> Any:
        """*path* as the packer takes it: itself where *read* says nothing
        (the whole image, classified by its name), else the one band *read*
        states -- the component, or the image's gray value, times the scale
        plus the bias, held in 0 to 1."""
        if not path or not read:
            return path
        from pythontk.img_utils._img_utils import ImgUtils

        output = read.get("output")
        if output:
            band = ImgUtils.ensure_image(path, mode="RGBA").getchannel(output.upper())
        else:
            band = ImgUtils.ensure_image(path, mode="L")
        scale = cls.as_float(read.get("scale"), 1.0)
        bias = cls.as_float(read.get("bias"), 0.0)
        if (scale, bias) != (1.0, 0.0):
            band = band.point(
                [max(0, min(255, int(round(v * scale + bias * 255.0)))) for v in range(256)]
            )
        return band

    @classmethod
    def _stamp_of(cls, path: str) -> Optional[str]:
        """The content hash a packed PNG states (:attr:`PACKED_FROM_KEY`), or ``None``."""
        try:
            from PIL import Image

            with Image.open(path) as image:
                return (getattr(image, "text", None) or {}).get(cls.PACKED_FROM_KEY)
        except Exception:  # noqa: BLE001 -- unreadable: not a pack to reuse
            return None

    @classmethod
    def _pack_base(cls, *paths: Optional[str]) -> str:
        """The base name a pack of *paths* (occlusion, roughness, metal) is
        named by: the roughness map's, else the metal's, else the
        occlusion's, its map-type suffix off (``MapRegistry``)."""
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry

        occlusion, roughness, metallic = paths
        source = roughness or metallic or occlusion
        stem = os.path.splitext(cls.file_name(source))[0]
        try:
            base, suffix = MapRegistry().split_map_suffix(stem)
        except Exception:  # noqa: BLE001 -- an unparsed name packs under its stem
            base, suffix = stem, ""
        return base.rstrip("_.- ") if suffix and base.strip("_.- ") else stem

    @classmethod
    def is_packed_metallic_roughness(cls, path: Optional[str]) -> bool:
        """Whether *path* names an image already in glTF's layout (an ORM,
        by ``MapRegistry``'s reading of its name): one a material uses for
        both its metal and roughness maps is bound as it is, unpacked."""
        if not path:
            return False
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry

        try:
            return MapRegistry().resolve_type_from_path(cls.file_name(path)) == "ORM"
        except Exception:  # noqa: BLE001
            return False

    @classmethod
    def gltf_transform(
        cls, offset: Iterable[float], scale: Iterable[float]
    ) -> Dict[str, List[float]]:
        """A host's UV transform -- ``uv * scale + offset``, origin bottom
        left (Maya's ``place2dTexture`` repeat and offset, Blender's Mapping
        node's scale and location) -- as ``KHR_texture_transform`` states it,
        in glTF's UV space (origin top left, V down): the same scale, and the
        offset ``(u, 1 - scale_v - v)``."""
        o = cls.as_floats(list(offset), 2, 0.0)
        s = cls.as_floats(list(scale), 2, 1.0)
        return {"offset": [o[0], 1.0 - s[1] - o[1]], "scale": s}

    # ------------------------------------------------------------- families
    @classmethod
    def _pbr(cls, props: Mapping[str, Any], maps: Mapping[str, str]) -> Dict[str, Any]:
        """A metallic-roughness surface: the base color times its weight
        (the weight alone over a color map), each map standing in for its
        value (factor 1), the emission color times its weight (the weight
        alone over a map), the opacity's scalar part as the alpha -- its map
        is the color map's alpha, which glTF reads -- blending wherever the
        opacity is driven or below 1, unless the host states the mode. An
        opacity map apart from the color map is said: glTF cannot carry it,
        and so is a transmission (:attr:`TRANSMISSION_NOTE`)."""
        weight = cls.as_float(props.get("base_weight"), 1.0)
        color = maps.get("baseColor")
        notes: List[str] = []
        opacity_map = maps.get("opacity")
        if opacity_map and opacity_map != color:
            notes.append(
                f"its opacity map {cls.file_name(opacity_map)} is not its color "
                f"map ({cls.file_name(color) if color else None}); glTF takes "
                "opacity from the color map's alpha alone."
            )
        if cls.as_float(props.get("transmission"), 0.0) > 0.0:
            notes.append(cls.TRANSMISSION_NOTE)
        strength = cls.as_float(props.get("emission_weight"), 1.0)
        glow = maps.get("emission")
        opacity = cls._unit(cls.opacity_scalar(props.get("opacity")))
        driven = bool(maps.get("opacity") or props.get("opacity_driven"))
        mode = str(props.get("alpha_mode") or "").upper()
        if mode not in ALPHA_MODES:
            mode = "BLEND" if driven or opacity < 1.0 - 1e-4 else "OPAQUE"
        return {
            "baseColorFactor": (
                [weight] * 3
                if color
                else [c * weight for c in cls.as_floats(props.get("base_color"), 3, 0.8)]
            )
            + [opacity],
            "baseColorTexture": color,
            "metallicFactor": 1.0
            if maps.get("metallic")
            else cls.as_float(props.get("metallic"), 0.0),
            "metallicTexture": maps.get("metallic"),
            "roughnessFactor": 1.0
            if maps.get("roughness")
            else cls.as_float(props.get("roughness"), 0.5),
            "roughnessTexture": maps.get("roughness"),
            "occlusionTexture": maps.get("ambientOcclusion"),
            "normalTexture": maps.get("normal"),
            "normalScale": cls.as_float(props.get("normal_scale"), 1.0),
            "emissiveFactor": [strength] * 3
            if glow
            else [c * strength for c in cls.as_floats(props.get("emission_color"), 3, 0.0)],
            "emissiveTexture": glow,
            "emissionDriven": bool(props.get("emission_driven")),
            "alphaMode": mode,
            "alphaCutoff": props.get("alpha_cutoff"),
            "doubleSided": bool(props.get("double_sided")),
            "_notes": notes,
        }

    @classmethod
    def _stingray_pbs(
        cls, props: Mapping[str, Any], maps: Mapping[str, str]
    ) -> Dict[str, Any]:
        """A StingrayPBS: a map is used while its ``use_*_map`` switch is on,
        and then stands in for its value (the factor is 1); emission is the
        color (or map) times ``emissive_intensity``. The opacity graph says
        itself through its attributes: ``mask_threshold`` is the masked one,
        ``opacity`` the transparent one, neither the opaque one -- whose
        opacity the graph ignores. Its ``uv_offset`` / ``uv_scale`` are the
        maps' UV transform (:meth:`entry`)."""

        def used(switch: str, channel: str) -> Optional[str]:
            name = maps.get(channel)
            on = cls.as_float(props.get(f"use_{switch}_map"), 0.0) > 0.5
            return name if name and on else None

        color = used("color", "baseColor")
        metal, rough = used("metallic", "metallic"), used("roughness", "roughness")
        intensity = cls.as_float(props.get("emissive_intensity"), 0.0)
        glow = used("emissive", "emission")
        found: Dict[str, Any] = {
            "baseColorFactor": [1.0, 1.0, 1.0]
            if color
            else cls.as_floats(props.get("base_color"), 3, 0.5),
            "baseColorTexture": color,
            "metallicFactor": 1.0 if metal else cls.as_float(props.get("metallic"), 0.0),
            "metallicTexture": metal,
            "roughnessFactor": 1.0 if rough else cls.as_float(props.get("roughness"), 0.5),
            "roughnessTexture": rough,
            "occlusionTexture": used("ao", "ambientOcclusion"),
            "normalTexture": used("normal", "normal"),
            "emissiveFactor": [intensity] * 3
            if glow
            else [c * intensity for c in cls.as_floats(props.get("emissive"), 3, 0.0)],
            "emissiveTexture": glow,
            "emissionDriven": bool(props.get("emission_driven")),
            "_notes": [],
        }
        alpha = 1.0
        if "mask_threshold" in props:
            found["alphaMode"] = "MASK"
            found["alphaCutoff"] = cls.as_float(props.get("mask_threshold"), 0.5)
        elif "opacity" in props or "use_opacity_map" in props:
            found["alphaMode"] = "BLEND"
            opacity_map = used("opacity", "opacity")
            if opacity_map is None:
                alpha = cls.as_float(props.get("opacity"), 1.0)
            elif opacity_map != color:
                found["_notes"].append(
                    f"its opacity map {cls.file_name(opacity_map)} is not its "
                    f"color map ({cls.file_name(color) if color else None}); "
                    "glTF takes opacity from the color map's alpha alone."
                )
        found["baseColorFactor"] = found["baseColorFactor"] + [alpha]
        return found

    @classmethod
    def _legacy(
        cls, props: Mapping[str, Any], maps: Mapping[str, str]
    ) -> Dict[str, Any]:
        """An FBX legacy model (Phong, Blinn, Lambert, or anything a reader
        cannot name otherwise) under :attr:`LEGACY_POLICY`: the diffuse color
        times its factor -- the factor alone over a color map -- opaque by
        one minus the transparent color's mean times its factor, emission the
        same way, and Phong's and Blinn's metallic 0.4 with roughness
        sqrt(2 / (2 + shininess)), every other model's 0.2 and 0.8. Unlike
        FBX2glTF, any transparency -- a value, or a map (which only the color
        map's alpha can carry) -- blends: FBX2glTF judged a lens from the
        color map's alpha alone and shipped it opaque."""
        model = str(props.get("ShadingModel") or "").lower()
        color = maps.get("baseColor")
        factor = cls.as_float(props.get("DiffuseFactor"), 1.0)
        diffuse = [1.0] * 3 if color else cls.as_floats(props.get("DiffuseColor"), 3, 0.8)
        clear = maps.get("opacity")
        notes: List[str] = []
        if clear:
            if clear != color:
                notes.append(
                    f"its transparency map {cls.file_name(clear)} is not its "
                    f"color map ({cls.file_name(color) if color else None}); "
                    "glTF takes opacity from the color map's alpha alone."
                )
            alpha = 1.0
        else:
            transparent = cls.as_floats(props.get("TransparentColor"), 3, 0.0)
            alpha = cls._unit(
                1.0
                - cls.opacity_scalar(transparent)
                * cls.as_float(props.get("TransparencyFactor"), 1.0)
            )
        glow = maps.get("emission")
        glow_factor = cls.as_float(props.get("EmissiveFactor"), 1.0)
        emissive = [
            c * glow_factor
            for c in (
                [1.0] * 3 if glow else cls.as_floats(props.get("EmissiveColor"), 3, 0.0)
            )
        ]
        if model in cls.LEGACY_SPECULAR_MODELS:
            shininess = max(cls.as_float(props.get("Shininess"), 20.0), 0.0)
            metallic, roughness = 0.4, math.sqrt(2.0 / (2.0 + shininess))
        else:
            metallic, roughness = 0.2, 0.8
        return {
            "baseColorFactor": [c * factor for c in diffuse] + [alpha],
            "baseColorTexture": color,
            "metallicFactor": metallic,
            "roughnessFactor": roughness,
            "normalTexture": maps.get("normal"),
            "emissiveFactor": emissive,
            "emissiveTexture": glow,
            "alphaMode": "BLEND" if clear or alpha < 1.0 - 1e-4 else "OPAQUE",
            "_notes": notes,
        }

    @classmethod
    def _unlit(
        cls, props: Mapping[str, Any], maps: Mapping[str, str]
    ) -> Dict[str, Any]:
        """A host's unlit model: its color (or color map) and opacity, shown
        as they are, blending wherever the opacity is driven or below 1."""
        color = maps.get("baseColor")
        opacity = cls._unit(cls.opacity_scalar(props.get("opacity")))
        driven = bool(maps.get("opacity") or props.get("opacity_driven"))
        return {
            "baseColorFactor": (
                [1.0] * 3 if color else cls.as_floats(props.get("color"), 3, 1.0)
            )
            + [opacity],
            "baseColorTexture": color,
            "alphaMode": "BLEND" if driven or opacity < 1.0 - 1e-4 else "OPAQUE",
            "unlit": True,
        }

    # ---------------------------------------------------------------- values
    @staticmethod
    def file_name(path: Any) -> str:
        """*path* without its folder (either separator)."""
        return os.path.basename(str(path).replace("\\", "/"))

    @staticmethod
    def _unit(value: float) -> float:
        """*value* clamped to [0, 1]."""
        return min(1.0, max(0.0, float(value)))

    @classmethod
    def opacity_scalar(cls, value: Any, default: float = 1.0) -> float:
        """An opacity as the record states it, one number: a color's (or a
        transparency color's) channels' mean, a scalar as it is, *default*
        when it is neither. The one rule every reader of a host's opacity
        color applies (the hosts' producers and the record-less FBX read)."""
        if isinstance(value, (list, tuple)) and value:
            channels = cls.as_floats(value, len(value), default)
            return sum(channels) / len(channels)
        return cls.as_float(value, default)

    @staticmethod
    def as_float(value: Any, default: float) -> float:
        """*value* as a float; *default* when it is not a number. A host's
        compound value (a tuple, a list) reads as its first component -- what
        a producer hands a scalar field read off a shader attribute."""
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def as_floats(value: Any, size: int, default: float) -> List[float]:
        """*value* as *size* floats; *default* fills what is missing, and a
        scalar fills every component."""
        if isinstance(value, (int, float)):
            items = [float(value)] * size
        elif isinstance(value, (list, tuple)):
            items = []
            for item in value[:size]:
                try:
                    items.append(float(item))
                except (TypeError, ValueError):
                    items.append(float(default))
        else:
            items = []
        return items + [float(default)] * (size - len(items))


class _Document:
    """One record being built: glTF materials appended from statements
    (:meth:`add_statement`) or copied from another record
    (:meth:`add_material`), each image and texture once."""

    def __init__(self, pack: Optional[Packer], notes: Optional[List[str]]) -> None:
        self.pack = pack
        self.notes = notes
        self.materials: List[Dict[str, Any]] = []
        self.textures: List[Dict[str, Any]] = []
        self.images: List[Dict[str, Any]] = []
        self.samplers: List[Dict[str, Any]] = []
        self.names = set()
        self._images: Dict[str, int] = {}
        self._textures: Dict[Tuple[int, Optional[int]], int] = {}
        self._packs: Dict[Tuple[Optional[str], ...], Optional[str]] = {}
        self._pack_names: Dict[str, Tuple[Optional[str], ...]] = {}

    # ------------------------------------------------------------- building
    def add_statements(self, entries: Iterable[Mapping[str, Any]]) -> "_Document":
        for statement in entries:
            if isinstance(statement, Mapping) and statement.get("name"):
                self.add_statement(statement)
        return self

    def add_statement(self, statement: Mapping[str, Any]) -> None:
        """*statement* as a glTF material."""
        mf = MaterialFamilies
        st = mf.finish(statement)
        name = str(st["name"])
        if name in self.names:
            return
        self.names.add(name)
        transform = st.get("uvTransform")
        extension = (
            {
                mf.TRANSFORM_EXTENSION: mf.gltf_transform(
                    transform["offset"], transform["scale"]
                )
            }
            if transform
            else None
        )

        def info(path: str) -> Dict[str, Any]:
            found: Dict[str, Any] = {"index": self.texture(mf.file_name(path))}
            if extension:
                found["extensions"] = {
                    k: {key: list(v) for key, v in value.items()}
                    for k, value in extension.items()
                }
            return found

        pbr: Dict[str, Any] = {
            "baseColorFactor": list(st["baseColorFactor"]),
            "metallicFactor": st["metallicFactor"],
            "roughnessFactor": st["roughnessFactor"],
        }
        material: Dict[str, Any] = {"name": name, "pbrMetallicRoughness": pbr}
        if st.get("baseColorTexture"):
            pbr["baseColorTexture"] = info(st["baseColorTexture"])
        metal, rough = st.get("metallicTexture"), st.get("roughnessTexture")
        occlusion = st.get("occlusionTexture")
        reads = st.get("reads") or {}
        unpacked = False
        if metal or rough:
            sources = st.get("sources") or {}
            maps = ", ".join(mf.file_name(p) for p in (rough, metal) if p)
            try:
                packed, with_occlusion = self.packed(
                    *(sources.get(m, m) if m else None for m in (occlusion, rough, metal)),
                    reads=reads,
                )
            except OSError as error:
                raise type(error)(
                    f"Material {name}: its metal and roughness maps ({maps}) could "
                    f"not be packed into one image, glTF's layout -- {error}"
                ) from error
            if packed:
                pbr["metallicRoughnessTexture"] = info(packed)
                if with_occlusion:
                    material["occlusionTexture"] = info(packed)
                    occlusion = None
            else:
                # Its maps are not to hand (a GLB build's map the FBX does
                # not carry): they read as absent, the one rule.
                unpacked = True
                if self.notes is not None:
                    self.notes.append(
                        f"Material {name}: its metal and roughness maps ({maps}) "
                        "are not to hand to pack into one image; they read as "
                        "absent (a metal map's factor dielectric, its roughness "
                        "factor kept)."
                    )
        if occlusion and not mf.gltf_holds(
            dict(reads.get("ambientOcclusion") or {}, channel="ambientOcclusion")
        ):
            # Bound on its own, glTF reads it from red as it is: any other
            # read needs the pack, and there is none.
            if self.notes is not None:
                self.notes.append(
                    f"Material {name}: its occlusion map {mf.file_name(occlusion)} is "
                    "read in a way glTF cannot state (inverted, scaled, or from "
                    "another component of the image) and no pack of its metal and "
                    "roughness maps holds it; it is left out."
                )
            occlusion = None
        if occlusion:
            material["occlusionTexture"] = info(occlusion)
        if st.get("normalTexture"):
            material["normalTexture"] = info(st["normalTexture"])
            if st.get("normalScale", 1.0) != 1.0:
                material["normalTexture"]["scale"] = st["normalScale"]
        emissive = list(st["emissiveFactor"])
        peak = max(emissive)
        extensions: Dict[str, Any] = {}
        if peak > 1.0:
            emissive = [c / peak for c in emissive]
            extensions[mf.STRENGTH_EXTENSION] = {"emissiveStrength": peak}
        material["emissiveFactor"] = emissive
        if st.get("emissiveTexture"):  # dark only where something lights it later (finish)
            material["emissiveTexture"] = info(st["emissiveTexture"])
        material["alphaMode"] = st["alphaMode"]
        if st["alphaMode"] == "MASK":
            material["alphaCutoff"] = st.get("alphaCutoff", 0.5)
        material["doubleSided"] = bool(st.get("doubleSided"))
        if st.get("unlit"):
            extensions[mf.UNLIT_EXTENSION] = {}
        if extensions:
            material["extensions"] = extensions
        if unpacked:
            mf.absent_map(material, "metallicRoughnessTexture")
        self.materials.append(material)

    def add_material(self, material: Mapping[str, Any], record: Mapping[str, Any]) -> None:
        """*material* (one of *record*'s) copied whole, its textures with it."""
        import copy

        name = str(material.get("name"))
        if name in self.names:
            return
        self.names.add(name)
        found = copy.deepcopy(dict(material))
        for holder, slot, file_name, sampler in list(
            MaterialFamilies.bindings(record, found)
        ):
            if file_name is None:
                holder.pop(slot)
            else:
                holder[slot]["index"] = self.texture(file_name, sampler)
        self.materials.append(found)

    # ----------------------------------------------------------------- parts
    def packed(
        self,
        occlusion: Optional[str],
        rough: Optional[str],
        metal: Optional[str],
        reads: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> Tuple[Optional[str], bool]:
        """The image a material's metal and roughness maps are bound through,
        and whether its occlusion is in it: one map already in glTF's layout
        as it is, else the pack's (once per set of sources and their *reads*;
        a pack whose name another set's pack holds is asked for a unique
        one, so each file name in the record is one image).

        One map is in glTF's layout where the graph reads it so (roughness
        from its green, metal from its blue, its occlusion from its red), or,
        with no read stated, where its name says so (an ORM)."""
        mf = MaterialFamilies
        how = mf._reads_key(reads)
        if metal and rough and metal == rough and occlusion in (None, metal):
            layout = mf._reads_key(
                {
                    channel: {"output": mf.GLTF_OUTPUTS[channel]}
                    for channel in mf.PACKED_FIELDS
                    if occlusion or channel != "ambientOcclusion"
                }
            )
            if how == layout or (not how and mf.is_packed_metallic_roughness(metal)):
                return metal, occlusion == metal
        paths = (occlusion, rough, metal)
        key = paths + (how,)
        if key not in self._packs:
            given = json.loads(how) if how else None
            unique = mf.packed_name(*paths, unique=True, reads=given)
            # Asked before it is written: a pack written under a name another
            # holds would answer for that other wherever the name is looked up.
            taken = self._pack_names.get(mf.packed_name(*paths).casefold())
            packed = self._pack(paths, unique if taken not in (None, key) else None, given)
            taken = self._pack_names.get(mf.file_name(packed).casefold()) if packed else None
            if taken not in (None, key):  # a packer that names its own way
                packed = self._pack(paths, unique, given)
            if packed:
                self._pack_names[mf.file_name(packed).casefold()] = key
            self._packs[key] = packed
        packed = self._packs[key]
        return packed, bool(packed and occlusion)

    def _pack(
        self,
        paths: Tuple[Optional[str], ...],
        name: Optional[str],
        reads: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> Optional[str]:
        """*paths*' pack under *name* (its own when ``None``), each read as
        *reads* states: the packer's, or -- with none -- the name a pack
        would take. The packer is handed a name or reads only where there is
        one, so a packer of whole images is called as it always was."""
        if self.pack is None:
            return name or MaterialFamilies.packed_name(*paths)
        how: Dict[str, Any] = {}
        if name:
            how["name"] = name
        if reads:
            how["reads"] = reads
        return self.pack(*paths, **how)

    def texture(self, file_name: str, sampler: Optional[Mapping[str, Any]] = None) -> int:
        """The texture index of *file_name* sampled by *sampler* (``None``:
        glTF's default), each once."""
        image = self._images.get(file_name)
        if image is None:
            self.images.append({"uri": file_name})
            image = self._images[file_name] = len(self.images) - 1
        sampler_index = None
        if sampler:
            spec = dict(sampler)
            if spec not in self.samplers:
                self.samplers.append(spec)
            sampler_index = self.samplers.index(spec)
        key = (image, sampler_index)
        if key not in self._textures:
            texture: Dict[str, Any] = {"source": image}
            if sampler_index is not None:
                texture["sampler"] = sampler_index
            self.textures.append(texture)
            self._textures[key] = len(self.textures) - 1
        return self._textures[key]

    def payload(self) -> Dict[str, Any]:
        """The record, version stamped (``SceneRecords.MATERIALS.make``)."""
        from pythontk.core_utils.engines.scene_export.scene_records import (
            SceneRecords,
        )

        mf = MaterialFamilies
        used = list(
            dict.fromkeys(e for m in self.materials for e in mf.extensions_of(m))
        )
        body: Dict[str, Any] = {"asset": {"version": mf.GLTF_VERSION}}
        if used:
            body["extensionsUsed"] = sorted(used)
        body["materials"] = self.materials
        for key in ("textures", "images", "samplers"):
            if getattr(self, key):
                body[key] = getattr(self, key)
        return SceneRecords.MATERIALS.make(body).payload

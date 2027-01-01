# !/usr/bin/python
# coding=utf-8
"""What a lightmap bake run in another app is asked, and sends home: its one document.

A bake a bridge hands to another app goes out and comes home as one document
(:class:`LightmapReturn`). Out, the app that asks puts its ``request`` on the
scene it sends: the meshes that get no map, and the maps other objects already
read. Home, the script that bakes writes the rest: each object's map and where
in it the object lies, the UV layout each mesh was baked through, what lit the
bake and the room's reflection probe. Both go by one template
(:attr:`LightmapReturn.SPEC`), so the file's name, its version and its sections
are said once::

    ptk.Sidecar.build(ptk.LightmapReturn.SPEC, request=...).write(scene)  # out
    ptk.Sidecar.read(scene, ptk.LightmapReturn.SPEC)["request"]
    ptk.Sidecar.build(ptk.LightmapReturn.SPEC, objects=..., meshes=...).write(path)  # home
    ptk.Sidecar.read(path, ptk.LightmapReturn.SPEC)["objects"]

It is the bake's own document: the scene it is sent with is read as every scene
is, and carries nothing of the bake in the transfer's document; no delivery
carries it. A reader goes by its version (:attr:`~pythontk.Sidecar.refused`);
:meth:`LightmapReturn.problems` is a writer's check, for its tests.
"""

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple

from pythontk.core_utils.schema_spec import SchemaSpec
from pythontk.core_utils.sidecar.sidecar_section import SidecarSection
from pythontk.core_utils.sidecar.sidecar_spec import SidecarSpec

__all__ = ["LightmapReturn"]

_field = SchemaSpec.spec_field
_Rect = Tuple[float, float, float, float]
_Vec3 = Tuple[float, float, float]


@dataclass
class LightmapRequest(SchemaSpec):
    """What the asking scene tells the bake beside the scene it sends, each object
    by its path in the scene sent."""

    TYPED = True

    exclude: List[str] = _field(help="The meshes the scene's Exclude set holds: rendered, given no map.")
    claims: Dict[str, List[str]] = _field(help="The objects that read each map the scene has, by the map's name.")


@dataclass
class LightmapLighting(SchemaSpec):
    """What lit the bake: a bake of an unlit scene succeeds at black, and only
    this tells that from a broken tool."""

    TYPED = True

    hdri: str = _field(help="The world's image, where one lit it. Empty: none.", required=True)
    sky_dome: str = _field(help="The scene's own sky dome, where it lit the world. Empty: none.", required=True)
    world_strength: float = _field(help="What the world's light was multiplied by; 0 where nothing lit it.")
    imported_lights: int = _field(help="How many of the scene's lights were built and rendered.", required=True)
    emissive_materials: int = _field(help="How many materials emit light.", required=True)
    scene_light_strength: float = _field(help="What every scene light's power was multiplied by.")
    scene_light_power: Dict[str, float] = _field(help="Each scene light's power as baked, in watts, by its name.")
    warnings: List[str] = _field(help="What the bake says of its own lighting, for the asking app to say again.")


@dataclass
class LightmapLayout(SchemaSpec):
    """One mesh's lightmap UVs, replayed onto the same topology alone."""

    TYPED = True

    uv_set: str = _field(help="The UV set the layout is written to.", required=True)
    poly_counts: List[int] = _field(help="Each face's vertex count, in order: the topology it fits.", required=True)
    num_verts: int = _field(help="The mesh's vertex count, checked with the faces.", required=True)
    uvs: str = _field(
        help="Base64 of little-endian 32-bit floats, ``u, v`` a face vertex, in face-vertex order.", required=True
    )


@dataclass
class LightmapPlacement(SchemaSpec):
    """One baked object: its map, and where in the map it lies."""

    TYPED = True

    map: str = _field(help="The map's file.", required=True)
    mesh: str = _field(help="Its layout, by name in ``meshes``: instances share one.", required=True)
    node: Optional[str] = _field(help="The path, in the asking app, of the node it was made of.", required=True)
    rect: _Rect = _field(help="Its part of an atlas: scale x, scale y, offset x, offset y. Absent: the whole map.")
    cell: _Rect = _field(help="The atlas cell it was packed into, for a later bake of part of the atlas.")
    extent: Tuple[float, float] = _field(help="Its size as packed, in the baking scene's units.")
    size: int = _field(help="The map's resolution, in pixels.")
    packing: str = _field(help="How the bake laid its maps out.", choices=("atlas", "per_object"))


@dataclass
class LightmapProbeReturn(SchemaSpec):
    """The room the bake lit, captured as a reflection probe."""

    TYPED = True

    map: str = _field(help="The probe's image.", required=True)
    position: _Vec3 = _field(help="Where it was captured, in the asking scene's axes and units.", required=True)
    box: Optional[Tuple[_Vec3, _Vec3]] = _field(help="The room's least and greatest corners, the same way.")


@dataclass
class LightmapReturn(SchemaSpec):
    """The sections of a bake's document, each under its name: the request out,
    the rest home."""

    TYPED = True

    #: The document's name, and the ending of the file it is.
    KEY: ClassVar[str] = "lightmaps"
    SUFFIX: ClassVar[str] = ".lightmaps.json"
    #: One version names one shape. 4: read and written by this template, and
    #: without the ``mode`` no reader read. 5: the asking app's ``request``, which
    #: rode the transfer's document.
    VERSION: ClassVar[int] = 5
    #: The template the document is read and written by: a section a field.
    SPEC: ClassVar[SidecarSpec]

    request: LightmapRequest = _field(help="What the asking scene tells the bake beside the scene it sends.")
    lighting: LightmapLighting = _field(help="What lit the bake.")
    meshes: Dict[str, LightmapLayout] = _field(help="Each unique mesh's lightmap UVs, by the mesh's name.")
    objects: Dict[str, LightmapPlacement] = _field(help="Each baked object, by its name in the baking scene.")
    probe: LightmapProbeReturn = _field(help="The reflection probe, where the bake captured one.")

    @classmethod
    def problems(cls, document: Optional[Mapping[str, Any]]) -> List[str]:
        """Each way *document* (a :class:`~pythontk.Sidecar` of :attr:`SPEC`,
        or its sections alone) breaks what is declared here, said where it is
        (``objects.box: ...``). A writer's check, for its tests."""
        own = (SidecarSpec.VERSION_KEY, SidecarSpec.VERSIONS_KEY)
        found = cls.validate({k: v for k, v in (document or {}).items() if k not in own})
        return found.errors + found.warnings


LightmapReturn.SPEC = SidecarSpec(
    LightmapReturn.KEY,
    sections=tuple(SidecarSection(name, "lightmap bake") for name in LightmapReturn._specs()),
    version=LightmapReturn.VERSION,
    suffix=LightmapReturn.SUFFIX,
    title="The lightmap bake's document",
    resend="bake again",
)

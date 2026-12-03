# !/usr/bin/python
# coding=utf-8
"""A material as its reader states it: :class:`MaterialReading`.

A reader of a host's shading network returns a READING: the material's name,
its shading family, its values in that family's vocabulary, and each image by
the logical channel it drives -- with how the image reaches the channel, where
the graph says more than "all of it". It is what
:meth:`MaterialFamilies.statement` reduces to glTF's model for a delivery, and,
with what binds it to a scene (the objects that wear it, the carrier's name for
it, the source shader's type, what the reader could not place), the entry a
hand-off's manifest holds for a material. One shape, declared here, so a
delivery and a hand-off describe one material in one vocabulary.

Nothing here is a vocabulary of its own:

- a channel is a logical channel of :class:`~pythontk.MapRegistry` (the base
  ones and every lobe, named after OpenPBR's parameters), which is also what
  both hosts' shader builders wire from;
- a family and its values are :class:`MaterialFamilies`';
- a map's path is in ``UsdUVTexture``'s terms: the ``output`` read (``rgb``,
  ``r``, ``g``, ``b``, ``a``) and the ``scale`` and ``bias`` on it, which state
  an inversion (-1, 1) or a gain. What those cannot say (two images mixed into
  one channel, a procedural) no reading states: a reader lists it in
  ``unread``.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.schema_spec import SchemaSpec

_field = SchemaSpec.spec_field

#: ``UsdUVTexture``'s outputs: what of an image a channel reads.
MAP_OUTPUTS = ("rgb", "r", "g", "b", "a")

#: Shader types that are not a family's own name, by the family they read as:
#: the glTF converter's manifest entries (``MeshConvert.gltf_to_fbx``).
SHADER_TYPE_FAMILIES = {"gltf_pbr": "pbr"}


def _channel_errors(value: Any) -> List[str]:
    """A channel is one the map registry names."""
    from pythontk.core_utils.engines.textures.map_registry import MapRegistry

    if isinstance(value, str) and MapRegistry.resolve_type_from_channel(value) is None:
        return [f"{value!r} is no logical channel of the map registry"]
    return []


def _map_errors(value: Any) -> List[str]:
    """A channel is driven by one map."""
    channels = [m.get("channel") for m in value or () if isinstance(m, dict)]
    twice = sorted({c for c in channels if c and channels.count(c) > 1})
    return [f"the channel {c!r} is driven by more than one map" for c in twice]


@dataclass
class MaterialMap(SchemaSpec):
    """One image driving one channel, and how it reaches it."""

    TYPED = True

    channel: str = _field(
        help=(
            "The logical channel it drives, as the map registry names it "
            "(baseColor, roughness, normal, coat, sheenColor, ...)."
        ),
        required=True,
        validate=_channel_errors,
        example="roughness",
    )
    file: str = _field(
        help="The image: a path, or a file name.", required=True, example="C:/tex/crate_ORM.png"
    )
    output: str = _field(
        help=(
            "What of the image the channel reads, in UsdUVTexture's terms; "
            "absent: the whole image."
        ),
        choices=MAP_OUTPUTS,
        example="g",
    )
    scale: float = _field(
        help=(
            "UsdUVTexture's scale on that output; absent: 1. With a bias of 1, "
            "-1 states an inverted map (a gloss map driving roughness)."
        )
    )
    bias: float = _field(help="UsdUVTexture's bias on that output; absent: 0.")
    map_type: str = _field(
        help=(
            "The image's map type in the map registry where the graph shows it "
            "packed (ORM, MSAO, ...): read off the graph, never the file's name."
        ),
        example="ORM",
    )


@dataclass
class MaterialReading(SchemaSpec):
    """A material as its reader states it, and what binds it to a scene."""

    TYPED = True

    name: str = _field(help="The material's name as the scene names it.", required=True)
    family: str = _field(
        help="Its shading family: whose vocabulary 'props' is in (MaterialFamilies.FAMILIES).",
        required=True,
        choices=tuple(MaterialFamilies.FAMILIES),
        example="pbr",
    )
    props: Dict[str, Any] = _field(
        help=(
            "Its values in the family's vocabulary (MaterialFamilies' class "
            "docstring); a value the host does not carry is left out."
        ),
        example={"base_color": [0.8, 0.2, 0.1], "roughness": 0.35},
    )
    maps: List[MaterialMap] = _field(
        help="Each image by the channel it drives; a channel is driven by one.",
        nested=[MaterialMap],
        validate=_map_errors,
    )
    unlit: bool = _field(
        help="The scene shades it unlit whatever it wears (a projected shadow's plane)."
    )
    # ---- what binds a reading to a scene: a hand-off manifest's entry
    objects: List[str] = _field(help="The objects that wear it, as the carrier names them.")
    carrier_material: str = _field(
        help="The material's name in the carrier file, where the carrier renames it."
    )
    shader_type: str = _field(
        help="The source shader's own type, for a receiver that builds its like.",
        example="standardSurface",
    )
    unread: List[str] = _field(
        help=(
            "What the reader met and could not place, a sentence each (two "
            "images mixed into one channel, a procedural), for a receiver to name."
        )
    )

    @classmethod
    def check(cls, reading: Any) -> List[str]:
        """What *reading* breaks of this shape, one line each; empty when a
        consumer reads it (``validate``'s errors: a missing name or family, a
        family the model does not hold, a channel the map registry does not
        name or a second map on one, an output UsdUVTexture has not)."""
        return list(cls.validate(reading).errors)

    @staticmethod
    def slots(reading: Any) -> Dict[str, str]:
        """``{channel: file}``: *reading*'s maps as a hand-off entry of the
        older shape states them (its ``slots``).

        That shape says which file drives a channel and never how it is read,
        so only a map a receiver of it wires right is stated: one read whole,
        an alpha driving opacity, or a red (what a host that feeds a scalar
        from one component reads of a gray map), with no scale or bias. Any
        other map is left out: its file still crosses in the entry's ``files``
        and is placed by its name, as it was before a reading stated paths.
        """
        found: Dict[str, str] = {}
        for stated in (reading or {}).get("maps") or ():
            channel, file = stated.get("channel"), stated.get("file")
            read = MaterialFamilies.read_of(stated)
            plain = not read or read == {"output": "r"} or (channel == "opacity" and read == {"output": "a"})
            if channel and file and plain:
                found[str(channel)] = str(file)
        return found

    @staticmethod
    def family_of(shader_type: Optional[str]) -> Optional[str]:
        """The family a manifest entry's *shader_type* reads as: itself when it
        is a family's name, the family it is declared under
        (:data:`SHADER_TYPE_FAMILIES`), else ``None`` (a host's shader type:
        its reader names the family)."""
        if shader_type in MaterialFamilies.FAMILIES:
            return shader_type
        return SHADER_TYPE_FAMILIES.get(shader_type)

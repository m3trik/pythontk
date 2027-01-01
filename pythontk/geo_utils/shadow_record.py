# !/usr/bin/python
# coding=utf-8
"""The ``shadows`` record's payload, declared once.

The one shape of :attr:`pythontk.SceneRecords.SHADOWS`, in both containers:
what both DCCs' ``ShadowRig.export_record`` publishes on the ``data_export``
carrier (one ``ShadowRig.plane_record`` per plane), and what a GLB carries as
it stands on its own ``data_export`` node (one layout, two containers). Each plane is
joined to its nodes by the ids they carry and to its images by name; a GLB's images ride as
media (:attr:`pythontk.SceneRecords.GLB_MEDIA`).

Version 3: every plane carries its horizon map (:class:`ShadowPlaneHorizon`),
which a shader marches for any source position, the canvas a placement
spans, and the terms of its fade (``falloff_power``, ``fade_height``,
``source_ramp``), which every reader evaluates each frame
(``ShadowProjection.fade``). The projected silhouette is an optional
extension (:class:`ShadowPlaneSilhouette`, read by the GLB's readers alone);
a reader without it draws the horizon. Version 4: in the frame -- every
length in meters, +Y up, no ``unit_scale`` -- the ground lift and the source
ramp lengths in meters (:attr:`ShadowRecord.GROUND_LIFT`,
:attr:`ShadowRecord.SOURCE_RAMP`). Version 5: a node is found by the id it
carries (``RecordIds``).

They are typed :class:`~pythontk.SchemaSpec` declarations, so this one
definition validates a payload (``ShadowRecord.validate(payload)``),
publishes its JSON Schema, and is what ``m3trik/scripts/sync_scene_records.py``
generates the WebXR runtime's JSDoc typedefs and the C# record types
from -- a field renamed here fails their checks until they are regenerated.
Every plane field is required unless it says otherwise: both rigs write each
one, in meters. Change a field together with its producers (mayatk's and blendertk's
``ShadowRig.plane_record``, ``ShadowHorizon.record`` for the horizon block)
and bump the record's declared version. The plane those producers read is
declared here too: the stamps a rig leaves on it, saved data
(:meth:`ShadowRecord.plane` reads them), beside the two images' in
``ShadowAtlas.KINDS``.
"""

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from pythontk.core_utils.schema_spec import SchemaSpec
from pythontk.file_utils.file_dependencies import FileDependencies

from pythontk.geo_utils.shadow_projection import ShadowConformance, ShadowProjection
from pythontk.img_utils.shadow_atlas import ShadowAtlas, StampReader

_field = SchemaSpec.spec_field

#: A rig's type, an authoring choice of the producers (their ``RIG_TYPES``),
#: never a record field: ``projected`` draws its silhouette (the plane's
#: ``silhouette.draw``), ``horizon`` keeps it as its march's fallback. Every
#: plane of either carries its horizon map.
RIG_TYPES: Tuple[str, ...] = ("projected", "horizon")
#: How a plane's source shines: from its position, or along one direction.
SOURCE_TYPES: Tuple[str, ...] = ("point", "directional")

_Vec3 = Tuple[float, float, float]
_Vec4 = Tuple[float, float, float, float]


class _ShadowRecordInternal:
    """Field checks the declarations below share."""

    @staticmethod
    def positive(value: Any) -> List[str]:
        """A length a reader divides by: a number over zero."""
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        ):
            return []
        return [f"must be a number over 0, got {value!r}"]


@dataclass
class ShadowPlaneAtlas(SchemaSpec):
    """Where a plane's silhouette sits in the shared silhouette atlas."""

    TYPED = True

    texture: str = _field(help="The atlas image's file name.", required=True)
    rect: _Vec4 = _field(
        help=(
            "The plane's tile in the atlas, [scale_u, scale_v, offset_u, "
            "offset_v] (uv' = uv * scale + offset), origin bottom-left: the "
            "bounds the quad's UVs already address."
        ),
        required=True,
    )


@dataclass
class ShadowHorizonLayout(SchemaSpec):
    """A horizon map's layout: the footprint it covers and how its one image
    is tiled (pythontk ``HeightFieldMap.to_rgba``)."""

    TYPED = True

    size: int = _field(
        help=(
            "Footprint pixels per side, S (a power of two); the image is S tall "
            "and S x (spans + 2) wide."
        ),
        required=True,
    )
    spans: int = _field(help="Solid spans kept per pixel column, K.", required=True)
    bounds: _Vec4 = _field(
        help=(
            "The footprint the map covers, [a0, a1, b0, b1] along frame_a and "
            "frame_b from the contact node, in meters."
        ),
        required=True,
    )
    height_scale: float = _field(
        help=(
            "The height above the ground a 16-bit channel value of 65535 "
            "stands for, in meters."
        ),
        required=True,
    )
    frame_a: _Vec3 = _field(
        help=(
            "The footprint's first horizontal axis, a unit vector in the "
            "contact node's local frame as exported (FBX/glTF axes, +Y up)."
        ),
        required=True,
    )
    frame_b: _Vec3 = _field(
        help="The footprint's second horizontal axis, a unit vector in the same frame.",
        required=True,
    )


@dataclass
class ShadowPlaneHorizon(ShadowHorizonLayout):
    """A plane's height-field shadow map, by file name, and where it sits in
    its image."""

    texture: str = _field(
        help="The map image's file name: the shared horizon atlas once packed.",
        required=True,
    )
    rect: _Vec4 = _field(
        help=(
            "The map's exact rect in its image (never inset), [scale_u, "
            "scale_v, offset_u, offset_v], origin bottom-left."
        ),
        required=True,
    )


@dataclass
class ShadowPlaneSilhouette(SchemaSpec):
    """A plane's projected silhouette: the shadow drawn for one source
    position, re-placed as the source moves -- an extension, read by the
    GLB's readers alone."""

    TYPED = True

    texture: str = _field(
        help="The file name of the plane's own silhouette image (the shadow in its alpha).",
        required=True,
    )
    atlas: ShadowPlaneAtlas = _field(
        help=(
            "Where the silhouette sits in the shared silhouette atlas; absent "
            "when the plane is not packed."
        ),
        nested=ShadowPlaneAtlas,
    )
    draw: bool = _field(
        help=(
            "Whether a reader holding the silhouette draws it (true), or "
            "draws the horizon and keeps the silhouette as the fallback where "
            "it cannot march (false): the rig's authored choice."
        ),
        required=True,
        default=True,
    )


@dataclass
class ShadowPlane(SchemaSpec):
    """One shadow plane of the record: its nodes, its horizon map,
    the placement's inputs (pythontk ``ShadowProjection.model``) and its
    fade's terms (``ShadowProjection.fade``)."""

    TYPED = True

    name: str = _field(
        help="The plane mesh node's name, namespace included: a label.",
        required=True,
    )
    name_id: str = _field(help="The id the plane carries in the file; absent: the file does not hold it.")
    source: str = _field(
        help=(
            "The name of the node the shadow is cast from, or an empty string "
            "when it has none."
        ),
        required=True,
        default="",
    )
    source_id: str = _field(help="The id the source carries in the file; absent: the file does not hold it.")
    contact: str = _field(
        help=(
            "The name of the node the shadow is anchored to, at the footprint's "
            "center on the target's underside, or an empty string when it has none."
        ),
        required=True,
        default="",
    )
    contact_id: str = _field(help="The id the contact carries in the file; absent: the file does not hold it.")
    intensity: float = _field(
        help="The shadow's overall darkness, 0 to 1: the fade's ceiling.",
        required=True,
        default=1.0,
    )
    source_type: str = _field(
        help=(
            "point: the source shines from its position; directional: along "
            "one direction, wherever it stands (a sun)."
        ),
        required=True,
        choices=SOURCE_TYPES,
        default=SOURCE_TYPES[0],
    )
    source_size: float = _field(
        help=(
            "A positional source's diameter, in meters, which softens the "
            "shadow's edge (0 for a sharp edge, and for a directional source)."
        ),
        required=True,
        default=0.0,
    )
    source_angle: float = _field(
        help=(
            "A directional source's angular diameter, in radians (0 for a "
            "sharp edge, and for a positional source)."
        ),
        required=True,
        default=0.0,
    )
    follow_source: bool = _field(
        help=(
            "Whether a runtime re-places the plane from its source and contact "
            "every frame (both must resolve); false plays the imported animation."
        ),
        required=True,
        default=False,
    )
    ground: float = _field(
        help="The ground plane's height along the up axis, in meters.",
        required=True,
        default=0.0,
    )
    # radius and height default as ShadowProjection.model's own parameters do.
    radius: float = _field(
        help=(
            "The target's footprint radius (half its footprint's diagonal), in "
            "meters."
        ),
        required=True,
        default=0.5,
    )
    height: float = _field(
        help="The target's height above its contact, in meters.",
        required=True,
        default=1.0,
    )
    max_stretch: float = _field(
        help=(
            "The cap on the shadow's length past the target, in target heights "
            "(6 is the length a sun 9.5 degrees up casts)."
        ),
        required=True,
        default=ShadowProjection.DEFAULT_MAX_STRETCH,
    )
    canvas: _Vec4 = _field(
        help=(
            "Where the quad's edges sit around the projected shadow, [u0, u1, "
            "w0, w1]: u1 the far edge in top-disk radii past where the "
            "target's top lands, u0 the near edge as a fraction of that far "
            "edge's distance from the anchor, w0 and w1 the sides as fractions "
            "of the shadow's width -- what a follow_source placement spans, "
            "and the edges the silhouette was drawn to."
        ),
        required=True,
        default_factory=lambda: list(ShadowConformance.CANVAS),
    )
    falloff_power: float = _field(
        help=(
            "How fast the shadow lightens as it stretches past its footprint: "
            "the fade's exponent on the stretch."
        ),
        required=True,
        default=ShadowProjection.DEFAULT_FALLOFF_POWER,
    )
    # Twice the default height: the rigs' own default (2 x the target's height).
    fade_height: float = _field(
        help=(
            "The target's rise above the ground at which its shadow has faded "
            "out, in meters."
        ),
        required=True,
        default=2.0,
    )
    source_ramp: float = _field(
        help=(
            "The source's height over the contact at which the shadow is all "
            "in, in meters: the fade ramps in from none with the source at "
            "the contact's height (0.01, one centimeter, as every rig writes "
            "it); over 0."
        ),
        required=True,
        default=0.01,
        validate=_ShadowRecordInternal.positive,
    )
    horizon: ShadowPlaneHorizon = _field(
        help="The height-field map the plane's shadow is marched from.",
        required=True,
        nested=ShadowPlaneHorizon,
    )
    silhouette: ShadowPlaneSilhouette = _field(
        help=(
            "The plane's projected silhouette; absent when it has none. A "
            "reader without it draws the horizon."
        ),
        nested=ShadowPlaneSilhouette,
        readers=("glb",),
    )


@dataclass
class ShadowRecord(SchemaSpec):
    """The ``shadows`` record's payload: the export's shadow planes, every
    length in meters, +Y up (the frame)."""

    TYPED = True
    #: The rigs' types (:data:`RIG_TYPES`), on the root-exposed class the DCC
    #: rigs read them from (``ptk.ShadowRecord.RIG_TYPES``). A class constant,
    #: never a field: it carries no annotation.
    RIG_TYPES = RIG_TYPES
    #: How far over its ground a plane's quad sits, in meters (0.1 mm): what
    #: keeps it off the ground it lies on, whatever unit the scene was saved
    #: in. Quoted by the record's placement text; every rig and reader lifts
    #: by it.
    GROUND_LIFT = 0.0001
    #: The source's rise over the contact the fade ramps in over, in meters
    #: (one centimeter): what every rig writes as a plane's ``source_ramp``.
    SOURCE_RAMP = 0.01
    #: The source a rig makes where none is named; its name is left out of
    #: the rig's (:meth:`rig_base`).
    SOURCE_NAME = "shadow_source"
    # What a rig stamps on its plane, by name: saved data, never renamed.
    #: Its type (:attr:`RIG_TYPES`), and whether a runtime places the plane.
    TYPE = "shadowRigType"
    FOLLOW = "followSource"
    #: What it was built to: the model's constants, each a length but the
    #: plane's own unit size.
    MEASURED = (
        "groundHeight",
        "basePlaneSize",
        "objectHeight",
        "footprintRadius",
        "sourceSize",
    )
    #: Links to what casts it, by place, for a host that holds their names under
    #: the older ``shadowRigTargets``, which a released reader takes for names.
    TARGET_LINKS = "shadowRigTargetLinks"
    #: The canvas its silhouette covers (``ShadowProjection.fractions``).
    CANVAS = ("canvasU0", "canvasU1", "canvasW0", "canvasW1")
    #: What it was drawn from (``ShadowProjection.source_bearing``), of
    #: (``layout_key``), and whether the targets' descendants cast.
    BEARING = ("silhouetteBearingX", "silhouetteBearingY", "silhouetteBearingZ")
    DISTANCE = "silhouetteDistance"
    LAYOUT = "silhouetteLayout"
    RECURSIVE = "silhouetteRecursive"
    #: Its horizon map's layout; the footprint it covers in the contact's
    #: frame and the height a 16-bit value of 65535 stands for, the map's own
    #: scale, apart from the live ``maxStretch``; and what it was baked from
    #: (``ShadowHorizon.bake_key``).
    HORIZON_LAYOUT = ("horizonSize", "horizonSpans", "horizonLevels")
    HORIZON_EXTENT = (
        "horizonBoundsA0",
        "horizonBoundsA1",
        "horizonBoundsB0",
        "horizonBoundsB1",
        "horizonHeightScale",
    )
    HORIZON_KEY = "horizonHash"
    #: What each image it reads held as it was drawn for it, by file name in lower
    #: case (JSON, ``{name: digest}``): it goes where the plane goes, so a scene
    #: whose records know nothing of an image can tell one that changed since.
    IMAGE_HASHES = "imageHashes"

    version: int = _field(
        help=(
            "The record's schema version (SceneRecords.SHADOWS.version); a "
            "reader reads the version it knows and refuses any other -- a "
            "version 3 record (lengths in a unit of its own, a ramp counted "
            "in it) is exported again."
        ),
        required=True,
    )
    planes: List[ShadowPlane] = _field(
        help="The export's shadow planes, one entry each.",
        required=True,
        nested=[ShadowPlane],
        default_factory=list,
    )

    @staticmethod
    def fade(
        plane: Dict[str, Any],
        unit_scale: float,
        contact: Optional[Sequence[float]] = None,
        light: Optional[Sequence[float]] = None,
        *,
        direction: Optional[Sequence[float]] = None,
        up: int = 1,
    ) -> float:
        """The fade one plane of the record draws with its contact at
        *contact* and its source at *light* (or shining along *direction*):
        ``ShadowProjection.fade`` over the plane's terms, which are meters --
        what each reader evaluates every frame. A plane whose contact or
        source does not resolve (*contact* None, or neither *light* nor
        *direction*) draws at its intensity.

        Parameters:
            plane: One entry of the record's ``planes`` (its lengths meters).
            unit_scale: Meters per unit of *contact* and *light*, as a host
                reads them in its own unit; 1.0 for points in meters.
            contact, light: Points, *up* vertical.
            direction: The way a directional source shines (any length).
            up: The vertical axis of the points (1 Y-up, 2 Z-up).

        Returns:
            The fade, ``0 <= fade <= intensity``.
        """
        intensity = float(plane.get("intensity", 1.0))
        if contact is None or (light is None and direction is None):
            return intensity
        m = float(unit_scale)
        height = float(plane.get("height", 1.0))
        return ShadowProjection.fade(
            [float(v) * m for v in contact],
            None if light is None else [float(v) * m for v in light],
            float(plane.get("ground", 0.0)),
            float(plane.get("radius", 0.5)),
            height,
            up=up,
            direction=direction,
            max_stretch=float(
                plane.get("max_stretch", ShadowProjection.DEFAULT_MAX_STRETCH)
            ),
            intensity=intensity,
            falloff_power=float(
                plane.get("falloff_power", ShadowProjection.DEFAULT_FALLOFF_POWER)
            ),
            fade_height=float(plane.get("fade_height", 2.0 * height)),
            source_ramp=float(plane.get("source_ramp", ShadowRecord.SOURCE_RAMP)),
        )

    @staticmethod
    def dials(height: float) -> Dict[str, Tuple[float, float, Optional[float]]]:
        """The stamps a person tunes a shadow with, ``{name: (value, least,
        most)}`` (*most* None: no cap), as made for a target *height* tall."""
        return {
            "shadowIntensity": (1.0, 0.0, 1.0),
            "falloffPower": (ShadowProjection.DEFAULT_FALLOFF_POWER, 0.0, 5.0),
            # The reach's cap, in target heights.
            "maxStretch": (ShadowProjection.DEFAULT_MAX_STRETCH, 0.0, 20.0),
            # The rise off the ground at which the shadow has faded out.
            "fadeHeight": (max(2.0 * height, 0.001), 0.0, None),
        }

    @classmethod
    def stamps(cls) -> Set[str]:
        """Every stamp every rig leaves on its plane, by name: what a plane
        detached from its rig sheds."""
        tiles = ShadowAtlas.KINDS.values()
        return {
            *cls.dials(0.0),
            *cls.MEASURED,
            *cls.CANVAS,
            *cls.BEARING,
            *cls.HORIZON_LAYOUT,
            *cls.HORIZON_EXTENT,
            *(cls.TYPE, cls.FOLLOW, cls.DISTANCE, cls.LAYOUT, cls.RECURSIVE),
            *(cls.HORIZON_KEY, cls.IMAGE_HASHES),
            *(name for tile in tiles for name in (*tile.rect, *tile.pixels)),
            *(name for tile in tiles for name in (tile.texture, tile.atlas)),
        }

    @classmethod
    def rig_base(
        cls, targets: Sequence[str], source: str, taken: Callable[[str], bool]
    ) -> str:
        """The name every node, material and image of a new rig starts with:
        its target's, or ``combined`` for several; then the source's, unless it
        is the default one, so two sources on one target build two planes; then
        the first number that is free. A rig built on a base in use took the
        older one's nodes and drew over its image.

        Parameters:
            targets: The targets' names.
            source: The source's name, empty for the default.
            taken: Whether the scene holds a node of a name.
        """
        base = targets[0] if len(targets) == 1 else "combined"
        if source and source != cls.SOURCE_NAME:
            base = f"{base}_{source}"
        unique, number = base, 0
        while taken(f"{unique}_shadow_grp"):
            number += 1
            unique = f"{base}{number}"
        return unique

    @staticmethod
    def is_rig_group(name: str) -> bool:
        """Whether *name* is that of a rig's group, or of a copy of one, which a
        host numbers (``Box_shadow_grp``, ``Box_shadow_grp1``)."""
        return bool(re.search(r"_shadow_grp[.\d]*$", name))

    @classmethod
    def rig_type(cls, read: StampReader) -> str:
        """The rig type of the plane *read* reads, one of :attr:`RIG_TYPES`:
        the first for a plane made before the stamp."""
        value = read(cls.TYPE, "")
        return value if value in cls.RIG_TYPES else cls.RIG_TYPES[0]

    @classmethod
    def plane(
        cls,
        read: StampReader,
        *,
        name: str,
        source: str = "",
        contact: str = "",
        directional: bool = False,
        texture: str = "",
        unit_scale: float = 1.0,
        horizon: Optional[Dict[str, Any]] = None,
        paths: Optional[Mapping[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        """One plane's entry of the record (:class:`ShadowPlane`), off the
        stamps its rig left on it: the one builder every rig's
        ``plane_record`` calls.

        Parameters:
            read: The host's read of a stamp of the plane.
            name, source, contact: Its nodes' names, empty for none.
            directional: Whether the source shines along one direction.
            texture: The plane's own silhouette image, empty for none.
            unit_scale: Meters per unit of the stamps' lengths.
            horizon: Its horizon map's block (:meth:`horizon`), left out while
                nothing is baked.
            paths: What it states beside those names
                (``SceneStoreBase.record_paths``).
        """

        def number(stamp: str, default: float, digits: int = 6) -> float:
            return round(float(read(stamp, default)), digits)

        def meters(stamp: str, default: float = 0.0) -> float:
            # To the nanometer: a centimeter rig keeps its stamps' precision.
            return round(float(read(stamp, default)) * unit_scale, 9)

        dials = cls.dials(float(read("objectHeight", 0.0)))
        out = {
            "name": name,
            "intensity": number("shadowIntensity", dials["shadowIntensity"][0], 4),
            "source": source,
            "source_type": "directional" if directional else "point",
            # A positional source's size is a length; a directional one's, its angle.
            "source_size": 0.0 if directional else meters("sourceSize"),
            "source_angle": number("sourceSize", 0.0) if directional else 0.0,
            "follow_source": bool(read(cls.FOLLOW, True)),
            "contact": contact,
            "ground": meters("groundHeight"),
            "radius": meters("footprintRadius"),
            "height": meters("objectHeight"),
            "max_stretch": number("maxStretch", dials["maxStretch"][0]),
            "falloff_power": number("falloffPower", dials["falloffPower"][0]),
            "fade_height": meters("fadeHeight", dials["fadeHeight"][0]),
            "source_ramp": cls.SOURCE_RAMP,
            "canvas": [number(*edge) for edge in zip(cls.CANVAS, ShadowConformance.CANVAS)],
        }
        out.update(paths or {})
        if horizon:
            out["horizon"] = horizon
        tile = ShadowAtlas.KINDS["projected"]
        silhouette = cls.silhouette(
            texture,
            cls.rig_type(read) == "projected",
            atlas=tile.atlas_of(read),
            atlas_rect=tile.rect_of(read),
        )
        if silhouette:
            out["silhouette"] = silhouette
        return out

    @classmethod
    def horizon(
        cls, read: StampReader, unit_scale: float, frame: Sequence[Sequence[float]]
    ) -> Dict[str, Any]:
        """A plane's ``horizon`` (:class:`ShadowPlaneHorizon`) off the stamps
        of its bake (:meth:`horizon_stamps`); ``{}`` for one not baked yet.

        Parameters:
            read: The host's read of a stamp of the plane.
            unit_scale: Meters per unit the map was baked in.
            frame: The contact's two horizontal axes, in the exporter's axes.
        """
        from pythontk.geo_utils.shadow_horizon import ShadowHorizon

        tile = ShadowAtlas.KINDS["horizon"]
        texture = read(tile.texture, "")
        if not texture:
            return {}
        size, spans, _levels = (int(read(name, 0) or 0) for name in cls.HORIZON_LAYOUT)
        *bounds, height = (
            float(read(name, 0.0) or 0.0) * unit_scale for name in cls.HORIZON_EXTENT
        )
        return ShadowHorizon.record(
            texture=tile.atlas_of(read) or texture,
            size=size,
            spans=spans,
            bounds=bounds,
            height_scale=height,
            frame_a=frame[0],
            frame_b=frame[1],
            rect=tile.rect_of(read),
        )

    @classmethod
    def horizon_stamps(
        cls, read: StampReader, texture: str, baked: Any, key: str
    ) -> Dict[str, Any]:
        """The stamps, by name, of a plane whose horizon map *baked* (a
        ``HeightFieldMap``) was written to *texture* under *key*
        (``ShadowHorizon.bake_key``). A plane with no rect yet (*read*) takes
        the whole image; a packed one keeps its own."""
        tile = ShadowAtlas.KINDS["horizon"]
        extent = (*baked.bounds, baked.height_scale)
        layout = (baked.size, baked.spans, baked.levels)
        out = {
            tile.texture: FileDependencies.file_name(texture),
            **{name: int(value) for name, value in zip(cls.HORIZON_LAYOUT, layout)},
            **{name: float(value) for name, value in zip(cls.HORIZON_EXTENT, extent)},
            cls.HORIZON_KEY: str(key),
        }
        if read(tile.rect[0]) is None:
            out.update(zip(tile.rect, ShadowAtlas.WHOLE))
        return out

    @staticmethod
    def silhouette(
        texture: str,
        draw: bool,
        atlas: str = "",
        atlas_rect: Sequence[float] = (1.0, 1.0, 0.0, 0.0),
    ) -> Dict[str, Any]:
        """A plane's ``silhouette`` (:class:`ShadowPlaneSilhouette`), built
        once for both rigs' ``plane_record``, as ``ShadowHorizon.record``
        builds its ``horizon``.

        Parameters:
            texture: The silhouette image's path or file name; empty when the
                plane has none.
            draw: Whether a reader holding it draws it: the rig's type is
                ``projected``.
            atlas: The silhouette atlas's file name while the plane is packed.
            atlas_rect: Its tile in that atlas, ``(su, sv, ou, ov)``.

        Returns:
            The block, or ``{}`` for a plane with no silhouette image.
        """
        name = FileDependencies.file_name(texture)
        if not name:
            return {}
        out: Dict[str, Any] = {"texture": name, "draw": bool(draw)}
        if atlas:
            out["atlas"] = {
                "texture": str(atlas),
                "rect": [round(float(v), 6) for v in atlas_rect],
            }
        return out

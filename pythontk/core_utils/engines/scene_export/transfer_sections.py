# !/usr/bin/python
# coding=utf-8
"""What each section of a hand-off holds: the transfer's document, declared.

:class:`TransferSections` has a field per section :class:`~pythontk.HandoffManifest`
declares. A section a codec encodes is that codec's shape, declared beside it
and pointed to here; one a host's writer fills by itself is declared here. It
sits with the codecs, above the document: the document knows a section's word,
owner and version, and never what it holds.

It is a writer's check: :meth:`TransferSections.problems` lists what a document
holds otherwise, and the data-shape guard pins each section's shape to its
version. A receiver asks neither: it goes by the versions.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Union

from pythontk.core_utils.engines.lighting.light_transfer import LightEntry
from pythontk.core_utils.engines.rig_graph.rig_machinery import RigMachinery
from pythontk.core_utils.engines.rig_graph.rig_transfer import RigSection
from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.shots.shot_transfer import ShotsSection
from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.core_utils.schema_spec import SchemaSpec
from pythontk.math_utils.key_curve import KeyCurveData

__all__ = ["TransferSections"]

_field = SchemaSpec.spec_field
#: What a transform with no geometry is, where a host tells the two apart.
_NODE_TYPES = ("locator", "group")


@dataclass
class EmptyEntry(SchemaSpec):
    """What one Empty was."""

    TYPED = True

    name: str = _field(help="The Empty, as the carrier names it.", required=True)
    display_type: str = _field(help="How its scene draws it (``PLAIN_AXES``, ``ARROWS``...).", required=True)
    node_type: str = _field(
        help="What it stands for, where it arrived from a host that tells the two apart: ``transforms`` said so then.",
        key=HandoffManifest.NODE_TYPE_KEY,
        choices=_NODE_TYPES,
    )


@dataclass
class CurveEntry(SchemaSpec):
    """A transform whose curves lie around its origin."""

    TYPED = True

    size: float = _field(help="How far they reach from it, in the source's units.", required=True)
    look: str = _field(help="What they draw. Absent: neither of these.", choices=("cube", "circle"))


@dataclass
class WorldEntry(SchemaSpec):
    """The source's world: an environment image, or one color."""

    TYPED = True

    name: str = _field(help="Its name in the source.", required=True)
    strength: float = _field(help="What its light is multiplied by.", required=True)
    center: Tuple[float, float, float] = _field(
        help="The direction its image's center faces, in the source's world axes.", required=True
    )
    axis_up: str = _field(help="Which of those axes is up.", choices=("Y", "Z"), required=True)
    hdri: str = _field(help="The image's file.")
    color: Tuple[float, float, float] = _field(help="Its color, where it has no image.")


@dataclass
class ClockEntry(SchemaSpec):
    """The source's time setup, every time in its frames."""

    TYPED = True

    fps: float = _field(help="Frames a second.", required=True)
    frame_start: float = _field(help="The playback range's first frame.", required=True)
    frame_end: float = _field(help="Its last.", required=True)
    anim_start: float = _field(help="The scene range's first frame.", required=True)
    anim_end: float = _field(help="Its last.", required=True)
    frame_current: float = _field(help="The frame it was sent on.", required=True)


@dataclass
class SourceEntry(SchemaSpec):
    """What a sender's own file does not say of itself."""

    TYPED = True

    path: str = _field(
        default="", help="The scene it was taken from: what that keeps relative is found from there. Empty for one never saved."
    )
    unsent: List[str] = _field(
        default_factory=list, help="The path of each node that came along only to be read, with all below it: none of them arrives."
    )


@dataclass
class BakeLightmapEntry(SchemaSpec):
    """What a bake on the receiving side must know of the scene's lightmap
    setup, the objects spelled as the receiver names them."""

    TYPED = True

    exclude: List[str] = _field(help="The scene's Exclude set.")
    claims: Dict[str, List[str]] = _field(help="The objects that claim each map, by the map's name.")


@dataclass
class TransferSections(SchemaSpec):
    """The sections of a hand-off's document, each under its name. All are
    optional: a payload is whole without any."""

    TYPED = True

    materials: List[MaterialReading] = _field(
        help="Each material the carrier cannot express whole, for the receiver to rebuild natively. One whose images "
        "never resolved is listed too, so it is a named warning and not silent gray."
    )
    scene_materials: List[str] = _field(
        help="Every material of the source scene by name, so a receiver can claim those its importer renamed."
    )
    empties: List[EmptyEntry] = _field(
        help="What each Empty was: a locator or a group, for a file that shows every one alike."
    )
    transforms: Dict[str, Literal[_NODE_TYPES]] = _field(
        help="Which of the two each transform with no geometry was, by name: the same, going the other way."
    )
    curves: Dict[str, CurveEntry] = _field(
        help="Each transform whose curves lie around its origin (a rig's control), by name, for a receiver "
        "that reads no curve: it draws the control's Empty at that reach."
    )
    visibility: Dict[str, Union[Literal[0], List[Tuple[float, float]]]] = _field(
        help="Show and hide the payload does not state, by node: 0 where it is hidden throughout, by itself and not "
        "with what hangs under it, or ``[frame, 1 or 0]`` keys a writer leaves out."
    )
    keys: Dict[str, Dict[str, KeyCurveData]] = _field(
        help="Each hand-set transform curve whole, by node and channel (one of ``HandoffManifest.KEY_FAMILIES``, "
        "``translateX``), in the source's units, where the payload states none of them."
    )
    lights: List[LightEntry] = _field(help="The source's lights, each a light statement and its node's path.")
    world: WorldEntry = _field(help="The source's world or sky dome.")
    scene: ClockEntry = _field(help="The source's rate, ranges and current frame.")
    source: SourceEntry = _field(help="Where the sender's own file was taken from, and what of it was not sent.")
    shots: ShotsSection = _field(
        help="The source's shot store, its render-effect channels and its audio clips. Landed last: it names objects "
        "and curves every other section may replace."
    )
    rig: RigSection = _field(help="The source rig's logic, and what its build is measured against.")
    machinery: Dict[str, Literal[RigMachinery.KINDS]] = _field(
        help="The rig apparatus a bake leaves inert, each node's kind by node: the receiver drops it. The sender "
        "never deletes it, since a route may still sample the motion it makes."
    )
    records: Dict[str, Any] = _field(
        help="The portable scene records (``SceneRecords``), by key. Each payload is its record's own, at that "
        "record's version, with its objects and files spelled as the carrier spells them."
    )
    lightmap: BakeLightmapEntry = _field(
        help="The bake's own section, riding the payload it sends; no landing reads it."
    )

    @classmethod
    def problems(cls, document: Optional[Mapping[str, Any]]) -> List[str]:
        """Each way *document* (a :class:`~pythontk.HandoffManifest`'s, or its
        sections alone) breaks what is declared here, said where it is
        (``lights[0].light: ...``): a value of another type, a key missing, a
        key or a section nobody declared. A writer's check, for its tests."""
        own = (HandoffManifest.VERSION_KEY, HandoffManifest.VERSIONS_KEY)
        found = cls.validate({k: v for k, v in (document or {}).items() if k not in own})
        return found.errors + found.warnings

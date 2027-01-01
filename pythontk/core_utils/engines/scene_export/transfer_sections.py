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
from typing import Any, Dict, List, Mapping, Optional

from pythontk.core_utils.engines.lighting.light_transfer import LightEntry
from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.shots.shot_transfer import ShotsSection
from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.core_utils.schema_spec import SchemaSpec

__all__ = ["TransferSections"]

_field = SchemaSpec.spec_field


@dataclass
class ClockEntry(SchemaSpec):
    """The source's time setup, every time in its frames, its units, the size of its image and how its
    colors are managed."""

    TYPED = True

    fps: float = _field(help="Frames a second.", required=True)
    frame_start: float = _field(help="The playback range's first frame.", required=True)
    frame_end: float = _field(help="Its last.", required=True)
    anim_start: float = _field(help="The scene range's first frame.", required=True)
    anim_end: float = _field(help="Its last.", required=True)
    frame_current: float = _field(help="The frame it was sent on.", required=True)
    linear_unit: Optional[str] = _field(
        help="The unit of length the scene is worked in (``ptk.SceneUnit``); None where nobody chose one. No number is stated in it."
    )
    angular_unit: Optional[str] = _field(help="The unit of a turn it is worked in, likewise.")
    image_size: Optional[str] = _field(help="The size of the image it is rendered at (``ptk.SceneImage``); None where nobody chose one.")
    color_management: Optional[Dict[str, Any]] = _field(
        help="How its colors are managed, by the names of the app that does, only what a new scene of its holds otherwise "
        "(``ptk.SceneColors``); None where nobody chose. The numbers of a color are stated by it."
    )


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
    lights: List[LightEntry] = _field(help="The source's lights, each a light statement and its node's path.")
    scene: ClockEntry = _field(help="The source's rate, ranges and current frame, its units, the size of its image and how its colors are managed.")
    source: SourceEntry = _field(help="Where the sender's own file was taken from, and what of it was not sent.")
    shots: ShotsSection = _field(
        help="The source's shot store, its render-effect channels and its audio clips. Landed last: it names objects "
        "and curves every other section may replace."
    )
    records: Dict[str, Any] = _field(
        help="The portable scene records (``SceneRecords``), by key. Each payload is its record's own, at that "
        "record's version, with its objects and files spelled as the carrier spells them."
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

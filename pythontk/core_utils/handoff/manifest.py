# !/usr/bin/python
# coding=utf-8
"""The hand-off manifest -- what a payload has no form for.

An app-to-app transfer is one file, the payload (a ``.ma``, Maya's own text).
What a scene holds is read there, all of it: its nodes, its materials, its
lights, its clock, its shots and its other records.  The document a payload
carries says only what no scene says of itself: the scene it was taken from,
and what came along unsent (:attr:`HandoffManifest.SOURCE`).

The sections are the shape a scene's other facts are handed over in: what a
reader found in the file (``ptk.MaReading.manifest``) and a landing takes.

The transfer rides it on the generic :class:`~pythontk.Sidecar`, as a
document of its own: this class gives the sidecar the transfer's template
(:attr:`HandoffManifest.SPEC`: its key, versions and sections) and reads and
writes through it, never the other way.  It is the transfer's contract, in
one place: the section vocabulary, the template, the order a receiver lands
the sections in (:attr:`HandoffManifest.LANDING`) and the calls that bind the
template (:meth:`HandoffManifest.read`, :meth:`HandoffManifest.build`, ...),
each returning a ``ptk.Sidecar``.

**A section's contents stay opaque here.**  This class knows that ``shots`` is
a section and nothing about what a shot is: the codec that owns it does
(:class:`~pythontk.ShotTransfer` for ``shots``, the rig graph engine for
``rig``), and what every section holds is declared beside the codecs, a field
each (:class:`~pythontk.TransferSections`).  Adding a section is a constant and
a declaration here, its field there and a codec of its own; it is never a
change to this class's logic.

Replaying a manifest is :meth:`HandoffManifest.plan`; see
:class:`~pythontk.ManifestPlan`.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

from pythontk.core_utils.handoff.manifest_plan import ManifestPlan, OnError
from pythontk.core_utils.sidecar.sidecar import Sidecar
from pythontk.core_utils.sidecar.sidecar_section import SidecarSection
from pythontk.core_utils.sidecar.sidecar_spec import SidecarSpec

__all__ = ["HandoffManifest"]


class HandoffManifest:
    """The transfer's document: its vocabulary, its sidecar template and the
    calls that bind it.  Not instantiated: a manifest is a ``ptk.Sidecar``
    read or built by :attr:`SPEC`.
    """

    #: The document's name in the payload's head: the one older releases read,
    #: so a reader of one finds it and refuses it by its version rather than
    #: reading a payload without one.
    KEY = "transfer"
    #: Appended to the payload's own path where the document lies beside it.
    SUFFIX = ".manifest.json"
    #: The sidecar's keys of a document's own, beside its sections.
    VERSION_KEY = Sidecar.VERSION_KEY
    VERSIONS_KEY = Sidecar.VERSIONS_KEY

    # ------------------------------------------------------------ document keys
    #: The document's version every producer writes: its frame (its key, the
    #: sections' versions under :attr:`VERSIONS_KEY`), each section's shape
    #: being its own version (:attr:`SPEC`).
    #: 3: a :attr:`MATERIALS` entry is a ``MaterialReading`` and what binds it
    #: (``MaterialReading.entry``), where it listed files and a channel for some.
    #: 4: a reading states its shader's values (``props``), so a conversion
    #: cached before it did is no answer for one asked now.
    #: 5: a :attr:`LIGHTS` entry is a light statement by its node's path
    #: (:class:`~pythontk.LightTransfer`), where it held Blender's watts.
    #: 6: hand-set keys ride whole in ``keys`` (each curve's keys,
    #: tangents, steps and infinity), where ``stepped_keys`` listed only the
    #: frames that step.
    #: 7: a sidecar: each section states its own version (:attr:`VERSIONS_KEY`),
    #: and a section that changes moves its own alone.
    #: 8: a ``.ma`` holds it too, in comment lines at its top.
    #: 9: what the file states is read from the file alone: no section restates
    #: its empties, transforms, curves, visibility, keys, world, rig or apparatus.
    VERSION = 9
    #: The oldest version this reader still reads.  A hand-off is written and
    #: read in one transfer, so both sides run one release: an older document
    #: states no section's version, and is refused rather than read as this
    #: one.  A document of any other number is refused (``Sidecar.refused``).
    OLDEST = 9
    #: The release whose writer writes :attr:`OLDEST`, and each section's
    #: oldest: an older hand-off's cure, on the sending side (``Sidecar.refused``).
    OLDEST_RELEASE = "pythontk 0.33.0"

    # ---------------------------------------------------------------- sections
    # What each holds is declared in ``ptk.TransferSections``, a field each.
    #: Each material as its record, which the receiver builds in its own shader.
    MATERIALS = "materials"
    #: Every material name in the source scene, beyond the rebuilt ones.
    SCENE_MATERIALS = "scene_materials"
    #: The type mark: the custom property a Blender Empty keeps the Maya node type it was
    #: made of in (``locator`` / ``group``), and the field of a sender's ``empties``
    #: statement that carries it (``ptk.MaLanding``).  Not a section.
    NODE_TYPE_KEY = "maya_node_type"
    #: The source's lights (:class:`~pythontk.LightTransfer`): written into the file, which
    #: is the one place they are stated, and read of it for the host that builds them.
    LIGHTS = "lights"
    #: The source's time setup -- fps, ranges, current frame.
    SCENE = "scene"
    #: What a sender's own file does not say of itself: the scene it was taken from, and
    #: the nodes that came along only because something sent reads them.  Read by the
    #: file's reader; no landing does.
    SOURCE = "source"
    #: The source's shot store, encoded by :class:`~pythontk.ShotTransfer`.
    #: Replayed last, because its memberships and ledger claims name objects
    #: and curves every other section may have replaced or re-keyed.
    SHOTS = "shots"
    #: The scene records that cross a hand-off -- every ``SceneRecords`` record
    #: declared ``portable`` that names no section of its own (the shot store
    #: keeps :attr:`SHOTS`).  Written and read by
    #: :class:`~pythontk.RecordTransfer`, so a new portable record crosses with
    #: no change here or in either bridge.
    RECORDS = "records"

    #: Each section, its owner and the version its shape is at.  A section's vocabulary is
    #: declared with it (``words``); the data-shape guard pins each, and what
    #: it holds (``ptk.TransferSections``), to its version.
    _SECTIONS: Tuple[SidecarSection, ...] = (
        # 2: how a map is tiled (``uv``); 3: on which UV set; 4: no second name in a
        # carrier: the file holds the material's own; 5: the names a person gave a map's
        # nodes (``names``) and what binds the material to its surfaces (``group``); 6: the
        # point a map is turned about (``about``), the map whose placement it shares
        # (``shares``), and what its image is scaled and offset by (``tint``); 7: the
        # numbered images one is of, and which shows when (``sequence``).
        SidecarSection(MATERIALS, "transfer", version=7),
        SidecarSection(SCENE_MATERIALS, "transfer"),
        # 2: where a light points is its node's own turn, which the file states.
        SidecarSection(LIGHTS, "transfer", version=2),
        # 2: the units the scene is worked in (``linear_unit``, ``angular_unit``); 3: the
        # size of its image (``image_size``); 4: how its colors are managed (``color_management``).
        SidecarSection(SCENE, "transfer", version=4),
        SidecarSection(SOURCE, "transfer"),
        SidecarSection(SHOTS, "transfer"),
        SidecarSection(RECORDS, "transfer"),
    )
    #: Every section name above, for validation and for tests that pin the
    #: vocabulary.  Not an application order -- that is :attr:`LANDING`.
    SECTIONS = tuple(section.name for section in _SECTIONS)
    #: The template the sidecar reads and writes the document by.
    SPEC = SidecarSpec(
        KEY,
        sections=_SECTIONS,
        version=VERSION,
        oldest=OLDEST,
        release=OLDEST_RELEASE,
        suffix=SUFFIX,
        title="The hand-off's manifest",
        resend="export the hand-off again",
    )

    #: The order every receiver lands a hand-off in, by stage, each after what
    #: it reads; :meth:`plan` runs each step in its stage's place, so the two
    #: receivers cannot land one payload in two orders (each once had a step
    #: before what it read: a rig before the attribute keys it reads, a rig on
    #: a light's node before the light's build replaced that node).
    LANDING = (
        # the payload, and its file format's own repairs, in the receiver's order
        "import",
        # the source's rate and range: every timed step below lands on it
        "clock",
        # a light's build replaces the node it arrived as: before anything
        # attaches to that node
        "lights",
        # built on the final nodes, checked on the source's clock
        "rig",
        # the bake's apparatus, once the rig reads none of it
        "machinery",
        # the source's hand-set keys put back, then the reducer thins a bake
        "keys",
        # memberships and claims name what the steps above left
        "records",
    )

    # ------------------------------------------------- the template, bound
    @classmethod
    def read(cls, payload_path: str) -> Sidecar:
        """The manifest *payload_path* carries (``Sidecar.read`` by :attr:`SPEC`)."""
        return Sidecar.read(payload_path, cls.SPEC)

    @classmethod
    def of(cls, source: Any) -> Sidecar:
        """*source* as a manifest (``Sidecar.of`` by :attr:`SPEC`): a manifest
        as it stands, a mapping's sections, the one a payload carries, an
        empty one for ``None``."""
        return Sidecar.of(source, cls.SPEC)

    @classmethod
    def build(cls, **sections: Any) -> Sidecar:
        """A manifest of *sections* (``Sidecar.build`` by :attr:`SPEC`)."""
        return Sidecar.build(cls.SPEC, **sections)

    @classmethod
    def path_for(cls, payload_path: str) -> str:
        """Where a manifest of *payload_path* lies when it lies beside it."""
        return Sidecar.path_for(payload_path, cls.SPEC)

    # ----------------------------------------------------------------- replaying
    @classmethod
    def plan(
        cls,
        manifest: Optional[Mapping],
        *,
        on_error: Optional[OnError] = None,
        cancel_prefix: Optional[str] = None,
    ) -> ManifestPlan:
        """A :class:`~pythontk.ManifestPlan` gated on *manifest*'s sections
        and ordered by :attr:`LANDING`: each step names its stage.

        Parameters:
            manifest: The manifest whose sections gate the steps.
            on_error: ``on_error(label, exception)`` for ``best_effort`` steps.
            cancel_prefix: Lead of the stop message, so a consumer keeps its wording.
        """
        return ManifestPlan(manifest, on_error=on_error, cancel_prefix=cancel_prefix, order=cls.LANDING)

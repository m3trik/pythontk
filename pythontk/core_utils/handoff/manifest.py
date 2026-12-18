# !/usr/bin/python
# coding=utf-8
"""The hand-off manifest -- what a payload has no form for.

An app-to-app transfer is one file, the payload (a ``.ma``, Maya's own text,
or the ``.fbx`` a glTF is converted to).  Whatever its format holds is read
there; the manifest holds what the format has no place for: from Blender, its
shots, its records and what only Blender states of a rig; from a glTF, also
which material wore which texture and which objects shared one mesh.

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
    #: 6: hand-set keys ride whole in :attr:`KEYS` (each curve's keys,
    #: tangents, steps and infinity), where ``stepped_keys`` listed only the
    #: frames that step.
    #: 7: a sidecar: each section states its own version (:attr:`VERSIONS_KEY`),
    #: and a section that changes moves its own alone.
    #: 8: a ``.ma`` holds it too, in comment lines at its top.
    VERSION = 8
    #: The oldest version this reader still reads.  A hand-off is written and
    #: read in one transfer, so both sides run one release: an older document
    #: states no section's version, and is refused rather than read as this
    #: one.  A document of any other number is refused (``Sidecar.refused``).
    OLDEST = 7
    #: The release whose writer writes :attr:`OLDEST`, and each section's
    #: oldest: an older hand-off's cure, on the sending side (``Sidecar.refused``).
    OLDEST_RELEASE = "pythontk 0.32.0"

    # ---------------------------------------------------------------- sections
    # What each holds is declared in ``ptk.TransferSections``, a field each.
    #: The materials the carrier could not express, rebuilt natively.
    MATERIALS = "materials"
    #: Every material name in the source scene, beyond the rebuilt ones.
    SCENE_MATERIALS = "scene_materials"
    #: What each Empty was.
    EMPTIES = "empties"
    #: An :attr:`EMPTIES` entry's field naming the Maya node type the Empty
    #: stands for (``locator`` / ``group``), and the custom property the Blender
    #: side keeps it in on the Empty: stamped from :attr:`TRANSFORMS` on
    #: arrival, sent back from there.  Not a section.
    NODE_TYPE_KEY = "maya_node_type"
    #: Maya group / locator identity for the Empties going the other way.
    TRANSFORMS = "transforms"
    #: How far each rig control's curves reach, and whether they draw a cube or
    #: a ring, for an importer that reads none.
    CURVES = "curves"
    #: Show / hide the payload does not state.  What the file states is read
    #: there, by every import.
    VISIBILITY = "visibility"
    #: Each hand-set transform curve whole, where the payload states no keys.
    #: A writer that samples motion leaves an importer a key on every frame;
    #: the receiver puts the curves back by :meth:`~pythontk.KeyCurve.land`.
    KEYS = "keys"
    #: A :attr:`KEYS` channel is a family and one of its axes: a transform's
    #: ``translate``, ``rotate`` or ``scale`` on ``X``, ``Y`` or ``Z``, or a
    #: turn the source states as a ``quaternion``, whose parts no receiver's
    #: turn has: a receiver refits its rotation at their keys.
    KEY_FAMILIES = {"translate": "XYZ", "rotate": "XYZ", "scale": "XYZ", "quaternion": "WXYZ"}
    #: The source's lights, built by the receiving host's adapter
    #: (:class:`~pythontk.LightTransfer`).
    LIGHTS = "lights"
    #: The source's world / environment (HDRI, sky dome).
    WORLD = "world"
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
    #: The source rig's logic, owned by the rig-graph engine
    #: (:class:`~pythontk.RigTransfer`).
    RIG = "rig"
    #: The rig apparatus a bake leaves INERT.  A carrier ships every node as an
    #: object, so without this a baked rig arrives twice over -- its motion in
    #: keys, and the whole apparatus that used to produce that motion,
    #: selectable, drawn and driving nothing.  Named by the producer and dropped
    #: by the consumer, never deleted at the source, which is a person's open
    #: scene on a send.  Both halves of
    #: that judgment are :class:`~pythontk.RigMachinery`; a producer contributes
    #: what each node IS, a consumer what arrived.
    MACHINERY = "machinery"
    #: The scene records that cross a hand-off -- every ``SceneRecords`` record
    #: declared ``portable`` that names no section of its own (the shot store
    #: keeps :attr:`SHOTS`).  Written and read by
    #: :class:`~pythontk.RecordTransfer`, so a new portable record crosses with
    #: no change here or in either bridge.
    RECORDS = "records"
    #: What a bake on the receiving side must know of the scene's lightmap
    #: setup.  The bake's own section, riding the payload it sends; no landing
    #: reads it.
    LIGHTMAP = "lightmap"

    #: Each section, its owner and the version its shape is at: the
    #: transfer's, and the bake's it carries.  A section's vocabulary is
    #: declared with it (``words``); the data-shape guard pins each, and what
    #: it holds (``ptk.TransferSections``), to its version.
    _SECTIONS: Tuple[SidecarSection, ...] = (
        # 2: how a map is tiled (``uv``); 3: on which UV set; 4: no second name in a
        # carrier: the file holds the material's own.
        SidecarSection(MATERIALS, "transfer", version=4),
        SidecarSection(SCENE_MATERIALS, "transfer"),
        SidecarSection(EMPTIES, "transfer", words={"node_type": NODE_TYPE_KEY}),
        SidecarSection(TRANSFORMS, "transfer"),
        SidecarSection(CURVES, "transfer", version=3),  # 2: a control's ``look``; 3: declared
        SidecarSection(VISIBILITY, "transfer"),
        SidecarSection(KEYS, "transfer", words={"families": KEY_FAMILIES}),
        # 2: where a light points is its node's own turn, which the file states.
        SidecarSection(LIGHTS, "transfer", version=2),
        SidecarSection(WORLD, "transfer"),
        SidecarSection(SCENE, "transfer"),
        SidecarSection(SOURCE, "transfer"),
        SidecarSection(SHOTS, "transfer"),
        SidecarSection(RIG, "transfer"),
        SidecarSection(MACHINERY, "transfer"),
        SidecarSection(RECORDS, "transfer"),
        SidecarSection(LIGHTMAP, "bake"),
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
        # the payload, and the carrier's own repairs, in the receiver's order
        "import",
        # the source's rate and range: every timed step below lands on it
        "clock",
        # what the sender's screen does not show, hidden: a record's claim may name it
        "visibility",
        # a light's build replaces the node it arrived as: before anything
        # attaches to that node
        "lights",
        # custom-attribute keys (the shots section's channels): a rig record
        # may read one
        "channels",
        # built on the final nodes, checked on the source's clock
        "rig",
        # the bake's apparatus, once the rig reads none of it
        "machinery",
        # the source's hand-set keys put back, then the reducer thins a bake
        "keys",
        # memberships and claims name what the steps above left
        "records",
    )

    @classmethod
    def key_channel(cls, channel: str) -> Optional[Tuple[str, int]]:
        """``(family, axis)`` of a :attr:`KEYS` channel, a quaternion's under
        ``rotate`` after a turn's three axes (``quaternionW`` is
        ``("rotate", 3)``); None outside :attr:`KEY_FAMILIES`."""
        for family, axes in cls.KEY_FAMILIES.items():
            if channel.startswith(family) and len(channel) == len(family) + 1 and channel[-1] in axes:
                if family == "quaternion":
                    return "rotate", 3 + axes.index(channel[-1])
                return family, axes.index(channel[-1])
        return None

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
    def fold(cls, payload_path: str) -> Sidecar:
        """Put a manifest lying beside *payload_path* inside it (``Sidecar.fold``
        by :attr:`SPEC`)."""
        return Sidecar.fold(payload_path, cls.SPEC)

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

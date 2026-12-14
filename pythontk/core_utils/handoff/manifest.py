# !/usr/bin/python
# coding=utf-8
"""The hand-off manifest -- what an FBX or USD payload has no form for.

An app-to-app transfer is one file, the payload (``.fbx`` / ``.usd*``).  Its
format holds the geometry and the animation; the manifest, a JSON document at
the file's head, holds everything the format has no place for -- which material
wore which texture, which Empty was a group and which a locator, which objects
shared one mesh, the source's clock, its lights, its shots, its rig.

**It rides inside the payload**, where the delivery note does: an FBX's header
(``FbxMedia.set_document``), a USD layer's ``customLayerData``
(``UsdLayers.set_document``).  Both are read past by every importer, so nothing
of it lands in the receiving scene, and a payload moved or kept is whole.  A
producer with no pythontk (a conversion's child script on a bare host) writes
``<payload>.manifest.json`` beside it, and its parent puts that inside
(:meth:`fold`); :meth:`read` still reads one it finds beside a payload that
holds none.

This class is the manifest's contract, in one place: where it rides, the
version, the section vocabulary and the read/write rules.

**A section's contents stay opaque.**  This class knows that ``shots`` is a
section and nothing about what a shot is -- that belongs to the codec that owns
it (:class:`~pythontk.ShotTransfer` for ``shots``, the rig graph engine for
``rig``).  Adding a section is a constant here plus a codec of its own; it is
never a change to this class's logic.

**Reading is tolerant, by design.**  A missing or malformed manifest yields an
empty one rather than an exception, because a payload whose geometry landed
must not be lost to a damaged JSON file; :attr:`unreadable` separates "damaged"
from "a producer with nothing to say" so the caller can warn about the one that
matters, and a section whose *absence* would leave the scene structurally wrong
(the instance replay) enforces that itself.

The instance was built to be a drop-in for the plain ``dict`` the appliers used
to pass around -- it is a ``Mapping``, so ``manifest.get("rig")``,
``manifest["rig"]``, ``"rig" in manifest`` and ``dict(manifest)`` all behave --
which is what lets a consumer adopt it one applier at a time.

Replaying a manifest is :meth:`plan`; see :class:`~pythontk.ManifestPlan`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from copy import deepcopy
from importlib import import_module
from typing import Any, Dict, Iterator, Optional

from pythontk.core_utils.handoff.manifest_plan import ManifestPlan, OnError
from pythontk.file_utils._file_utils import FileUtils

__all__ = ["HandoffManifest"]


class _HandoffManifestInternal(Mapping):
    """Mapping plumbing and internal helpers for :class:`HandoffManifest`."""

    #: Sentinel telling "the reader could not use this file" apart from a sidecar
    #: that legitimately holds ``null`` -- both of which a plain default hides.
    _UNREAD = object()

    _data: Dict[str, Any]
    _path: Optional[str]
    _unreadable: bool

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        sections = ", ".join(sorted(self._data)) or "empty"
        return f"{type(self).__name__}({sections})"

    @classmethod
    def _payload_of(cls, path: str) -> str:
        """The payload *path* names, itself or by its sidecar."""
        path = str(path)
        return path[: -len(cls.SUFFIX)] if path.endswith(cls.SUFFIX) else path

    @classmethod
    def _holder(cls, payload: str) -> Any:
        """What reads and writes a document in *payload* (:attr:`HOLDERS`),
        ``None`` where its format has none."""
        name = cls.HOLDERS.get(os.path.splitext(payload)[1].lower())
        if name is None or not os.path.isfile(payload):
            return None
        return getattr(import_module("pythontk"), name)

    @classmethod
    def _inside(cls, payload: str) -> Any:
        """The document *payload* holds, ``None`` where it holds none (or is no
        file of its format), :attr:`_UNREAD` where this interpreter cannot tell."""
        holder = cls._holder(payload)
        try:
            return holder.document(payload, cls.KEY) if holder else None
        except (OSError, ValueError):
            return None
        except RuntimeError:  # no USD library here
            return cls._UNREAD

    def _put_inside(self, payload: str) -> bool:
        """Write the document into *payload*; False where it cannot hold one."""
        holder = self._holder(payload)
        try:
            return holder is not None and holder.set_document(payload, self.KEY, self._data) is not False
        except (OSError, ValueError, RuntimeError):
            return False

    @staticmethod
    def _as_dict(loaded: Any) -> Dict[str, Any]:
        """*loaded* when it is a JSON object, else ``{}`` -- a list or a scalar
        is a sidecar written by something else and carries no section.

        Any ``Mapping`` counts, so building one manifest from another (or from
        anything dict-like an applier holds) keeps the sections rather than
        silently emptying them.
        """
        return dict(loaded) if isinstance(loaded, Mapping) else {}


class HandoffManifest(_HandoffManifestInternal):
    """The document an app-to-app transfer's payload carries at its head.

    Parameters:
        data: The document's sections.  Non-object input is treated as empty.
        path: Where it was read from / will be written to, when known.
        unreadable: A document was there and could not be used, or nothing here can
            say whether one is (:attr:`unreadable`).
    """

    #: The document's name in the payload's head.
    KEY = "transfer"
    #: Appended to the payload's own path: the sidecar's whole naming rule.
    SUFFIX = ".manifest.json"
    #: What reads and writes the document in a payload of each format
    #: (``document(path, key)``, ``set_document(path, key, data)``), by its name
    #: at the package's root: a format is a row here, loaded when one is opened.
    HOLDERS: Dict[str, str] = {
        ".fbx": "FbxMedia",
        ".usd": "UsdLayers",
        ".usda": "UsdLayers",
        ".usdc": "UsdLayers",
        ".usdz": "UsdLayers",
    }

    # ------------------------------------------------------------ document keys
    #: Key of the document's schema version.  Every producer writes
    #: :attr:`VERSION`, whatever its carrier: a reader may therefore treat this as
    #: naming the SCHEMA, which is what a version is for.
    #:
    #: It did not always.  Until 2026-09-17 the FBX route wrote ``1`` and the USD
    #: route ``2`` although nothing about the document differed except that only
    #: the USD route carries :attr:`INSTANCES`, so the number named the CARRIER's
    #: dialect and a genuine schema change had no number left to turn.  What
    #: actually discriminates the instance spelling is :attr:`FORMAT_KEY`, and
    #: that is what the replay gates on now.
    VERSION_KEY = "version"
    #: The schema version every producer writes.  Bump this when the DOCUMENT
    #: changes shape in a way a reader must branch on -- not when a carrier gains
    #: a section, which :meth:`carries` already answers without a number.
    #: 3: a :attr:`MATERIALS` entry is a ``MaterialReading`` and what binds it
    #: (``MaterialReading.entry``), where it listed files and a channel for some.
    #: 4: a reading states its shader's values (``props``), so a conversion
    #: cached before it did is no answer for one asked now.
    #: 5: a :attr:`LIGHTS` entry is a light statement by its node's path
    #: (:class:`~pythontk.LightTransfer`), where it held Blender's watts.
    VERSION = 5
    #: The oldest version this reader still reads.  A hand-off is written and
    #: read in one transfer, so both sides run one release: a version 4 light
    #: section would build in the wrong units, and is refused with the rest.
    #: A document of any other number is refused (:attr:`refused`).
    OLDEST = 5
    #: The release whose writer writes :attr:`OLDEST`: an older hand-off's
    #: cure, on the sending side (:attr:`refused`).
    OLDEST_RELEASE = "pythontk 0.29.0"
    #: Key naming which side wrote the instance groups, and therefore how their
    #: members are spelled -- :attr:`FORMAT_NAMES` or :attr:`FORMAT_PATHS`.  The
    #: instance replay's real discriminator, and the only thing that ever was: a
    #: Maya producer spells a member as a DAG path, a Blender one as a name, and
    #: replaying one as the other matches nothing.  Written only by a producer
    #: that writes :attr:`INSTANCES`; a document without them has nothing to
    #: spell.
    FORMAT_KEY = "format"

    #: Instance-group spelling written by a Blender-side producer.
    FORMAT_NAMES = "names"
    #: Instance-group spelling written by a Maya-side producer.
    FORMAT_PATHS = "paths"

    # ---------------------------------------------------------------- sections
    #: Per-material texture records the carrier could not express -- the entries
    #: the consumer rebuilds natively.  File-less entries travel too, so a
    #: material whose images never resolved surfaces as a *named* warning
    #: instead of silently gray (or pink) geometry.
    MATERIALS = "materials"
    #: Every material name in the source scene, beyond the textured entries, so a
    #: consumer can claim the ones a carrier renamed on import.
    SCENE_MATERIALS = "scene_materials"
    #: ``{material: [shading group, ...]}`` -- the Maya-side assignment map a USD
    #: stage flattens away.
    SHADING_GROUPS = "shading_groups"
    #: ``[{name, display_type}, ...]`` -- what each Empty *was*.  Every FBX null
    #: imports as a Maya locator and every USD Xform as a shapeless transform, so
    #: the author's intent has to travel beside the carrier.
    EMPTIES = "empties"
    #: An :attr:`EMPTIES` entry's field naming the Maya node type the Empty
    #: stands for (``locator`` / ``group``), and the custom property the Blender
    #: side keeps it in on the Empty: stamped from :attr:`TRANSFORMS` on
    #: arrival, sent back from there.  Not a section.
    NODE_TYPE_KEY = "maya_node_type"
    #: ``{node: type}`` -- Maya group / locator identity for the Empties going the
    #: other way.
    TRANSFORMS = "transforms"
    #: Groups of objects that shared one mesh.  Both exporters write flat, so
    #: without this a scene of linked duplicates lands as N independent shapes:
    #: a scene that renders correctly and only betrays itself when an artist
    #: edits one "instance" and its siblings do not follow.  Spelled per
    #: :attr:`FORMAT_KEY`.
    INSTANCES = "instances"
    #: Show / hide the carrier drops, ``{node: [[frame, 1 or 0], ...]}``: FBX
    #: carries the curve and an importer discards it. A number in place of the
    #: keys is an object hidden (0) throughout, by itself and not with what
    #: hangs under it: its exporter writes no hidden object where it stands, so
    #: all are shown for the write and these are hidden again on arrival.
    VISIBILITY = "visibility"
    #: ``{node: {channel: [frames]}}`` -- the keys whose out side is a step
    #: (Maya ``step``, Blender ``CONSTANT``), *channel* a transform family
    #: (``translate`` / ``rotate`` / ``scale``) or a custom attribute.  FBX
    #: carries the key, but Blender's importer makes every key LINEAR, so a
    #: hold arrived as a ramp to the next key.
    STEPPED_KEYS = "stepped_keys"
    #: The source's lights, each a light statement keyed by its node's path,
    #: built by the receiving host's adapter: :class:`~pythontk.LightTransfer`
    #: owns the entry.
    LIGHTS = "lights"
    #: The source's world / environment record (HDRI, sky dome).
    WORLD = "world"
    #: ``{mesh: method}`` -- each skinned mesh's skinning method, so a
    #: dual-quaternion skin does not silently arrive linear.
    SKINS = "skins"
    #: A :attr:`SKINS` method, by the index Maya's ``skinCluster.skinningMethod``
    #: stores: the UsdSkel tokens (``weightBlended`` is Maya's own third). What
    #: every Maya-side producer writes and a consumer reads. Not a section.
    SKINNING_METHODS = {0: "classicLinear", 1: "dualQuaternion", 2: "weightBlended"}
    #: The joint hierarchy the export-time skin flatten removes; neither carrier
    #: stores a bone length, and the flatten is what breaks the one an importer
    #: would otherwise infer.
    BONES = "bones"
    #: The source's time setup -- fps, ranges, current frame.
    SCENE = "scene"
    #: The source's shot store, encoded by :class:`~pythontk.ShotTransfer`:
    #: shots, markers, locked gaps, the edit ledger, render-effect channels and
    #: audio clips.  Replayed last, because its memberships and ledger claims
    #: name objects and curves every other section may have replaced or re-keyed.
    SHOTS = "shots"
    #: The source rig's logic -- the extracted graph, its plan against the
    #: consumer's capability, and the world-space samples the build is verified
    #: against.  Owned by the rig-graph engine.
    RIG = "rig"
    #: ``{node: kind}`` -- the rig apparatus a bake leaves INERT: constraint
    #: nodes, IK handles, control curves, up-vector locators, the groups that
    #: hold only those and joints nothing content is skinned to.  A carrier ships
    #: every node as an object, so without this a baked rig arrives twice over --
    #: its motion in keys, and the whole apparatus that used to produce that
    #: motion, selectable, drawn and driving nothing.  Named by the producer and
    #: dropped by the consumer, never deleted at the source: one route bakes
    #: before it writes and the other samples the live scene, so removing a
    #: constraint there would remove the motion it was about to record.  Both
    #: halves of that judgment are :class:`~pythontk.RigMachinery`; a producer
    #: contributes what each node IS, a consumer what arrived.
    MACHINERY = "machinery"
    #: The scene records that cross a hand-off, keyed by record
    #: (``{"emissive_groups": {...}}``) -- every ``SceneRecords`` record
    #: declared ``portable`` that names no section of its own (the shot store
    #: keeps :attr:`SHOTS`).  Written and read by
    #: :class:`~pythontk.RecordTransfer`, so a new portable record crosses with
    #: no change here or in either bridge.
    RECORDS = "records"

    #: Every section name above, for validation and for tests that pin the
    #: vocabulary.  Not an application order -- that is each consumer's plan.
    SECTIONS = (
        MATERIALS,
        SCENE_MATERIALS,
        SHADING_GROUPS,
        EMPTIES,
        TRANSFORMS,
        INSTANCES,
        VISIBILITY,
        STEPPED_KEYS,
        LIGHTS,
        WORLD,
        SKINS,
        BONES,
        SCENE,
        SHOTS,
        RIG,
        MACHINERY,
        RECORDS,
    )

    def __init__(
        self,
        data: Any = None,
        *,
        path: Optional[str] = None,
        unreadable: bool = False,
    ) -> None:
        self._data = self._as_dict(data)
        self._path = str(path) if path else None
        self._unreadable = bool(unreadable)

    # ------------------------------------------------------------------ reading
    @classmethod
    def path_for(cls, payload_path: str) -> str:
        """Where a sidecar of *payload_path* lies (see the module docstring for
        who writes one).

        Idempotent: a path that already names the sidecar is returned unchanged,
        so a caller holding either one can pass it without checking which.
        """
        path = str(payload_path)
        return path if path.endswith(cls.SUFFIX) else path + cls.SUFFIX

    @classmethod
    def read(cls, payload_path: str) -> "HandoffManifest":
        """The manifest of *payload_path* (the payload's path or its sidecar's):
        the one inside it, else the one beside it.

        Never raises: an absent, unreadable or non-object document yields an empty
        manifest, because a payload whose geometry already landed must not be
        lost to a damaged JSON file.  :attr:`unreadable` separates the two cases
        a caller would report differently, and a section whose absence would
        leave the scene structurally wrong enforces that itself.
        """
        payload = cls._payload_of(payload_path)
        loaded, path = cls._inside(payload), payload
        if loaded is None or loaded is cls._UNREAD:
            path = cls.path_for(payload)
            if not os.path.isfile(path):
                # Absent is not damaged: a producer with nothing to say.
                return cls(path=payload, unreadable=loaded is cls._UNREAD)
            loaded = FileUtils.read_json(path, default=cls._UNREAD)
        if loaded is cls._UNREAD:
            return cls(path=path, unreadable=True)
        manifest = cls(loaded, path=path)
        if manifest.refused:
            # Its number alone: what it holds is in a shape this reader does not know.
            return cls({cls.VERSION_KEY: manifest.version}, path=path, unreadable=True)
        return manifest

    @classmethod
    def of(cls, source: Any) -> "HandoffManifest":
        """*source* as a manifest, for what takes either: a manifest as it
        stands, a mapping's sections, the one the payload at a path carries
        (:meth:`read`), an empty one for ``None``."""
        if isinstance(source, cls):
            return source
        if isinstance(source, Mapping) or not source:
            return cls(source)
        return cls.read(source)

    @property
    def path(self) -> Optional[str]:
        """Where this manifest was read from, or ``None`` when built in memory."""
        return self._path

    @property
    def payload_path(self) -> Optional[str]:
        """The payload this manifest describes -- :attr:`path` less :attr:`SUFFIX`."""
        return self._payload_of(self._path) if self._path else None

    @property
    def present(self) -> bool:
        """Whether the payload carries a document, readable or not: what a
        route whose payload is wrong without one refuses on."""
        return self._unreadable or bool(self._data)

    @property
    def data(self) -> Dict[str, Any]:
        """A deep copy of the document; mutating it never reaches the manifest.

        Deep rather than shallow because a section is a list or a dict: with a
        shallow copy an applier that sorted or filtered a section in place would
        edit the manifest every later step still reads.  Read a section you do
        not intend to change through ``manifest[section]`` instead.
        """
        return deepcopy(self._data)

    @property
    def unreadable(self) -> bool:
        """Whether a document was there and could not be used.

        An absent one is not a failure -- it is a producer with nothing to
        say -- and leaves this ``False``.  ``True`` means it was there but
        damaged or of another version, which is worth a warning at the
        call site: the import will otherwise proceed silently without any of the
        fidelity the producer meant to send.
        """
        return self._unreadable

    @property
    def version(self) -> Any:
        """The document's :attr:`VERSION` value, or ``None``."""
        return self._data.get(self.VERSION_KEY)

    @property
    def refused(self) -> Optional[str]:
        """Why this reader does not read the document, naming both numbers and
        the side that must change, or ``None``: its :attr:`version` is not
        one from :attr:`OLDEST` to :attr:`VERSION`.  A whole number above
        :attr:`VERSION` was sent by a newer toolkit, so this side updates; any
        other (below :attr:`OLDEST`, sent by an older toolkit, or no whole
        number) is sent again by :attr:`OLDEST_RELEASE` or later, as a
        delivery's reader refuses a record (``SceneRecords.accepted``).
        :meth:`read` then returns the number alone, marked :attr:`unreadable`.
        A document that states no version is read: one written by hand
        says none.
        """
        version = self.version
        if version is None:
            return None
        whole = type(version) is int
        if whole and self.OLDEST <= version <= self.VERSION:
            return None
        stated = (
            f"The hand-off's manifest is version {version!r}, and this reader reads "
            f"versions {self.OLDEST} to {self.VERSION}"
        )
        if whole and version > self.VERSION:
            return f"{stated}: it was sent by a newer toolkit; update the toolkit on this side."
        older = "it was sent by an older toolkit; " if whole else ""
        return f"{stated}: {older}export the hand-off again with {self.OLDEST_RELEASE} or later."

    @property
    def format(self) -> Any:
        """The document's :attr:`FORMAT_KEY` value, or ``None``."""
        return self._data.get(self.FORMAT_KEY)

    def carries(self, section: str) -> bool:
        """Whether *section* arrived with something worth replaying.

        Truthiness, not presence: every producer writes "absent means nothing to
        say", so a section that arrived empty asks for the same no-op as one that
        never arrived.  :class:`~pythontk.ManifestPlan` gates its steps by the
        same rule.
        """
        return bool(self._data.get(section))

    # ------------------------------------------------------------------ writing
    @classmethod
    def build(cls, **sections: Any) -> "HandoffManifest":
        """A manifest of *sections*, dropping the ones given as ``None``.

        ``None`` is the "nothing to say" value and is omitted, so the reader's
        truthiness gate and the writer's intent agree.  Anything else is kept
        verbatim -- including an empty list, which is a producer saying "I looked
        and there are none", a distinction the USD route depends on to tell no
        instances from a lost manifest.
        """
        return cls({k: v for k, v in sections.items() if v is not None})

    def write(self, path: Optional[str] = None, *, indent: Optional[int] = 1) -> str:
        """Put the document inside its payload; return the path written.

        Atomically either way, so a reader sees either the old file or the
        complete new one: a truncated document would read as no section, a
        silently unfaithful import rather than a failed one.  Where the payload
        cannot hold it -- it is not there yet, it is a package, or it is no
        binary FBX or USD layer this interpreter can write -- it lies beside it,
        so nothing is lost.

        Parameters:
            path: The payload's path or the sidecar's; defaults to :attr:`path`.
            indent: JSON indent of a document written beside its payload.

        Raises:
            ValueError: No *path* given and none known.
        """
        target = path or self._path
        if not target:
            raise ValueError("No path given and this manifest has none.")
        payload, beside = self._payload_of(target), self.path_for(target)
        if self._put_inside(payload):
            if os.path.isfile(beside):
                os.remove(beside)  # an earlier write's, superseded
            self._path = payload
        else:
            FileUtils.write_json(beside, self._data, indent=indent)
            self._path = beside
        return self._path

    @classmethod
    def fold(cls, payload_path: str) -> "HandoffManifest":
        """Put a document lying beside *payload_path* inside it, for the parent
        of a producer that could only write one there; the manifest as the
        payload then carries it.  A damaged one is left where it lies."""
        payload = cls._payload_of(payload_path)
        beside = cls.path_for(payload)
        if os.path.isfile(beside):
            loaded = FileUtils.read_json(beside, default=cls._UNREAD)
            if loaded is not cls._UNREAD:
                cls(loaded).write(payload)
        return cls.read(payload)

    # ----------------------------------------------------------------- replaying
    def plan(
        self,
        *,
        on_error: Optional[OnError] = None,
        cancel_prefix: Optional[str] = None,
    ) -> ManifestPlan:
        """A :class:`~pythontk.ManifestPlan` gated on this manifest's sections.

        Parameters:
            on_error: ``on_error(label, exception)`` for ``best_effort`` steps.
            cancel_prefix: Lead of the stop message, so a consumer keeps its wording.
        """
        return ManifestPlan(self, on_error=on_error, cancel_prefix=cancel_prefix)

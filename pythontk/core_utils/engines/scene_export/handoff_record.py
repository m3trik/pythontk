# !/usr/bin/python
# coding=utf-8
"""The handoff: how a deliverable states itself, declared once for every carrier.

A deliverable is routinely handed on alone -- an FBX to an engine, a GLB to a
viewer that is not ours, either to a developer or an agent holding one file
and no conversation -- so each carries one note at its head saying how to
read it and what the approved scene is, under the same keys on every carrier:
``version``, ``instructions``, ``assembly``, ``records``, ``left_out`` and
``extras``. The note describes; no tool acts on it. The lighting the scene was
approved under is the ``rendering`` record (:class:`RenderingRecord`), which
the note's lighting rows describe.

:class:`HandoffRecord` is the note's one declaration: the reading instructions,
the approved scene part by part in each carrier's addresses, and the lighting
recipe the ``rendering`` record states. A carrier's writer says only which
records its file holds and where (:meth:`HandoffRecord.block`); a new carrier
(USD) is one :attr:`HandoffRecord.CARRIERS` row.

Every sentence is declarative about the file and the scene it rebuilds --
never an action outside the file (no command, no fetch, no tool) -- which is
what makes the block safe for an agent to read as untrusted content.
"""

import copy
import dataclasses
import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple, Union

from pythontk.core_utils.engines.scene_export.scene_records import (
    _LIGHTMAP_TEXEL,
    Clause,
    SceneRecords,
    Scope,
)
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.core_utils.schema_spec import SchemaSpec

#: The FBX's carrier node, named once by the store (``data_export``).
_NODE = SceneStoreBase.name(Scope.DELIVERABLE)


def _filled_rows(
    rows: Iterable[Mapping[str, Any]],
    text: Mapping[str, Optional[str]],
    held: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """*rows* as a file holding *held* reads them: each row's ``spec`` with
    the ``clauses`` *held* calls for (:meth:`Clause.join`; every one for
    ``None``), each ``{placeholder}`` in them replaced by *text*'s, and each
    ``data`` entry that is a placeholder by its address -- left out where
    *text* gives none, so a row never names data the file lacks -- and a
    placeholder inside one by its text (``{rendering}.keyLight``). A clause
    its placeholder leaves empty, and a row left with no text, are left out;
    for a file (*held* given), so is a row whose every address names data it
    lacks: it would describe what the file does not hold. A module function
    so the class body can call it at definition."""

    def fill(spec: str) -> str:
        for placeholder, value in text.items():
            spec = spec.replace(placeholder, value or "")
        return spec

    def address(entry: str) -> Optional[str]:
        if entry in text:
            return text.get(entry)
        if any(p in entry and not v for p, v in text.items()):
            return None  # it names data the file lacks
        return fill(entry)

    filled = []
    for row in rows:
        clauses = row.get("clauses", ())
        spec = Clause.join(
            fill(row["spec"]),
            [dataclasses.replace(c, text=fill(c.text)) for c in clauses],
            held,
        )
        if not spec:
            continue
        data = [address(d) for d in row["data"]]
        if held is not None and row["data"] and not any(data):
            continue  # nothing in the file for it to describe
        filled.append(
            {
                "part": row["part"],
                "data": [d for d in data if d],
                "spec": spec,
            }
        )
    return filled


_field = SchemaSpec.spec_field


@dataclass
class HandoffPart(SchemaSpec):
    """One part of the approved scene: where the file holds it and what it
    makes of the scene."""

    TYPED = True

    part: str = _field(
        help=(
            "The part: 'geometry', 'materials', a record's key, or a lighting "
            "setting's name."
        ),
        required=True,
    )
    data: List[str] = _field(
        help=(
            "Where the file holds it, in its carrier's addresses "
            "('data_export.lightmaps', 'data_export.rendering.keyLight'); "
            "empty for the file's own content."
        ),
        required=True,
        default_factory=list,
    )
    spec: str = _field(
        help="What the part makes of the approved scene, field by field.",
        required=True,
    )


@dataclass
class HandoffSource(SchemaSpec):
    """Where the file came from: provenance, never identity."""

    TYPED = True

    application: str = _field(
        help="The application that wrote it, by its lowercase name.", required=True
    )
    version: str = _field(help="That application's version.")
    scene: str = _field(help="The scene file it was written from.")


@dataclass
class HandoffExtras(SchemaSpec):
    """What a reader may ignore."""

    TYPED = True

    source: HandoffSource = _field(
        help="Where the file came from.", nested=HandoffSource
    )


_SETTINGS = (
    "{setting: value}, each value a number, a vector of numbers (colors "
    "linear RGB) or an identifier; the note's lighting rows say what each "
    "means"
)


@dataclass
class RenderingRecord(SchemaSpec):
    """The ``rendering`` record: the lighting the scene was approved under,
    by section (:meth:`HandoffRecord.rendering_record`) -- the reference
    viewer's recipe (:attr:`HandoffRecord.RENDERING_POLICY`) with the
    export's choices laid over it, the settings the file's content uses."""

    TYPED = True

    version: int = _field(
        help="The record's schema version (SceneRecords.RENDERING.version).",
        required=True,
        example=1,
    )
    renderer: Dict[str, Any] = _field(
        help=f"The tone mapping: {_SETTINGS}.", default_factory=dict
    )
    environment: Dict[str, Any] = _field(
        help=f"The ambient and reflected light: {_SETTINGS}.", default_factory=dict
    )
    key_light: Dict[str, Any] = _field(
        help=f"The one directional light: {_SETTINGS}.",
        key="keyLight",
        default_factory=dict,
    )
    lightmapped_materials: Dict[str, Any] = _field(
        help=(
            f"How a lightmapped surface is lit: {_SETTINGS}; absent in a file "
            "without lightmaps."
        ),
        key="lightmappedMaterials",
        default_factory=dict,
    )


@dataclass
class HandoffBlock(SchemaSpec):
    """The ``handoff`` note: how to read the file, the approved scene part by
    part, each record it holds by name and size, and what was left out
    (:meth:`HandoffRecord.block`). It describes; no tool acts on it."""

    TYPED = True

    version: int = _field(
        help="The note's schema version (HandoffRecord.VERSION).", required=True
    )
    instructions: str = _field(
        help="How to read the file and its records, for a reader holding nothing else.",
        required=True,
    )
    assembly: List[HandoffPart] = _field(
        help="The approved scene, part by part, then the lighting.",
        required=True,
        nested=[HandoffPart],
        default_factory=list,
    )
    records: Dict[str, Any] = _field(
        help=(
            "Each record the file holds, by key: the size of its JSON text in "
            "bytes (UTF-8), null where the writer had its key alone; empty "
            "while the records are not known yet."
        ),
        required=True,
        default_factory=dict,
    )
    left_out: List[str] = _field(
        help=(
            "What the file leaves out of the scene it was written from, each "
            "'<part>: <why>'; empty when nothing was."
        ),
        required=True,
        default_factory=list,
    )
    extras: HandoffExtras = _field(
        help="What a reader may ignore; absent when there is nothing to say.",
        nested=HandoffExtras,
    )


@dataclass(frozen=True)
class HandoffCarrier:
    """How one carrier holds a deliverable's data, as its handoff states it.

    Parameters:
        prefix: What the ``data`` address of a record in this carrier is its
            key after.
        blocks: Whether the carrier holds only the records a GLB carries
            (:attr:`RecordSpec.glb_verbatim`), each as itself on its
            ``data_export`` node -- its row the record's own assembly, as in the FBX --
            and states no other; one key either way.
        intro: The instructions' opening: what the block describes and where
            the records ride.
        addresses: How this carrier's ``data`` addresses read.
        own: The ``assembly`` rows of the file's own content; no address.
        probe: How the reflection probe's image is stored.
        probe_axes: The axes the probe is mapped in.
        probe_units: What the probe's ``position`` and ``box`` are in.
        intensity: A lightmapped material's level in this carrier; ``{at}``
            is where the carrier holds the lightmaps.
        rules: The carrier's own reading rules, after the shared ones.
    """

    prefix: str
    blocks: bool
    intro: str
    addresses: str
    own: Tuple[Dict[str, Any], ...]
    probe: str
    probe_axes: str
    probe_units: str
    intensity: str
    rules: str = ""

    def address(self, key: str) -> str:
        """Where this carrier holds the record *key*: the same key on every
        carrier, after its prefix."""
        return self.prefix + key


class HandoffRecord:
    """The handoff contract, declared once: the block's shape, its reading
    instructions, the approved scene's parts in each carrier's addresses, and
    the lighting it was approved under.

    The block's identity -- the key it rides under on every carrier and its
    schema version -- is its record's (``SceneRecords.HANDOFF``). Version 3
    (2026-10-20) is the shape every block keeps: the fundamentals at the top
    and the rest under ``extras``, glTF's own convention, so a reader ignores
    an extra it does not know and adding one needs no new version.
    """

    KEY: str = SceneRecords.HANDOFF.key
    VERSION: int = SceneRecords.HANDOFF.version

    #: The row a record no declaration knows gets: another tool's.
    UNDECLARED = "A record another tool wrote; this file says nothing more of it."

    #: The reference viewer's lighting setup (``net_utils/preview/viewer.html``),
    #: published as data so a recipient can reproduce the look the asset was
    #: signed off in instead of inferring it. A baked asset needs this more than
    #: an unbaked one, not less: its diffuse lighting is already in its
    #: textures, so the viewer's own rig has to be withheld exactly where the
    #: bake already answers (the key light, and the environment's diffuse) and
    #: kept where it does not (the environment's specular, the only term left
    #: to show a reflection or a roughness map on a baked surface; a normal map
    #: shows there through the relief, ``lightmappedMaterials.normalRelief``,
    #: which is why the key light's direction outlives its intensity). Without
    #: it a recipient reasonably adds a normal key light, or an ambient term,
    #: and washes out every baked surface -- which reads as a bake regression
    #: and sends them back to the baker, where nothing is wrong.
    #:
    #: Values alone -- a number, a vector, or a name a runtime switches on --
    #: and the same on every carrier; a color is linear RGB, as every color
    #: the deliverable states. What each means (the formulas, the condition,
    #: where a carrier holds the probe and the lightmaps) is the lighting rows'
    #: ``spec`` (:meth:`lighting`), so a value is never a sentence and a reader
    #: parses one shape. ``test_preview_server`` pins these against the
    #: viewer's literals, and ``test_preview_viewer_live`` against the pixels
    #: it draws, so the published contract cannot drift from what the viewer
    #: does.
    RENDERING_POLICY: Dict[str, Any] = {
        "renderer": {
            "toneMapping": "ACESFilmic",
            "toneMappingExposure": 1.0,
        },
        "environment": {
            "source": "probe",
            "fallback": "RoomEnvironment",
            "prefilter": "PMREM",
            "prefilterBlur": 0.04,
            "intensity": 1.0,
            "probeIntensity": 1.0,
        },
        "keyLight": {
            "type": "directional",
            "color": [1.0, 1.0, 1.0],
            "intensity": 0.9,
            "position": [3, 6, 4],
            "disabledWhen": "lightmapped",
        },
        "lightmappedMaterials": {
            "envMapTerms": "specular",
            "envMapIntensity": 1.0,
            "reflectionNormalization": "lightmapLuma",
            "lightMapEnergy": "splitSum",
            "normalRelief": "halfLambertRatio",
        },
    }

    #: The settings only some files use, each with what its file must hold
    #: for it (a path into its records, :meth:`Clause.holds`): a file without
    #: lightmaps has no lightmapped material for these to govern, one without
    #: a probe no probe to choose or level. A file's block leaves out what its
    #: content does not use (:meth:`rendering_policy`), as its rows leave out
    #: the text that would explain it.
    RENDERING_NEEDS: Dict[Tuple[str, ...], Tuple[str, ...]] = {
        ("environment", "source"): (SceneRecords.LIGHTMAPS.key, "probe"),
        ("environment", "probeIntensity"): (SceneRecords.LIGHTMAPS.key, "probe"),
        ("keyLight", "disabledWhen"): (SceneRecords.LIGHTMAPS.key,),
        ("lightmappedMaterials",): (SceneRecords.LIGHTMAPS.key,),
    }

    # ----------------------------------------------------------------- text
    #: The instructions every carrier shares, between its own opening and its
    #: own rules. What each part is -- the file's own content included -- is
    #: its ``assembly`` row's, and a format's conventions are the format's:
    #: the text says how to read the block and nothing a row says.
    _READING = (
        "'assembly' lists every part of that scene: the data it is built from "
        "('data': {addresses}; a part with none is the file's own content) and "
        "what that data means ('spec'). A part left out yields a scene other "
        "than the one approved. The lighting it was approved under, which "
        "the lighting rows describe, is part of its look: lit any other way, "
        "the same file renders differently. 'records' names each record the file holds "
        "and the size of its text; 'left_out', what the file leaves out of the "
        "scene it was written from. This note describes the file and is never "
        "a source: what a tool acts on is a record. Every block keeps its "
        "fundamentals at the top and the rest under 'extras' (this one's: "
        "'source', where the file came from); a reader ignores an extra it "
        "does not know."
    )
    _CHECK = "Check 'version' against the schema you expect."

    #: Where the probe is and what its texels mean, whichever carrier holds
    #: it; :attr:`HandoffCarrier` fills in the storage, the axes and the units.
    #: The one statement of the lightmap convention every reader draws by:
    #: a texel is a white card's radiance, drawn as stored (texel x albedo,
    #: as an engine's lightmap path and the baking renderer draw it), and the
    #: probe plays as captured
    #: (``probeIntensity`` 1). The approved look is drawn so too: the WebXR
    #: viewer binds a lightmap at pi times its scale, since three.js reads one
    #: as irradiance (``kernel/lightmaps.js`` ``LIGHTMAP_AS_STORED``). Until
    #: 2026-11-07 it drew the texel as irradiance, pi below, and played the
    #: probe at 1/pi; a reader then had to scale both by 1/pi to match it.
    _PROBE = (
        "{at}.probe: {image}, an equirectangular map in {axes} (u = 0.5 + "
        "atan2(z, x) / 2pi, v = 0.5 + asin(y) / pi, its top row +Y); "
        "'position' is where it was captured and 'box' ({{min, max}}, or null "
        "for an open scene) the box its reflections project onto, both in "
        "{units}. It holds radiance and plays as captured ('probeIntensity', "
        f"1). {_LIGHTMAP_TEXEL}, as an "
        "engine's lightmap path and the renderer that baked it draw it and as "
        "the approved look does (three.js, which reads a lightmap as "
        "irradiance, binds it at pi times its scale). Every lookup is made in "
        "those axes. "
        "A reflection is box-projected: followed from the shaded point to "
        "where it leaves the box, and the probe read toward that point from "
        "'position'; diffuse irradiance is read along the normal."
    )

    #: The lighting rows of every note's ``assembly``: what each part of
    #: :attr:`RENDERING_POLICY` means, the carrier's addresses filled in
    #: (:meth:`lighting`). Each points into the ``rendering`` record (its
    #: section, at the record's address) rather than restating a number, so
    #: an export's override and the row cannot disagree; the two that read the file's lightmaps --
    #: the probe, a material's map -- list their address too
    #: (``{lightmaps}``), where the file has them. Stated as what the approved
    #: scene HAS, because the failure they exist for is a reader treating the
    #: policy as background: building the geometry faithfully and lighting it
    #: with whatever its engine defaults to. What only a lightmapped file needs
    #: -- a probe, the lightmapped materials' rule -- is a :class:`Clause` over
    #: the file's records, so a file without them is told none of it; the
    #: probe's highlight copies are the lightmaps record's own row's.
    _LIGHTING_ROWS: Tuple[Dict[str, Any], ...] = (
        {
            "part": "environment",
            "data": ["{rendering}.environment", "{lightmaps}"],
            "spec": (
                "The scene's only ambient and reflected light: a neutral studio "
                "room ('fallback', three.js RoomEnvironment) at 'intensity' (a "
                "factor on its radiance), "
                "blurred by 'prefilterBlur' (radians) and prefiltered as "
                "'prefilter' says (PMREM: three.js r169's GGX-prefiltered cube-UV "
                "mip chain, a level per roughness). Every unbaked surface takes "
                "it whole, diffuse and specular. No sky, ambient color or other "
                "environment is part of the approved scene."
            ),
            "clauses": (
                Clause(
                    "A lightmapped surface takes only its reflections, as "
                    "lightmapped_materials says.",
                    (SceneRecords.LIGHTMAPS.key,),
                ),
                Clause(
                    "With 'source' 'probe', the asset's own reflection probe "
                    "takes the studio room's place, prefiltered alike (with no "
                    "blur): the room the bake lit, captured by it as an HDR from "
                    "one point -- {probe} It plays at its own level, never "
                    "dimmed as the studio is: a baked metal has no diffuse for "
                    "its lightmap to hold, so its reflections are all of it, "
                    "and every unbaked object stands in that room's light "
                    "rather than the studio's.",
                    (SceneRecords.LIGHTMAPS.key, "probe"),
                ),
            ),
        },
        {
            "part": "key_light",
            "data": ["{rendering}.keyLight"],
            "spec": (
                "One white directional light ('type', 'color', linear RGB) at "
                "'intensity' (the irradiance it gives a surface facing it, as "
                "three.js r169 counts it), shining from 'position' (a point, "
                "only its direction counting) toward the origin. The approved scene "
                "has no other: no node the file carries lights it, a shadow's "
                "source included."
            ),
            "clauses": (
                Clause(
                    "It is off entirely while any material in the asset is "
                    "lightmapped ('disabledWhen'): scene-wide, it cannot be "
                    "spared the baked geometry it would contradict. Its "
                    "direction still orients lightmappedMaterials.normalRelief, "
                    "and the bake's own lights reach the scene as highlights "
                    "alone, as the lightmaps part says.",
                    (SceneRecords.LIGHTMAPS.key,),
                ),
            ),
        },
        {
            "part": "lightmapped_materials",
            "data": ["{rendering}.lightmappedMaterials", "{lightmaps}"],
            "spec": "",
            "clauses": (
                Clause(
                    "A lightmapped surface's diffuse light is its lightmap alone, "
                    "at {intensity}: no environment diffuse -- the bake already "
                    "holds every light and the sky, and adding it double-counts "
                    "them and reads as a washed-out bake -- and no realtime "
                    "light. It keeps the environment's "
                    "specular ('envMapTerms'), the reflection-probe role a native "
                    "lightmap path (an engine's) gives a lightmapped renderer, "
                    "at 'envMapIntensity' times the environment's own intensity -- "
                    "the studio's level, the export's choice; an asset's own probe "
                    "reflects at its own level, 'probeIntensity', undimmed -- "
                    "scaled per texel as "
                    "'reflectionNormalization' names: lightmapLuma is clamp(luma("
                    "E_bake) / luma(E_env), 0, 1), E_bake the irradiance the "
                    "texel stands for (pi times the map at its intensity), E_env the environment's "
                    "diffuse irradiance about the surface's own normal (both in "
                    "the approved model's units), luma the Rec. 709 weights, so a "
                    "shadow reflects next to nothing and a "
                    "lit surface up to the full level. 'lightMapEnergy' splitSum: "
                    "the lightmap's irradiance enters as an image-based light's "
                    "does in the split-sum model (three.js r169's iblIrradiance, "
                    "RE_IndirectSpecular_Physical), the diffuse it lights weighted "
                    "by one minus the specular's directional albedo (Karis's "
                    "analytic environment-BRDF fit) and the multiscatter energy "
                    "taken from it (Fdez-Aguera's, Favg = F0 + (1 - F0)/21); "
                    "added at full weight beside the reflection, a surface is lit "
                    "twice wherever it reflects most. 'normalRelief' "
                    "halfLambertRatio: where a baked material carries a normal map, "
                    "its lightmap texel is scaled by (dot(N, L) * 0.5 + 0.5) / "
                    "(dot(Ng, L) * 0.5 + 0.5), N the normal-mapped normal, Ng the "
                    "surface's own, L the one unit direction from the origin "
                    "toward keyLight.position "
                    "-- reflected across the surface's plane wherever the surface "
                    "faces away from it, since a bake's light reached the surface "
                    "from its front -- exactly 1 where the map is flat, so "
                    "normalTexture.scale 0 is the pure bake.",
                    (SceneRecords.LIGHTMAPS.key,),
                ),
            ),
        },
        {
            "part": "renderer",
            "data": ["{rendering}.renderer"],
            "spec": (
                "ACES filmic tone mapping as three.js r169's (Stephen Hill's fit, "
                "its input scaled by 'toneMappingExposure' / 0.6), output in sRGB."
            ),
        },
    )

    # ------------------------------------------------------------- carriers
    #: Each carrier's own account: how it addresses its data, what its reader
    #: must be told about it, the rows of its own content, and where it holds
    #: the probe and the lightmaps. Both carriers' records ride a
    #: ``data_export`` node, one address each; the GLB's handoff its root
    #: ``extras``. Before the carriers named
    #: their own, the FBX sent its reader after a GLB address an FBX cannot
    #: have, and a coworker's build dropped the lighting environment
    #: (reported 2026-10-14).
    #:
    #: The FBX rules were tightened (2026-10-14) against what a reader holding
    #: only the file actually dropped on a delivered assembly: WHICH carrier
    #: (an assembly ships one ``data_export`` per referenced module beside the
    #: scene's own, each that module's records as it was last exported alone;
    #: ``_Sidecar._data_export_carrier`` and an engine's importer
    #: resolve them alike, and the text states the rule), and CASE (a module
    #: spelled a map ``_LightMap`` where the embedded copy is ``_Lightmap``).
    #: Its load-bearing sentence is the one about the files the records name:
    #: they join by FILE NAME to the file's own embedded media -- the maps a
    #: lighting-only bake leaves off every material included, which a
    #: delivered file embeds as media of their own (``FbxMedia.
    #: embed_dependencies``). Delivered, not every: the block rides every
    #: carrier-bearing write (a File > Export restamps it too) while only the
    #: Scene Exporters and an engine hand-off embed, so the sentence says what
    #: a name joins to where the file holds no copy.
    CARRIERS: Dict[str, HandoffCarrier] = {
        "fbx": HandoffCarrier(
            prefix=f"{_NODE}.",
            blocks=False,
            intro=(
                "This note, in the file's header, describes the file and the "
                "approved scene it rebuilds. The scene's records ride "
                f"as user properties on nodes named '{_NODE}', each value a "
                "JSON string."
            ),
            addresses=(
                f"an address beginning '{_NODE}.' is a record, or a field of "
                "one"
            ),
            rules=(
                f"Per record, the node named exactly '{_NODE}' at the root of "
                "the file is the scene's own and wins; the same record on any "
                f"other such node ('{_NODE}1', a namespaced 'NS:{_NODE}', one "
                "under a group) is a module's, as that module was last "
                "exported alone, "
                "and counts only where the scene's own node has none -- a "
                f"'{SceneRecords.HANDOFF.key}' there describes that module, not "
                "this file. Records name files by FILE NAME, never by folder: "
                "a delivered file embeds each as media of its own (an image "
                "in a Video object's Content, a sound in an Audio object's), "
                "the name "
                "the join token to that embedded copy, matched ignoring case, "
                "or, where the file holds no copy, to one provided "
                "with it. A record in glTF 2.0's frame (meters, +Y up, "
                "right-handed: its schema's x-in-frame) states every length "
                "so, whatever the file's own units and axes; any other states "
                "its units in its own row."
            ),
            own=(
                {
                    "part": "geometry",
                    "data": [],
                    "spec": (
                        "The file's hierarchy and meshes, in its own units and "
                        "axes, and its embedded textures, as approved. Each "
                        "material is as the 'materials' part states it; a file "
                        "without that record has only its own materials to go by."
                    ),
                },
            ),
            probe=(
                "'map' names a linear HDR image (OpenEXR; once the bake's "
                "lights are drawn in, 'environment' names the image as "
                "captured beside it) by FILE NAME, which a delivered "
                "file embeds as media no material uses"
            ),
            probe_axes="glTF 2.0's frame (+Y up), whatever the file's own axes",
            probe_units=(
                "meters, in that frame: each converts into a receiving engine "
                "as a point of glTF's frame does (the box's corners re-sorted "
                "per axis after)"
            ),
            intensity="1, the map applied as stored",
        ),
        "glb": HandoffCarrier(
            prefix=f"{_NODE}.",
            blocks=True,
            intro=(
                f"'asset.extras.{SceneRecords.HANDOFF.key}' describes this glTF "
                "2.0 file and the approved scene it rebuilds. The scene's "
                f"records ride in the extras of the node named '{_NODE}' at "
                "the root of the file's hierarchy (a converter's 'RootNode' "
                "standing for its children), each value a JSON string."
            ),
            addresses=(
                f"an address beginning '{_NODE}.' is a record in that node's "
                "extras, or a field of one"
            ),
            own=(
                {
                    "part": "geometry",
                    "data": [],
                    "spec": (
                        "The file's hierarchy and meshes and every texture, "
                        "embedded, as approved."
                    ),
                },
                {
                    "part": SceneRecords.MATERIALS.key,
                    "data": [],
                    "spec": "Every material complete in glTF 2.0's own terms, as approved.",
                },
                # The keyed render effects in glTF's own animation terms, beside
                # the record that states them: the one part of the shared
                # layout the format adds to.
                {
                    "part": SceneRecords.VISIBILITY.key,
                    "data": [],
                    "spec": (
                        "A STEP 'scale' channel driving a node to zero is its "
                        "presence -- its keyed visibility, or its opacity at 0 "
                        "-- not authored scale: glTF has no visibility channel. "
                        "A node the clip scales as well has it in that scale, "
                        "at zero while the node is hidden. "
                        "KHR_animation_pointer channels on a material are its "
                        "opacity (baseColorFactor alpha: the material keeps its "
                        "authored alpha mode, blended only while its alpha is "
                        "below 1), its highlight (emissiveFactor, added to the "
                        "material's uniform emission; while it is above 0 -- "
                        "the spans the channel's extras.render_effects.active "
                        "states -- a mapped emission is set aside and the glow "
                        "is the highlight, at rest the map is back) and its "
                        "animated emission (emissiveFactor, its map kept); each "
                        "channel's extras.render_effects names the record's "
                        "channel and target. A runtime without the extension "
                        "plays them by binding each channel to that material's "
                        "property."
                    ),
                },
            ),
            # The record rides as it stands (lightmaps v4), its files as the
            # bufferViews named by them (``SceneRecords.GLB_MEDIA``), so the
            # probe's highlight copies are its own row's, as on an FBX.
            probe=(
                "'map' names a linear HDR image by FILE NAME ('environment', "
                "where the bake's lights are drawn in, the image as captured "
                "beside it), which the file carries as the bufferView named by "
                f"that file name (OpenEXR, mimeType {SceneRecords.GLB_MEDIA.exr})"
            ),
            probe_axes="the asset's own axes",
            probe_units="meters, the asset's",
            intensity=(
                "1, the map applied as stored (an 8-bit web encoding's decoded "
                "linear texels times its bufferView's extras.scale)"
            ),
        ),
        # A USD delivery (``UsdDelivery.package``): a package whose root layer
        # holds the records on one prim, over the layer its host wrote, every
        # file either names inside. Restated for the package by that one
        # writer, from the FBX's block on the scene's carrier.
        "usd": HandoffCarrier(
            prefix=f"{_NODE}.userProperties:",
            blocks=False,
            intro=(
                "This note, in the root layer's metadata, describes the "
                "package and the approved scene it rebuilds. The scene's "
                f"records ride on the prim named '{_NODE}' under the stage's "
                "default prim, each a string attribute 'userProperties:<key>' "
                "holding JSON text."
            ),
            addresses=(
                f"an address beginning '{_NODE}.userProperties:' is a record, "
                "or a field of one"
            ),
            rules=(
                "Records name files by FILE NAME, never by folder: the package "
                "holds each as a file of that name, the name the join token, "
                "matched ignoring case, or, where the package holds "
                "no copy, to one provided with it. A record in glTF 2.0's "
                "frame (meters, +Y up, right-handed: its schema's x-in-frame) "
                "states every length so, whatever the stage's own "
                "metersPerUnit and upAxis; any other states its units in its "
                "own row. The textures its materials name are inside the "
                "package: an importer that writes a package's textures out "
                "only when asked must be asked, or its materials name files "
                "that are not there."
            ),
            own=(
                {
                    "part": "geometry",
                    "data": [],
                    "spec": (
                        "The stage's hierarchy and meshes, in its own units "
                        "(metersPerUnit) and axes (upAxis), and the textures "
                        "its package holds, as approved. Each material is as "
                        "the 'materials' part states it, the stage's "
                        "UsdPreviewSurface networks written from it; a file "
                        "without that record has only its own materials to go by."
                    ),
                },
            ),
            probe=(
                "'map' names a linear HDR image (OpenEXR; once the bake's "
                "lights are drawn in, 'environment' names the image as "
                "captured beside it) by FILE NAME, which the package holds as "
                "a file no material uses"
            ),
            probe_axes="glTF 2.0's frame (+Y up), whatever the stage's own axes",
            probe_units=(
                "meters, in that frame: each converts into a receiving engine "
                "as a point of glTF's frame does (the box's corners re-sorted "
                "per axis after)"
            ),
            intensity="1, the map applied as stored",
        ),
    }

    # ---------------------------------------------------------------- build
    @classmethod
    def carrier(cls, name: str) -> HandoffCarrier:
        """The :attr:`CARRIERS` row named *name*.

        Raises:
            ValueError: *name* is not a known carrier.
        """
        found = cls.CARRIERS.get(name)
        if found is None:
            raise ValueError(
                f"HandoffRecord carrier {name!r} is not one of {', '.join(cls.CARRIERS)}."
            )
        return found

    @classmethod
    def instructions(cls, carrier: str) -> str:
        """The reading contract of *carrier*'s block: its opening, the rules
        every carrier shares (:attr:`_READING`), its own, the version check."""
        found = cls.carrier(carrier)
        reading = cls._READING.format(addresses=found.addresses)
        return " ".join(p for p in (found.intro, reading, found.rules, cls._CHECK) if p)

    @classmethod
    def lighting(
        cls,
        carrier: str,
        held: Union[None, Iterable[str], Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """The lighting rows of *carrier*'s ``assembly`` (:attr:`_LIGHTING_ROWS`)
        for a file holding *held*.

        Parameters:
            carrier: A key of :attr:`CARRIERS`.
            held: The file's records, as :meth:`assembly` takes them: a row
                says what only some files need -- the probe, a lightmapped
                material's rule -- where these call for it, and the two rows
                that read the lightmaps list their address where they are
                held, and each row the ``rendering`` record's where it is
                held: a row never names data the file lacks, and a row with
                no address in the file is left out. ``None`` states
                every row whole (the full statement), naming no lightmap
                address: it describes no file.
        """
        found = cls.carrier(carrier)
        lightmaps, rendering = SceneRecords.LIGHTMAPS.key, SceneRecords.RENDERING.key
        scope = None if held is None else cls.payloads(held)
        at = found.address(lightmaps)
        probe = cls._PROBE.format(
            at=at, image=found.probe, axes=found.probe_axes, units=found.probe_units
        )
        return _filled_rows(
            cls._LIGHTING_ROWS,
            {
                "{probe}": probe,
                "{intensity}": found.intensity.format(at=at),
                "{lightmaps}": at if scope is not None and lightmaps in scope else None,
                "{rendering}": (
                    found.address(rendering) if scope is None or rendering in scope else None
                ),
            },
            scope,
        )

    @classmethod
    def assembly(
        cls, carrier: str, held: Union[None, Iterable[str], Mapping[str, Any]]
    ) -> List[Dict[str, Any]]:
        """The approved scene part by part, in *carrier*'s addresses: the
        file's own content, each record it holds in declaration order (its row
        under the record's key), then the lighting (:meth:`lighting`). Each
        row states what the file's own record calls for and nothing more
        (:meth:`RecordSpec.assembly_for`).

        Parameters:
            carrier: A key of :attr:`CARRIERS`.
            held: The records the file carries (:meth:`payloads`): its
                carrier's mapping of key to payload, or the keys alone, which
                state each held record's row whole. A key no record declares
                is a record another tool wrote: its row says only that it is
                there. ``None`` when they are not known yet -- a GLB's handoff
                is written before its passes add their blocks: no record row,
                and the lighting rows whole, until the step that knows them
                (``MeshConvert._finish_glb_handoff``) names them.
        """
        found = cls.carrier(carrier)
        if held is None:
            return _filled_rows(found.own, {}, None) + cls.lighting(carrier, None)
        scope = cls.payloads(held)
        # The note never describes itself, and the lighting rows are the
        # rendering record's.
        declared = {
            spec.key: spec
            for spec in SceneRecords.deliverable()
            if spec not in (SceneRecords.HANDOFF, SceneRecords.RENDERING)
        }
        rows = _filled_rows(found.own, {}, scope)
        for key, spec in declared.items():
            if key not in scope:
                continue
            # A GLB states each record it carries (``RecordSpec.glb_verbatim``)
            # in the record's own terms, as the FBX does, and no other.
            text = (
                spec.assembly_for(scope[key])
                if not found.blocks or spec.glb_verbatim
                else ""
            )
            if not text:
                continue
            own = next((row for row in rows if row["part"] == key), None)
            if own is None:
                rows.append({"part": key, "data": [found.address(key)], "spec": text})
                continue
            # The carrier's own row for the part (a GLB's ``render_effects``:
            # the transport the format forces apart) and the record it holds
            # are one part, so one row: the record's contract, then how this
            # file carries it.
            own["spec"] = f"{text} {own['spec']}"
            if found.address(key) not in own["data"]:
                own["data"] = [*own["data"], found.address(key)]
        for key in sorted(set(scope) - set(declared) - {SceneRecords.RENDERING.key}):
            rows.append(
                {"part": key, "data": [found.address(key)], "spec": cls.UNDECLARED}
            )
        return rows + cls.lighting(carrier, scope)

    @classmethod
    def payloads(cls, held: Union[Iterable[str], Mapping[str, Any]]) -> Dict[str, Any]:
        """The records a file holds, as ``{key: payload}``: of a mapping of
        key (a carrier's channel) to payload -- the JSON text a carrier stores,
        decoded, or a payload already -- every one but what a carrier's keyable
        attribute holds (a number, a bool, nothing: the animated custom
        properties the records beside them describe) and an empty text. Of an
        iterable, every key it names, its payload :attr:`Clause.UNKNOWN` (so
        each clause looking into it applies), as is a text that is not JSON or
        holds a JSON string (nothing to look into). The handoff itself aside.
        Reading its own result again changes nothing."""
        if not isinstance(held, Mapping):
            return {key: Clause.UNKNOWN for key in held if key != cls.KEY}
        payloads: Dict[str, Any] = {}
        for key, value in held.items():
            if key == cls.KEY:
                continue
            if isinstance(value, str):
                if not value:
                    continue
                try:
                    value = json.loads(value)
                except ValueError:
                    value = Clause.UNKNOWN
                if isinstance(value, str):
                    value = Clause.UNKNOWN
            if value is None or isinstance(value, (bool, int, float)):
                continue
            payloads[key] = value
        return payloads

    @classmethod
    def carried(cls, channels: Union[Iterable[str], Mapping[str, Any]]) -> List[str]:
        """The keys of the records a ``data_export`` carrier holds
        (:meth:`payloads`), the handoff itself aside."""
        return sorted(cls.payloads(channels))

    @classmethod
    def block(
        cls,
        carrier: str,
        held: Union[None, Iterable[str], Mapping[str, Any]],
        source: Optional[Mapping[str, Any]] = None,
        left_out: Iterable[str] = (),
    ) -> Dict[str, Any]:
        """*carrier*'s note for a file holding *held*.

        Parameters:
            carrier: A key of :attr:`CARRIERS`.
            held: The records the file carries, with their payloads where the
                writer has them (:meth:`assembly`); ``None`` when they are not
                known yet.
            source: Where the file came from -- ``{"application", "version",
                "scene"}`` (:class:`HandoffSource`): its declared keys alone,
                each value a string, empty entries dropped; one naming no
                application leaves ``extras`` out.
            left_out: What the file leaves out of the scene it was written
                from, each ``"<part>: <why>"``.
        """
        block: Dict[str, Any] = {
            "version": cls.VERSION,
            "instructions": cls.instructions(carrier),
            "assembly": cls.assembly(carrier, held),
            "records": {} if held is None else cls.sizes(held),
            "left_out": [str(item) for item in left_out],
        }
        # Where the file came from, as its shape declares it: whatever the
        # writer hands over (a version as a number, a key no reader knows),
        # the block is one HandoffSource admits -- and a source naming no
        # application, which it is stated by, is none.
        given = HandoffSource.prune(dict(source)) if isinstance(source, Mapping) else {}
        source = {k: str(v) for k, v in given.items() if v is not None and v != ""}
        if source.get("application"):
            block["extras"] = {"source": source}
        return block

    @classmethod
    def sizes(cls, held: Union[Iterable[str], Mapping[str, Any]]) -> Dict[str, Any]:
        """Each record of *held* (:meth:`payloads`' records, the handoff
        aside) by key: the size of its JSON text in bytes (UTF-8) -- the text
        a carrier stores, or a payload's as JSON writes it -- ``None`` for a
        key given alone."""
        if not isinstance(held, Mapping):
            return {key: None for key in cls.payloads(held)}
        sizes: Dict[str, Any] = {}
        for key in cls.payloads(held):
            value = held[key]
            if not isinstance(value, (str, bytes, bytearray)):
                value = json.dumps(value)
            if isinstance(value, str):
                value = value.encode("utf-8")
            sizes[key] = len(value)
        return sizes

    #: Why the exporter's settings leave a part out, as ``left_out`` says it.
    EXCLUDED = "excluded by the exporter's settings"

    #: Why a record the export could not state is left out, as ``left_out``
    #: says it: the cause is the export log's, which may name a folder.
    LOST = "could not be produced or written; the export's log says why"

    @staticmethod
    def restated_properties() -> FrozenSet[str]:
        """The stamps on a node that a record states whole, in a host's own form: a
        baked object's marker (its ``lightmaps`` entry) and an articulated rig's plan
        (its ``articulation`` record). No reader of a delivery reads them, and neither
        host's own import builds a working rig from the plan (measured 2026-12-09), so
        every container leaves each out."""
        from pythontk.core_utils.engines.scene_export.lightmap_record import LightmapRecord
        from pythontk.geo_utils.articulation.plan import ArticulationPlan

        return frozenset({LightmapRecord.MARKER, ArticulationPlan.DATA_ATTR})

    @classmethod
    def plain(cls, carrier: str, note: Mapping[str, Any], records: Iterable[str]) -> Dict[str, Any]:
        """*note* restated for a file whose *records* (their keys) were left
        out: it names none, its source is kept, and ``left_out`` says which
        they were in place of what each of them left out."""
        gone = sorted(records)
        extras = note.get("extras")
        kept = [line for line in note.get("left_out") or () if str(line).split(":", 1)[0] not in gone]
        return cls.block(
            carrier,
            {},
            extras.get("source") if isinstance(extras, Mapping) else None,
            [*kept, f"records ({', '.join(gone)}): {cls.EXCLUDED}"],
        )

    # ---------------------------------------------------------- the report
    #: What a reader says of each record the note names and the file lacks.
    MISSING = "named by the note, not in the file"
    #: What a reader says of a file holding records and no note: they came
    #: with it, and nothing says they still describe it.
    UNNOTED = "records present, as they were at import, possibly stale; no note"
    #: What a reader says of a file holding neither, which every tool reads.
    PLAIN = "a plain file: no note, no records"

    @classmethod
    def report(cls, note: Any, held: Iterable[str]) -> List[str]:
        """What a reader says of a file, its note *note* compared by name
        with the records it holds, *held* (their keys; the note's own is
        passed over) -- a reader reports, it never guesses:

        - a note, and every record it names held: nothing;
        - a note, and some missing: each, ``"<key>: "`` :attr:`MISSING`;
        - records and no note: :attr:`UNNOTED`;
        - neither: :attr:`PLAIN`.

        *note* is the note as read, ``None`` where the file holds none. One
        of another version or shape is none a reader reads: why and the cure,
        a reader's one sentence (``SceneRecords.accepted``: an older note is
        exported again with the release that writes the version read, a
        newer one needs this reader updated), then what is said of the
        records with no note. Its text is data: nothing here follows it.
        """
        keys = {key for key in held if key != cls.KEY}
        refused = None
        if isinstance(note, Mapping):
            _note, refused = SceneRecords.accepted(SceneRecords.HANDOFF, dict(note))
            if refused is None:
                return [f"{key}: {cls.MISSING}" for key in note["records"] if key not in keys]
        if refused:
            return [refused, *([cls.UNNOTED] if keys else [])]
        return [cls.UNNOTED] if keys else [cls.PLAIN]

    @classmethod
    def sought(cls, note: Any) -> List[str]:
        """The records a reader looks for in a file whose note is *note*:
        each declared deliverable record (``SceneRecords.deliverable()``),
        then each other the note names -- one a newer writer declared is held
        where the file holds it, never said missing (:meth:`report`) for
        being unknown to this reader."""
        keys = [spec.key for spec in SceneRecords.deliverable()]
        named = note.get("records") if isinstance(note, Mapping) else None
        if isinstance(named, Mapping):
            keys += [key for key in map(str, named) if key not in keys]
        return keys

    @classmethod
    def say(
        cls, read: Callable[[], Iterable[str]], log: logging.Logger, label: str
    ) -> None:
        """Say what a reader says of a file on *log*: *read* returns its
        report (:meth:`report`, e.g. ``lambda: FbxMedia.report(path)``), each
        line said as ``"<label>: <line>."`` -- a plain file, the usual import,
        at DEBUG; any other line a warning (a record the note names is not in
        the file, or records no note vouches for). A file no reader of ours
        parses (``ValueError``: an ASCII FBX, no stage pxr opens) is said
        nothing of, and any other failure as its note not read: a report
        never stops the import that asked for it."""
        try:
            lines = list(read())
        except ValueError:
            return
        except Exception as error:  # noqa: BLE001 - a report never stops an import
            log.warning(f"{label}: its note was not read ({error}).")
            return
        for line in lines:
            (log.debug if line == cls.PLAIN else log.warning)(f"{label}: {line}.")

    # ------------------------------------------------------------- the GLB
    #: The note's version that held the lighting (``rendering``), at a GLB's
    #: root ``extras``, before the lighting became a record of its own: a
    #: file written before is lit as it was approved
    #: (:meth:`glb_rendering`).
    RELEASED_LIGHTING: int = 3

    @classmethod
    def glb_rendering(cls, gltf: Any) -> Optional[Dict[str, Any]]:
        """The lighting the glTF document *gltf* was approved under, by
        section: its ``rendering`` record in the current version
        (``SceneRecords.glb_held``), else -- a file written before the
        lighting became a record -- its note's ``rendering``
        (:attr:`RELEASED_LIGHTING`). ``None`` where it states neither. The
        viewer's ``renderingOf`` is its twin."""
        spec = SceneRecords.RENDERING
        held = SceneRecords.glb_held(gltf).get(spec.key)
        if isinstance(held, dict) and spec.is_current(held):
            return {key: value for key, value in held.items() if key != "version"}
        extras = gltf.get("extras") if isinstance(gltf, Mapping) else None
        note = extras.get(cls.KEY) if isinstance(extras, Mapping) else None
        if (
            isinstance(note, Mapping)
            and note.get("version") == cls.RELEASED_LIGHTING
            and isinstance(note.get("rendering"), dict)
        ):
            return note["rendering"]
        return None

    @classmethod
    def glb_note(cls, gltf: Any) -> Optional[Dict[str, Any]]:
        """The note the glTF document *gltf* holds: ``asset.extras``' of
        its name, else -- a file written before the note moved to the head
        -- the root ``extras``'. ``None`` where it holds neither."""
        if not isinstance(gltf, Mapping):
            return None
        for owner in (gltf.get("asset"), gltf):
            extras = owner.get("extras") if isinstance(owner, Mapping) else None
            note = extras.get(cls.KEY) if isinstance(extras, Mapping) else None
            if isinstance(note, dict):
                return note
        return None

    @classmethod
    def put_glb_note(cls, gltf: Dict[str, Any], note: Mapping[str, Any]) -> None:
        """Write *note* as the glTF document *gltf*'s ``asset.extras`` of its
        name: the head of the file (a converter's JSON opens with ``asset``),
        which every reader reads past. The one note it holds: the root
        ``extras``' copy, where a file written before holds it, goes."""
        asset = gltf.get("asset")
        if not isinstance(asset, dict):
            asset = gltf["asset"] = {"version": "2.0"}
        if not isinstance(asset.get("extras"), dict):
            asset["extras"] = {}
        asset["extras"][cls.KEY] = copy.deepcopy(dict(note))
        extras = gltf.get("extras")
        if isinstance(extras, dict) and cls.KEY in extras:
            del extras[cls.KEY]
            if not extras:
                del gltf["extras"]

    # ------------------------------------------------------------ rendering
    @classmethod
    def rendering_record(
        cls,
        overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
        held: Union[None, Iterable[str], Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """The ``rendering`` record (:class:`RenderingRecord`) of a file
        holding *held*: :meth:`rendering_policy` with the export's
        *overrides*, under the record's version.

        Raises:
            ValueError: an override names a section or field the policy does
                not declare.
        """
        return {
            "version": SceneRecords.RENDERING.version,
            **cls.rendering_policy(overrides, held),
        }

    @classmethod
    def rendering_policy(
        cls,
        overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
        held: Union[None, Iterable[str], Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """:attr:`RENDERING_POLICY` with a deliverable's own choices laid over
        it, as a file holding *held* uses it.

        *overrides* is ``{section: {field: value}}`` -- what the export that
        made the deliverable decided (``ExportContext.rendering``), published in
        its handoff so any reader, the reference viewer included, lights it the
        way it was approved. Only a field the policy declares can be
        overridden: a misspelt one would publish a value no reader looks for
        while the field it meant kept its default.

        *held* is the file's records, as :meth:`assembly` takes them: a
        setting its content does not use (:attr:`RENDERING_NEEDS`) is left
        out. ``None`` keeps every setting (the whole recipe).

        Raises:
            ValueError: an override names a section or field the policy does
                not declare.
        """
        policy = copy.deepcopy(cls.RENDERING_POLICY)
        for section, fields in (overrides or {}).items():
            target = policy.get(section)
            if not isinstance(target, dict):
                raise ValueError(
                    f"Rendering override section {section!r} is not one of "
                    f"HandoffRecord.RENDERING_POLICY's ({', '.join(policy)})."
                )
            unknown = sorted(set(fields or {}) - set(target))
            if unknown:
                raise ValueError(
                    f"Rendering override {section}.{', '.join(unknown)} is "
                    "not a field of HandoffRecord.RENDERING_POLICY."
                )
            target.update(fields or {})
        if held is not None:
            scope = cls.payloads(held)
            for (section, *field), path in cls.RENDERING_NEEDS.items():
                if Clause.holds(scope, path):
                    continue
                if field:
                    policy.get(section, {}).pop(field[0], None)
                else:
                    policy.pop(section, None)
        return policy

    @classmethod
    def overrides(
        cls, rendering: Optional[Mapping[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """The settings of a published *rendering* that differ from the
        policy's (:meth:`rendering_values`): what an export chose, read back
        so a block built from another states the same lighting."""
        policy = cls.rendering_values()
        found: Dict[str, Dict[str, Any]] = {}
        for section, fields in cls.rendering_values(rendering or {}).items():
            for field, value in fields.items():
                if value != policy.get(section, {}).get(field):
                    found.setdefault(section, {})[field] = value
        return found

    @classmethod
    def rendering_values(
        cls, rendering: Optional[Mapping[str, Any]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """The settings of *rendering* -- :attr:`RENDERING_POLICY` by default,
        or a published block -- by section: each value of the kind its field's
        policy value is (a number, a vector of as many numbers, an identifier
        such as ``"ACESFilmic"``). What a runtime reads and an export can
        choose; a value of another kind is left out, so a block passes its
        settings, never a sentence, to another (``GlbPipeline``), and the C#
        constants an engine package compiles are generated from this
        (``sync_scene_records.py``: ``RenderingPolicy.g.cs``)."""

        def kind(value: Any) -> Any:
            if isinstance(value, bool):
                return None
            if isinstance(value, (int, float)):
                return "number"
            if isinstance(value, (list, tuple)):
                numeric = bool(value) and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool)
                    for v in value
                )
                return ("vector", len(value)) if numeric else None
            if isinstance(value, str) and value and not any(c.isspace() for c in value):
                return "name"
            return None

        source = cls.RENDERING_POLICY if rendering is None else rendering
        found: Dict[str, Dict[str, Any]] = {}
        for section, fields in cls.RENDERING_POLICY.items():
            stated = source.get(section) if isinstance(source, Mapping) else None
            if not isinstance(fields, Mapping) or not isinstance(stated, Mapping):
                continue
            values = {
                field: stated[field]
                for field, default in fields.items()
                if field in stated
                and kind(default) is not None
                and kind(stated[field]) == kind(default)
            }
            if values:
                found[section] = values
        return found

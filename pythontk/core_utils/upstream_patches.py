# !/usr/bin/python
# coding=utf-8
"""What pythontk stands in for upstream, each with the probe that retires it.

ONE home per package (the rule in pythontk's AGENTS.md): every entry is a
:class:`pythontk.UpstreamPatch`, and ``tests/test_upstream_patch.py``
sweeps them, so the release that ships the fix upstream fails that test and
names the entry to delete. An entry with no replacement is a stand-in: a gap
upstream (a form a standard does not have yet) that our code fills, the
target being what its probe asks. A probe that needs a tool this machine
lacks raises FileNotFoundError, and the sweep skips it.
"""

import os
import re
from typing import Iterable, Optional, Set

from pythontk.core_utils.upstream_patch import UpstreamPatch

__all__ = ["GLTF_SOUNDS", "OPENUSD_TAKES"]


OPENUSD_TAKES = UpstreamPatch(
    name="OpenUSD: no takes",
    target="pxr.Usd:SchemaRegistry",
    reason=(
        "A USD stage has one timeline: OpenUSD has no form for several named "
        "takes (an FBX's animation stacks, a glTF's animations). Its stand-ins "
        "show one animation at a time (a variant set, a skeleton's bound "
        "SkelAnimation) or compose into the one timeline (value clips), and no "
        "stock importer lists any of them as clips. So a USD delivery's "
        "'animation' record states each shot's 'start' and 'end', in seconds "
        "on that timeline (AnimationShot, AnimationRecord.ranged, written by "
        "SceneExporterBase._usd_records from the takes the hosts' "
        "FbxUtils.declared_takes split for an FBX). When OpenUSD states takes, "
        "write the shots in its form and delete those fields, that method and "
        "this entry. A vendor's form was weighed and is not one: RealityKit's "
        "AnimationLibrary names several animations, and only RealityKit reads "
        "it. The probe watches OpenUSD's own schemas, their properties and its "
        "metadata fields for a name about takes it did not hold before."
    ),
    tracker="https://forum.aousd.org/t/associating-multiple-skelanimations-to-a-given-skeleton/2925",
)

#: What OpenUSD held when the stand-in was declared, measured in its 23.11,
#: 25.08 and 26.05 builds: value clips, which compose into the one timeline;
#: the joint animation a skeleton binds one at a time; and names that only
#: share a word (a camera's clipping, a node graph's stacking order).
_KNOWN = frozenset(
    {
        "UsdClipsAPI",
        "clips",
        "clipSets",
        "UsdSkelAnimation",
        "skel:animationSource",
        "clippingPlanes",
        "clippingRange",
        "ui:nodegraph:node:stackingOrder",
    }
)

#: A name a form for takes would wear.
_TAKE_WORDS = re.compile(
    r"take|clip|shot|sequence|timeline|stack|anim", re.IGNORECASE
)


def _take_candidates(names: Iterable[str]) -> Set[str]:
    """The *names* about takes that OpenUSD did not hold before."""
    return {name for name in names if _TAKE_WORDS.search(name)} - _KNOWN


def _plugin_home(plugin) -> Optional[str]:
    """The folder a plugin's resource folder sits in, comparable across plugins."""
    if plugin is None or not plugin.resourcePath:
        return None
    return os.path.normcase(
        os.path.dirname(os.path.dirname(os.path.normpath(plugin.resourcePath)))
    )


def _openusd_names() -> Set[str]:
    """Every schema OpenUSD's own plugins register, each schema's properties,
    and every metadata field a layer or a prim takes.

    OpenUSD's own plugins are those beside its core ``usd`` plugin: an
    application loads a vendor's (a renderer's schemas) from its own folder,
    and a vendor's names are not OpenUSD's form.

    Raises:
        RuntimeError: The core plugin or its schemas cannot be found, so the
            probe could not tell a gap from a blind read.
    """
    from pxr import Plug, Sdf, Tf, Usd

    registry = Plug.Registry()
    home = _plugin_home(registry.GetPluginWithName("usd"))
    if home is None:
        raise RuntimeError("OpenUSD's core 'usd' plugin is not registered here")
    schemas = Usd.SchemaRegistry()
    names: Set[str] = set()
    for schema in Tf.Type.FindByName("UsdSchemaBase").GetAllDerivedTypes():
        if _plugin_home(registry.GetPluginForType(schema)) != home:
            continue
        names.add(schema.typeName)
        token = Usd.SchemaRegistry.GetSchemaTypeName(schema)
        definition = schemas.FindConcretePrimDefinition(
            token
        ) or schemas.FindAppliedAPIPrimDefinition(token)
        if definition:
            names.update(definition.GetPropertyNames())
    if "UsdClipsAPI" not in names:
        raise RuntimeError("OpenUSD's own schemas were not found beside its core plugin")
    layer = Sdf.Layer.CreateAnonymous()
    names.update(layer.pseudoRoot.GetMetaDataInfoKeys())
    names.update(Sdf.CreatePrimInLayer(layer, "/Probe").GetMetaDataInfoKeys())
    return names


@OPENUSD_TAKES.detects
def _openusd_states_no_takes() -> bool:
    """Whether OpenUSD still holds nothing a take could be."""
    return not _take_candidates(_openusd_names())


GLTF_SOUNDS = UpstreamPatch(
    name="glTF: no form for sound",
    target="pythontk:GltfValidator.VERSION",
    reason=(
        "glTF 2.0 has no ratified form for sound: KHR_audio_emitter (KHR_audio "
        "before it) is a Khronos draft. So a GLB delivery carries each sound its "
        "'audio' record's cues play as the bufferView named by its file "
        "(SceneRecords.GLB_MEDIA) and states the record's 'media' from the bytes "
        "it holds (MeshConvert.embed_glb_sounds: _Media.embed_sounds, "
        "sounds_held, restate_sounds), the record an FBX and a USD delivery "
        "carry too. When the extension is ratified, carry the sounds as its "
        "audio sources and delete that bufferView form, those methods' GLB half "
        "and this entry; the cue record stays (AudioUtils.clip_cues weighed the "
        "extension: it times nothing per animation). The probe's limit: it asks "
        "the Khronos glTF Validator this package pins (GltfValidator.VERSION) "
        "whether it validates the extension, a proxy for ratification that can "
        "lag it, and it falls only when that pin is bumped; nothing offline can "
        "learn of a ratification itself."
    ),
    tracker="https://github.com/KhronosGroup/glTF/pulls?q=KHR_audio_emitter",
)

#: The names a ratified form for sound would be validated under.
_AUDIO_EXTENSIONS = ("KHR_audio_emitter", "KHR_audio")
#: A ratified extension the pinned validator validates: the control that tells
#: a gap from a validator that validates nothing.
_RATIFIED = "KHR_materials_unlit"


def _unvalidated(report, used) -> Set[str]:
    """The extensions of *used* a validator *report* says it cannot validate."""
    out: Set[str] = set()
    for item in (report.get("issues") or {}).get("messages") or ():
        pointer = str(item.get("pointer") or "")
        if item.get("code") == "UNSUPPORTED_EXTENSION" and pointer.startswith(
            "/extensionsUsed/"
        ):
            index = pointer.rpartition("/")[2]
            if index.isdigit() and int(index) < len(used):
                out.add(used[int(index)])
    return out


@GLTF_SOUNDS.detects
def _gltf_states_no_sound() -> bool:
    """Whether the pinned glTF Validator still validates no audio extension.

    Raises:
        FileNotFoundError: The validator is not installed.
        RuntimeError: It does not validate the ratified control either, so it
            could not tell a gap from a blind read.
    """
    import pythontk as ptk

    used = [*_AUDIO_EXTENSIONS, _RATIFIED]
    document = {
        "asset": {"version": "2.0"},
        "extensionsUsed": used,
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "probe"}],
    }
    with ptk.TempArtifacts.scoped("ptk_gltf_sound_probe") as store:
        report = ptk.GltfValidator.validate_document(document, store.dir_path())
    unvalidated = _unvalidated(report, used)
    if _RATIFIED in unvalidated:
        raise RuntimeError(
            f"{GLTF_SOUNDS.name}: the validator does not validate {_RATIFIED} either"
        )
    return set(_AUDIO_EXTENSIONS) <= unvalidated

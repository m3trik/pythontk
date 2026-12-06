# !/usr/bin/python
# coding=utf-8
"""What pythontk stands in for upstream, each with the probe that retires it.

ONE home per package (the rule in pythontk's AGENTS.md): every entry is a
:class:`pythontk.UpstreamPatch`, and ``tests/test_upstream_patch.py``
sweeps them, so the release that ships the fix upstream fails that test and
names the entry to delete. An entry with no replacement is a stand-in: a gap
upstream (a form a standard does not have yet) that our code fills, the
target being what its probe asks.
"""

import os
import re
from typing import Iterable, Optional, Set

from pythontk.core_utils.upstream_patch import UpstreamPatch

__all__ = ["OPENUSD_TAKES"]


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

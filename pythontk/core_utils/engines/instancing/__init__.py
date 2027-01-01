# !/usr/bin/python
# coding=utf-8
"""Meshes of one geometry made instances, repeated assemblies among them.

The auto-instancer less its scene. :class:`~pythontk.core_utils.engines.instancing.auto_instancer.AutoInstancerBase`
is the run: what is grouped, in what order, what is instanced, merged or left, and
what is reported. :class:`~pythontk.core_utils.engines.instancing.geometry_matcher.GeometryMatcherBase`
is what makes two meshes, or two hierarchies of them, one.
:class:`~pythontk.core_utils.engines.instancing.assembly_reconstructor.AssemblyReconstructorBase`
is how combined meshes are taken apart and repeated assemblies put together. Each reaches
the scene through a host (``AutoInstancerHost``, ``GeometryMatcherHost``,
``AssemblyReconstructorHost``); mayatk's and blendertk's ``AutoInstancer`` bind their own.

:class:`~pythontk.core_utils.engines.instancing.assembly_sorter.AssemblySorter`
consumes plain per-part feature dicts (bbox / topology / area / center / volume /
material — the contract is documented on the class) and returns a *plan* of
index-groups: which separated mesh parts are repeated copies of one assembly, so
a run can replace the duplicates with instances. ``AssemblyReconstructorBase`` fills the
feature dicts and applies the returned grouping.

:class:`~pythontk.core_utils.engines.instancing.instance_grouping.InstanceGrouping`
is the grouping pass's other scene-free step: merging near-identical geometry
signature buckets into candidate groups, and the run summary a pass reports
(its shape and its console text).

:class:`~pythontk.core_utils.engines.instancing.instancing_strategy.InstancingStrategy`
decides what a group becomes (GPU instance, combine, keep separate) from a
:class:`StrategyConfig`; its one scene read, the prototype's triangle count, is
an adapter each host's ``AutoInstancer`` injects.

**What does not live here.** The general point-set math (PCA alignment,
nearest-neighbor, proximity clustering, positional hashing) is a data-type
primitive and stays as :class:`~pythontk.geo_utils.pointcloud.PointCloud`.

Lazy-loaded via the pythontk root package; import from pythontk directly
(``from pythontk import AssemblySorter, InstanceGrouping, InstancingStrategy``).
"""

# Lazy-loaded via parent package - no explicit imports needed

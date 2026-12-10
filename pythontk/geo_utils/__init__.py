# !/usr/bin/python
# coding=utf-8
"""Polylines, point clouds, rail surfaces, cloth drape, UV packing and transfer, ground shadows, probe and
camera placement, a rig proposed from a prop's parts.

Geometry *composed* from the :mod:`pythontk.math_utils` primitives — curves and
polylines, position grids, and parametric generators/deformers — that emit plain
values (points, frames) for any DCC adapter to build into real meshes. This is
the layer between the math primitives and the mesh data/IO in
:mod:`pythontk.file_utils`; nothing here imports a DCC or commits to mesh
topology (faces/edges/winding) — that stays the adapter's job.

All classes are lazy-loaded via the pythontk root package; import from pythontk
directly: ``from pythontk import Polyline, PointCloud``.

- :class:`~pythontk.geo_utils.polyline.Polyline` — pure polyline/curve geometry:
  generate, measure, resample, reshape, and frame an *ordered* sequence of points.
- :class:`~pythontk.geo_utils.pointcloud.PointCloud` — *unordered* point-set
  geometry: PCA alignment, proximity clustering, positional hashing.

- :class:`~pythontk.geo_utils.rail_surface.RailSurface` — a rail-driven
  parametric surface: frames a rail into a ``(u,v)`` grid and applies a
  caller-supplied displacement field. The reusable substrate under curve-driven
  surface generators.
- :class:`~pythontk.geo_utils.curtain_drape.CurtainDrape` — the curtain drape:
  a pleated, catenary-sagged displacement over ``RailSurface``, the one drape
  the mayatk / blendertk ``CurtainMesh`` builds from.
- :class:`~pythontk.geo_utils.shadow_projection.ShadowProjection` — planar
  shadow projection: points onto the ground plane through a light (or along a
  sun's direction), plus the bounding-cylinder model a live expression can
  evaluate. The geometry under the mayatk / blendertk ``ShadowRig`` twins.
- :mod:`~pythontk.geo_utils.uv` -- the UV-layout family: ``UvPack`` (island
  packing), ``UvBudget`` (map-count / texel-density planning) and
  ``UvTransfer`` (texel remap between two layouts of the same triangles).
"""

# Lazy-loaded via parent package - no explicit imports needed

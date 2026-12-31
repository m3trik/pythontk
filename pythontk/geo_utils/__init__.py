# !/usr/bin/python
# coding=utf-8
"""Polylines, point clouds, rail surfaces, cloth drape, UVs, ground shadows, probe and camera placement,
quad straightening, mesh checks, rig proposals.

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
- :mod:`~pythontk.geo_utils.quad_flow` -- ``QuadFlow``: a mesh's tubes, panels and
  four-edge crossings, their edge lines run straight: it reads faces and moves
  vertices, never makes either. Under the mayatk / blendertk ``EditUtils.straighten_topology`` twins.
- :class:`~pythontk.geo_utils.shape_check.ShapeCheck` -- whether a changed mesh still has the
  shape of its original: how far it strays, faces turned over, parts lost, holes opened. What a
  reduction and a chain of LODs are held to, here and in the mayatk / blendertk
  ``Components.compare_shape`` twins.
- :class:`~pythontk.geo_utils.mesh_check.MeshCheck` -- whether a game can take a mesh as it is: faces
  buried in its other pieces, open edges, needles. It needs no original.
- :class:`~pythontk.geo_utils.surface_pins.SurfacePins` -- the place of a surface each point stands on,
  on the side that looks its way, so that what the surface carries is read there from another mesh.
- :class:`~pythontk.geo_utils.surface_parts.SurfaceParts` -- what of each part of a mesh is seen (its
  silhouette), and how a part stands among the others.
- :class:`~pythontk.geo_utils.surface_check.SurfaceCheck` -- whether a changed mesh still carries what its
  original does besides its shape: normals, hard edges, colors and any other value by corner. Under the
  mayatk / blendertk ``Components.compare_surface`` twins.
- :class:`~pythontk.geo_utils.deform_check.DeformCheck` -- whether a changed mesh still deforms as its original
  does: which vertices go elsewhere, how far, and which influence is to blame. Under mayatk's
  ``SkinUtils.compare_deform`` and its blendertk twin on ``RigUtils``.
- :mod:`~pythontk.geo_utils.uv` -- the UV-layout family: ``UvPack`` (island
  packing), ``UvBudget`` (map-count / texel-density planning) and
  ``UvTransfer`` (texel remap between two layouts of the same triangles).
"""

# Lazy-loaded via parent package - no explicit imports needed

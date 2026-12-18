# !/usr/bin/python
# coding=utf-8
"""The internals of :class:`~pythontk.file_utils.mesh_convert.fbx_media.FbxMedia`.

``_codec`` holds the binary FBX container it edits (:class:`_Record`, the parse
and write helpers on ``_FbxMediaInternal``, :class:`_TakeCurves`); each other
module holds one of its jobs:

- ``_embedded``: the files an FBX embeds: its images, its sounds and what its
  records name.
- ``_records``: the scene records an FBX carries, and the documents at its
  head.
- ``_stated``: FBX's own forms written from a record or a statement: material
  rows, presence, lights, LOD heights.
- ``_deformation``: a mesh's sampled deformation, stated as blend shapes.
- ``_plain``: the copy an importer reads for its meshes alone, its nodes' place and
  motion left out.
- ``_takes``: an FBX's animation takes: dropped, kept, fitted, held and merged.
- ``_surgery``: what a delivery removes or repairs in an FBX's scene: pivots,
  normals, materials, apparatus, machine paths.

The rest of ``mesh_convert``'s FBX code (``fbx_file``, ``_fbx_writer``, the
converters) stays beside this folder. Nothing here is public, so this
``__init__`` imports nothing.
"""

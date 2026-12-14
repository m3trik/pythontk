# !/usr/bin/python
# coding=utf-8
"""``MeshConvert`` (FBX, glTF, USD), ``CadImport`` and ``UsdAsset`` (STEP, IGES), ``MeshOps`` (repair,
decimation, LODs), USDZ, UV unwrapping, project workspaces.

- **Paths and writes**: ``FileUtils``; ``TempArtifacts`` / ``CachedArtifact`` /
  ``ScratchTwins`` (every temp file's one root and lifetime policy).
- **Mesh formats**: :mod:`.mesh_convert` (``MeshConvert``, ``GlbPipeline``, ``FbxMedia``),
  ``MeshOps`` (PyMeshLab: measure, repair, decimate, LODs), :mod:`.cad_import`
  (``CadImport``: STEP and IGES), ``LodChain`` / ``LodsRecord``, ``MeshReduction``
  (a target and a max deviation, met by any reducer), ``UvUnwrap``.
- **USD**: :mod:`.usd`, the dependency-free floor and what composes over it with ``pxr``.
- **Projects**: ``Workspace`` (the ``workspace.mel`` rule store both hosts share),
  ``WorkspaceMapBase``, ``SceneNotes``, ``SceneListing``, ``BakeCache``.
- **Files a record names**: ``FileDependencies``, ``FileCollect``, ``TiledPath``.
- **Others**: ``FileNaming`` / ``RenamePlan`` (batch renaming over a strategy callable),
  ``Metadata`` (file tags, native or a sidecar), ``JobQueue`` (a folder of JSON jobs one
  worker takes in order), ``PendingFiles`` (files held back until their scene is saved).

All classes are lazy-loaded via pythontk root package.
Import from pythontk directly: from pythontk import FileUtils
"""

# Lazy-loaded via parent package - no explicit imports needed


# --------------------------------------------------------------------------------------------
# Notes
# --------------------------------------------------------------------------------------------

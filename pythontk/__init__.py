# !/usr/bin/python
# coding=utf-8
import os as _os

from pythontk.core_utils.module_resolver import bootstrap_package

__package__ = "pythontk"
__version__ = "0.33.0"

"""Expose toolkit utilities with explicit resolver include maps for clarity."""

# OpenCV reads this once, when its EXR codec first initializes (often at the
# first cv2 import). Every module here and in every consumer is imported after
# this package, so setting it here enables EXR/HDR IO however a process first
# reaches cv2. It sat in ``img_utils/_img_utils.py``, where the call made the
# resolver load the image stack (PIL, numpy) at every ``import pythontk``.
# ``setdefault`` respects an explicit opt-out.
_os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")


DEFAULT_INCLUDE = {
    "audio_utils._audio_utils": "AudioUtils",
    # The ``audio`` record's declared shape.
    "audio_utils.audio_record": ["AudioRecord"],
    "audio_utils.narrator": ["Narrator", "NarrationEngine", "SherpaKokoro"],
    "img_utils._img_utils": "*",
    "img_utils.mask_generator": ["MaskGenerator"],
    "img_utils.ktx2_encoder": ["Ktx2Encoder"],
    "img_utils.exposure_equalizer": ["ExposureEqualizer"],
    "img_utils.image_curator": ["ImageCurator"],
    # Whether two pictures are the same, where not, and by how much.
    "img_utils.image_check": ["ImageCheck"],
    "img_utils.image_report": ["ImageLimits", "ImageReport", "ImageSpot", "ImageCause"],
    "file_utils.mesh_ops": ["MeshOps"],
    # STEP / IGES to meshes, an assembled GLB and the record of the product's
    # truth (OpenCascade, the optional ``pythontk[cad]`` extra).
    "file_utils.cad_import._cad_import": ["CadImport"],
    "file_utils.cad_import.cad_record": ["CadRecord"],
    # The LOD convention every carrier writes: <base>_LOD<n> levels, switch heights.
    "file_utils.lod_chain": ["LodChain"],
    # A mesh made lighter and held to its shape: the target, the max deviation,
    # the search every reducer's caller shares (LOD levels, Reduce, MeshOps).
    "file_utils.mesh_reduction": ["MeshReduction"],
    "file_utils.part_reduction": ["PartReduction"],
    "file_utils.lod_record": ["LodsRecord", "LodGroupEntry"],
    "str_utils._str_utils": "*",
    "vid_utils._vid_utils": "*",
    "vid_utils.frame_extractor": ["FrameExtractor"],
    # Image sequence -> movie, with the producer of the frames left open:
    # the Maya playblast exporter and the WebXR preview's page recorder are
    # both hosts of this, so the target registry and the encode are written
    # once (see ``vid_utils/sequence_exporter.py``).
    "vid_utils.sequence_exporter": [
        "ExportTarget",
        "CaptureResult",
        "ExportResult",
        "SequenceEncoder",
        "SequenceExporter",
        # Its host adapter seam, and the pure host a DCC's adapter builds on.
        "SequenceHost",
        "PureSequenceHost",
    ],
    "file_utils._file_utils": "*",
    "file_utils.file_lock": ["FileLock"],
    "file_utils.remote_paths": "RemotePaths",
    "file_utils.metadata": "Metadata",
    # What converts to what, as tables a package adds its own to by an entry point.
    "file_utils.file_conversions": ["ConversionStep", "ConversionTable", "FileConversions", "FileFormat"],
    "file_utils.mesh_convert._mesh_convert": "MeshConvert",
    # A glTF as Maya's scene text: what its receiver parks is named there
    "file_utils.mesh_convert._gltf2ma": "GltfToMa",
    # Deliverable inspection/verification (read-only siblings of the
    # editors above): structured GLB access, a zero-dep binary-FBX
    # reader, and the gate runner the export pipelines point at files.
    "file_utils.mesh_convert.glb.reader": ["GlbReader"],
    "file_utils.mesh_convert.fbx_file": ["FbxFile"],
    # Its writer: a binary FBX from records (FbxNode), what a test or a sample builds a delivery with.
    "file_utils.mesh_convert._fbx_writer": ["FbxDocument", "FbxWriter", "FbxNode"],
    "file_utils.mesh_convert.fbx_media": ["FbxMedia"],
    "file_utils.mesh_convert.fbx_nodes": ["FbxNodes"],
    # What a file places, as its nodes say it: the one reading a landing takes of a .ma or an FBX.
    "file_utils.placed_nodes": ["PlacedNodes", "AnimationLayer"],
    "file_utils.ma_file.ma_nodes": ["MaNodes", "MaReplay"],
    # Maya's scene text: read, worked out at any frame, written
    "file_utils.ma_file.ma_text": ["MaText", "MaNode", "MaNodeTypes"],
    "file_utils.ma_file.ma_cut": ["MaCut"],
    "file_utils.ma_file.ma_file": ["MaFile"],
    "file_utils.ma_file.ma_math": ["MaMatrix", "MaCurve"],
    "file_utils.ma_file.ma_expression": ["MaExpression"],
    "file_utils.ma_file.ma_quaternions": ["MaQuaternions"],
    "file_utils.ma_file.ma_turns": ["MaTurns", "MaTurnCurve", "TurnFit"],
    "file_utils.ma_file.ma_layers": ["MaLayers"],
    "file_utils.ma_file.ma_sequences": ["MaSequences"],
    "file_utils.ma_file.ma_key_stash": ["MaKeyStash"],
    "file_utils.ma_file.ma_many_shapes": ["MaManyShapes"],
    "file_utils.ma_file.ma_mutes": ["MaMutes"],
    "file_utils.ma_file.ma_colors": ["MaColors"],
    "file_utils.ma_file.ma_still": ["MaStill"],
    "file_utils.ma_file.ma_clips": ["MaClips", "MaClip"],
    "file_utils.ma_file.ma_time_editor": ["MaTimeEditor", "MaTimeClip"],
    "file_utils.ma_file.ma_bookmarks": ["MaBookmarks"],
    "file_utils.ma_file.ma_eval": ["MaEval"],
    "file_utils.ma_file.ma_shape_weights": ["MaShapeWeights"],
    "file_utils.ma_file.ma_deform_numbers": ["MaDeformNumbers"],
    "file_utils.ma_file.ma_cameras": ["MaCameras"],
    "file_utils.ma_file.ma_bend": ["MaBend"],
    "file_utils.ma_file.ma_ik": ["MaIk"],
    "file_utils.ma_file.ma_reach": ["MaReach"],
    "file_utils.ma_file.ma_bendy_bones": ["MaBendyBone"],
    "file_utils.ma_file.ma_ramp": ["MaRamp", "MaStops"],
    "file_utils.ma_file.ma_humanik": ["MaHumanIk"],
    "file_utils.ma_file.ma_mesh_steps": ["MaMeshSteps"],
    "file_utils.ma_file.ma_played_steps": ["MaPlayedSteps"],
    "file_utils.ma_file.ma_several_curves": ["MaSeveralCurves"],
    "file_utils.ma_file.ma_shapes": ["MaMesh", "MaSkin", "MaCurveShape"],
    "file_utils.ma_file.ma_rivets": ["MaRivet"],
    "file_utils.ma_file.ma_nurbs_surface": ["MaNurbsSurface"],
    "file_utils.ma_file.ma_surface": ["MaSurface"],
    "file_utils.ma_file.ma_smooth": ["MaSmooth"],
    "file_utils.ma_file.ma_lattice": ["MaLattice"],
    "file_utils.ma_file.lattice_keys": ["LatticeKeys"],
    "file_utils.ma_file.ma_nonlinear": ["MaNonLinear"],
    "file_utils.ma_file.ma_blend_shape": ["MaBlendShape"],
    "file_utils.ma_file.ma_cluster": ["MaCluster"],
    "file_utils.ma_file.ma_falloff": ["MaFalloff"],
    "file_utils.ma_file.ma_mush": ["MaMush"],
    "file_utils.ma_file.ma_wire_deformer": ["MaWireDeformer"],
    "file_utils.ma_file.ma_deforms": ["MaDeforms"],
    "file_utils.ma_file.ma_stack": ["MaStack", "MaLive"],
    "file_utils.ma_file.axis_deform": ["AxisDeform"],
    "file_utils.ma_file.ma_parts": ["MaParts"],
    "file_utils.ma_file.ma_shaders": ["MaShaders"],
    "file_utils.ma_file.ma_materials": ["MaMaterials"],
    "file_utils.ma_file.ma_scene": ["MaTextScene"],
    "file_utils.ma_file.ma_shading": ["MaShading"],
    "file_utils.ma_file.ma_rigging": ["MaRigBuilder", "MaChannels", "PureMaChannels"],
    "file_utils.ma_file.ma_landing": ["MaLanding"],
    "file_utils.ma_file.ma_lights": ["MaLights", "MaLightScene", "MaLightTable"],
    "file_utils.ma_file.ma_sky": ["MaSky"],
    "file_utils.ma_file.ma_reading": ["MaReading"],
    "file_utils.ma_file.ma_unread": ["MaUnread"],
    "file_utils.mesh_convert.export_verify": ["ExportVerifier"],
    "file_utils.mesh_convert.export_fingerprint": ["ExportFingerprint"],
    "file_utils.mesh_convert.gltf_validator": ["GltfValidator"],
    # FBX -> GLB: the one build the Scene Exporters and the WebXR preview share
    "file_utils.mesh_convert.glb.pipeline": ["GlbPipeline"],
    # The fade/highlight channel table (``GlbFades.CHANNELS``) the DCC render
    # effects join their own channel rows against.
    "file_utils.mesh_convert.glb.fades": ["GlbFades"],
    # The ``render_effects`` record's declared shape.
    "file_utils.mesh_convert.render_effects_record": ["RenderEffectsRecord"],
    "file_utils.uv_unwrap": "UvUnwrap",
    # Zero-dep USD primitives: sniffing, spec-compliant USDZ packaging, and a
    # usda mesh author + OBJ converters (the no-DCC publish path). DCC-native
    # USD I/O lives downstream in mayatk/blendertk ``env_utils.usd``.
    "file_utils.usd._usd": [
        "USD_EXTENSIONS",
        "UsdFile",
        "UsdzPackager",
        "UsdMeshWriter",
    ],
    # Work on written USD layers over the interpreter's own pxr (a host's, or
    # the optional pythontk[usd] extra): LOD variant sets, skinning methods.
    "file_utils.usd.layers": ["UsdLayers"],
    # A CAD import's record as one layered USD asset (interface, payload,
    # look, geometry), parts instanced, profiles as LOD variants.
    "file_utils.usd.asset": ["UsdAsset"],
    # glTF materials (the materials record) as UsdPreviewSurface networks, and back.
    "file_utils.usd.materials": ["UsdMaterials"],
    # What hangs on a joint: a rigid prop's joints as a hierarchy, parts beside a skin's skeleton.
    "file_utils.usd.joints": ["UsdJoints"],
    # An object and its data kept one object: folded, or marked in the file and joined for a host's import.
    "file_utils.usd.objects": ["UsdObjects"],
    # Each light of an exported layer made the light its statement states.
    "file_utils.usd.lights": ["UsdLightPass"],
    # A USD delivery as one .usdz package: the scene's records on data_export
    # in a root layer over the host's layer, every file either names inside.
    "file_utils.usd.delivery": ["UsdDelivery"],
    "file_utils.temp_artifacts": ["TempArtifacts", "CachedArtifact", "ScratchTwins"],
    # Batch-rename executor (dry-run + one-record report) shared by the file
    # tenant here and the mayatk / blendertk scene-naming engines.
    "file_utils.file_naming": ["RenamePlan", "FileNaming"],
    # Files a record names by name + recorded folder, found where they are NOW
    # (resolve, search order, claims, relocation) -- the lightmap markers of
    # both DCC bakers today; any record that names files that way.
    "file_utils.file_dependencies": ["FileDependencies"],
    # A .blend asked from the file alone: which kinds of data its blocks hold
    "file_utils.blend_file": ["BlendFile"],
    # Gather the files a set of readers use into one folder, keyed by reader:
    # names kept, a clash kept apart by its parent folders, identical files
    # shared (the Texture Path Editor's Find & Copy / Collect, both DCCs).
    "file_utils.file_collect": ["FileCollect", "CollectHost", "PureCollectHost"],
    "file_utils.pending_files": ["PendingFiles"],
    # The tile / frame token vocabulary of a path (<UDIM>, <uvtile>, <u>_<v>,
    # <f>): detect, collapse to a representative, expand to the set.
    "file_utils.tiled_path": ["TiledPath"],
    # Shared project-workspace model + workspace.mel codec (zero-dep). One
    # project folder serves Maya (which parses the marker natively) and
    # blendertk (whose current-workspace resolver builds on this); one
    # unnamespaced template store defines how BOTH build a new one.
    "file_utils.workspace": [
        "WORKSPACE_MARKER",
        "DEFAULT_FILE_RULES",
        "RULE_NICE_NAMES",
        "Workspace",
        "WorkspaceTemplates",
    ],
    # The workspaces under a root, measured and shaped as a tree (the Workspaces
    # panel's map); each DCC binds its host adapter (``WorkspaceMapBase.HOST``).
    "file_utils.workspace_map": [
        "WorkspaceMapBase",
        "WorkspaceMapHost",
        "PureWorkspaceMapHost",
    ],
    # Per-scene notes kept with the project: one file both DCCs' Reference
    # Manager panels read and write.
    "file_utils.scene_notes": ["SceneNotes"],
    # The Reference Manager's listing rules and Naming conventions (the save
    # path a script reproduces), over a project's Workspace.
    "file_utils.scene_listing": ["SceneListing"],
    # A project's bakes of foreign scenes: one slot per source, the record
    # inside each bake (host-read), purged by reference -- both DCC bridges.
    "file_utils.bake_cache": ["BakeCache"],
    # A folder of JSON jobs one worker process takes in order: work inside a
    # DCC opened once on a slow scene, without a port anything else could answer.
    "file_utils.job_queue": ["JobQueue"],
    "iter_utils._iter_utils": "*",
    # A tool tried over awkward scenes, on a host's adapter: mayatk's and blendertk's Trial.
    "testing.trial": ["Trial"],
    "testing.trial_report": ["TrialReport"],
    "testing.trial_host": ["TrialHost", "PureTrialHost"],
    "testing.trial_checks": ["TrialChecks"],
    "math_utils._math_utils": "*",
    "math_utils.progression": "ProgressionCurves",
    "math_utils.noise": "BandLimitedNoise",
    "math_utils.weights": "Weights",
    "math_utils.blendshape_animator": [
        "BlendshapeAnimatorBase", "BlendshapeHost", "PureBlendshapeHost", "BlendshapeSetup", "BlendshapeTween", "TweenStatus",
    ],
    "math_utils.ramp_keys": "RampKeys",
    "math_utils.key_curve": ["KeyCurve", "CurveKey"],
    "math_utils.key_curve_gap": "CurveGap",
    "math_utils.key_curve_changes": "KeyChange",
    "math_utils.clip_tracks": ["ClipTracks", "LaidClip"],
    # Whether objects still move as they did: both hosts' AnimUtils.compare_motion.
    "math_utils.motion_check": ["MotionCheck", "MotionTrack"],
    "math_utils.motion_report": ["MotionLimits", "MotionReport", "MotionStray", "MotionValue", "MotionCurve", "MotionKeys"],
    "math_utils.point_motion": "PointMotion",
    "math_utils.quaternion": "Quaternion",
    "math_utils.scene_crossing": "SceneCrossing",
    "math_utils.triangle_tree": ["TriangleTree", "NearestTriangles"],
    "geo_utils.polyline": "Polyline",
    "geo_utils.polyline_fit": "PolylineFit",
    "geo_utils.pointcloud": "PointCloud",
    # A quad mesh's tubes and panels, and their edges run straight (both hosts' Straighten Topology).
    "geo_utils.quad_flow.flow": ["QuadFlow", "StraightenResult"],
    "geo_utils.quad_flow.mesh": ["QuadTube", "QuadPanel"],
    "geo_utils.quad_flow.thin": ["QuadThin", "ThinForm"],
    "geo_utils.shape_check": ["ShapeCheck", "ShapeLimits", "ShapeReport", "ShapeStray", "ShapePart", "ShapeHole"],
    # Whether a game can take a mesh as it is: buried faces, open edges, needles.
    "geo_utils.mesh_check": ["MeshCheck", "MeshLimits", "MeshReport"],
    # What of each part of a mesh is seen, and how it stands among the others: ShapeCheck's and MeshReduction's reading.
    "geo_utils.surface_parts": "SurfaceParts",
    "geo_utils.surface_pins": ["SurfacePins", "PinnedPoints"],
    "geo_utils.mesh_corners": ["MeshCorners"],
    # Whether a mesh still carries what its original does besides its shape: both hosts' Components.compare_surface.
    "geo_utils.surface_check": ["SurfaceCheck", "SurfaceReading"],
    "geo_utils.surface_report": ["SurfaceLimits", "SurfaceReport", "SurfaceStray", "SurfaceLines"],
    # Whether a skinned mesh still deforms as it did: SkinUtils.compare_deform, and blendertk's RigUtils'.
    "geo_utils.deform_check": "DeformCheck",
    "geo_utils.deform_reading": ["DeformReading", "DeformSkin"],
    "geo_utils.deform_report": ["DeformLimits", "DeformReport", "DeformStray", "DeformTurn"],
    "geo_utils.rail_surface": "RailSurface",
    # The curtain drape over RailSurface: both hosts' CurtainMesh subclass it.
    "geo_utils.curtain_drape": "CurtainDrape",
    "geo_utils.plate_emitter": "PlateEmitter",
    "geo_utils.shadow_projection": [
        "ShadowProjection",
        "ShadowModel",
        "ShadowRaster",
        "ShadowConformance",
    ],
    "geo_utils.shadow_horizon": [
        "ShadowHorizon",
        "HeightFieldMap",
        "ShadowHorizonConformance",
    ],
    # Where a thing placed for a purpose first stands (a viewpoint, a camera, an arrow), by bounds and the rays a
    # host gives it: the one placement every tool uses for a first pose.
    "geo_utils.spot_placement": [
        "SpotPlacement",
        "SpotRays",
        "SpotPlacementConformance",
        "BoxRays",
    ],
    # Where a lightmap bake's reflection probe stands, by ray casts a DCC
    # hands it through its host adapter (mayatk's and blendertk's
    # ProbePlacement bind theirs).
    "geo_utils.probe_placement": [
        "ProbePlacement",
        "ProbeRays",
        "ProbeSite",
        "ProbeHost",
        "ProbeMesh",
    ],
    # Articulated rigs: the joint model + grab solver every runtime ports, and
    # the geometry rules that propose a rig from the parts alone.
    "geo_utils.articulation.model": "ArticulationModel",
    "geo_utils.articulation.analysis": "ArticulationAnalysis",
    "geo_utils.articulation.conformance": "ArticulationConformance",
    # The plan a DCC's ArticulatedRig builds from (mayatk + blendertk share it).
    "geo_utils.articulation.plan": "ArticulationPlan",
    # The ``articulation`` record's payload, declared once
    # (SceneRecords.ARTICULATION names it; a GLB carries it as it stands).
    "geo_utils.articulation.record": ["ArticulationRecord"],
    "img_utils.shadow_atlas": "ShadowAtlas",
    "img_utils.rect_packer": ["RectPacker", "RectPackResult"],
    "geo_utils.uv.pack": ["UvPack", "PackIslandsResult"],
    "geo_utils.uv.check": ["UvCheck", "UvLimits", "UvReport", "UvOverlap", "UvChange"],
    "geo_utils.uv.combine": [
        "UvCombine",
        "CombineShell",
        "CombineGroup",
        "CombinePlan",
        "CombineLayout",
    ],
    "geo_utils.uv.budget": [
        "UvBudget",
        "BudgetItem",
        "BudgetPlan",
        "BudgetRow",
        "BudgetPage",
    ],
    "geo_utils.uv.transfer": ["UvTransfer", "TransferTable"],
    # The Texture Combine panel's Transfer run (UVs or textures), written once
    # over each library's host adapter (``TextureCombine.run_transfer``).
    "geo_utils.uv.transfer_run": [
        "TransferRun",
        "TransferResult",
        "TransferHost",
        "PureTransferHost",
    ],
    # A texture combine's steps and record, and which mesh a transfer reads for
    # which: each library's TextureCombine / TextureTransfer binds its host.
    "geo_utils.uv.texture_combine": [
        "TextureCombineBase",
        "TextureCombineHost",
        "PureTextureCombineHost",
        "CombineInputs",
    ],
    "geo_utils.uv.mesh_pairing": [
        "MeshPairing",
        "MeshPairingHost",
        "PureMeshPairingHost",
    ],
    "geo_utils.uv.cylinder_seams": "CylinderSeams",
    "geo_utils.uv.slip": "UvSlip",
    # Scene-export engine -- the pure half of both DCC Scene Exporters.
    # Declarative widget definitions -> run configuration (the two Scene
    # Exporter panels' export button, once).
    "core_utils.engines.scene_export.export_profile": ["ExportProfile", "ExportRun"],
    # The rows both panels show, with each host's words and own rows put in.
    "core_utils.engines.scene_export.export_rows": ["ExportRows"],
    # The hierarchy change-detection baseline's set algebra -- ONE baseline per
    # scene, scoped at compare time (shared by both DCC scene exporters) -- and
    # its storage half, which each DCC subclasses with its scene store.
    "core_utils.engines.scene_export.hierarchy_baseline": [
        "HierarchyBaseline",
        "HierarchyBaselineStore",
    ],
    # The lightmap bake baseline: what each map was baked against, the stale
    # rule a re-bake of what changed runs (moved / deformed / neighbors /
    # lighting) and its dry-run report -- one rule for both DCC bakers.
    "core_utils.engines.scene_export.bake_baseline": ["BakeBaseline", "StaleReport"],
    # Scene records -- every tool-authored scene channel declared ONCE (key,
    # scope, version, kind, dependencies); the store contract each DCC's
    # DataNodes implements; the export context + snapshot that assemble the
    # producers in dependency order and commit the carrier in one pass; the
    # crossing of records into another scene.
    "core_utils.engines.scene_export.scene_records": [
        "Scope",
        "RecordSpec",
        "Record",
        "SceneRecords",
        "NodeNames",
    ],
    "core_utils.engines.scene_export.scene_store": ["SceneStoreBase"],
    "core_utils.engines.scene_export.writer_record": ["WriterRecord"],
    # How a deliverable states itself, for every carrier: the handoff block's
    # instructions, the approved scene's parts, the lighting it was approved
    # under -- one declaration each carrier's writer builds from.
    "core_utils.engines.scene_export.handoff_record": [
        "HandoffRecord",
        "HandoffCarrier",
        "HandoffBlock",
    ],
    # The ``animation`` record's declared shape and its GLB block.
    "core_utils.engines.shots.animation_record": ["AnimationRecord"],
    # The ``shadows`` record's declared shape and its GLB block.
    "geo_utils.shadow_record": ["ShadowRecord"],
    # The lightmap record's model: what both hosts' bakers publish and every
    # reader reads, in one shape -- an FBX's and a GLB's alike.
    "core_utils.engines.scene_export.lightmap_record": ["LightmapRecord"],
    # What a lightmap bake run in another app sends home: the one template its
    # script writes and the asking app reads.
    "core_utils.engines.scene_export.lightmap_return": ["LightmapReturn"],
    # The materials record's model: a material in its shading family's own
    # terms, stated as glTF states it -- what each host's producer and the
    # FBX reader of a record-less file share.
    "core_utils.engines.scene_export.material_record": ["MaterialFamilies"],
    "core_utils.engines.scene_export.material_reading": ["MaterialReading"],
    "core_utils.engines.scene_export.material_corpus": ["MaterialCorpus"],
    "core_utils.engines.scene_export.material_walk": ["MaterialWalk"],
    "core_utils.engines.scene_export.material_graph": ["MaterialGraph"],
    "core_utils.engines.scene_export.export_snapshot": [
        "ExportContext",
        "ExportSnapshot",
    ],
    "core_utils.engines.scene_export.record_transfer": [
        "TransferContext",
        "RecordTransfer",
    ],
    "core_utils.engines.scene_export.transfer_sections": ["TransferSections"],
    # The scene-data sidecar's format / naming / migration / diff report, and
    # the exporter's orchestration shell -- each DCC binds both to its host
    # (the sidecar's HOST adapter, the exporter's STORE), overriding nothing.
    "core_utils.engines.scene_export.scene_data_sidecar": [
        "SceneDataSidecarBase",
        # Its host adapter seam, and the pure host a DCC's adapter builds on.
        "SidecarHost",
        "PureSidecarHost",
    ],
    "core_utils.engines.scene_export.scene_exporter": ["SceneExporterBase", "SceneExportHandoff"],
    "core_utils.engines.scene_export.scene_tasks": "SceneTasksBase",
    # Shots engine — DCC-agnostic shot model core shared by mayatk / blendertk
    "core_utils.engines.shots.shot_model": [
        "ShotStore",
        "ShotBlock",
        "ScenePersistence",
        "StoreEvent",
        "ShotDefined",
        "ShotUpdated",
        "ShotRemoved",
        "ActiveShotChanged",
        "SettingsChanged",
        "BatchComplete",
        "ShotsEdited",
        "MarkersChanged",
        "StoreInvalidated",
        "NativeStepFollowed",
        "SHOT_PALETTE",
        "SHOT_STATUS_LEVELS",
        # The store's host adapter seam: the protocol each DCC implements
        # (``mtk.MayaShotsHost``, ``btk.BlenderShotsHost``) and its pure defaults,
        # and the hand-off codec its ``transfer()`` returns.
        "ShotsHost",
        "PureShotsHost",
        "ShotTransferHost",
    ],
    # The shot system's record of what IT wrote on scene curves, so those
    # writes can be released when the boundary that caused them moves.
    "core_utils.engines.shots.shot_ledger": [
        "ShotEditLedger",
    ],
    # The store as a hand-off manifest section: mayatk / blendertk encode on
    # the way out and decode on the way in, so shots cross the FBX / USD hop
    # 1:1 in either direction.
    "core_utils.engines.shots.shot_transfer": [
        "ShotTransfer",
    ],
    # How each render effect and audio clip is keyed, once per scene: the
    # panels edit it, the manifest's Build keys with it (a ShotStore field).
    "core_utils.engines.shots.effect_recipe": [
        "EffectRecipe",
    ],
    # Key stash engine — clips of keys parked outside the working animation,
    # inert until retrieved; one store on every host, over the host adapter
    # each DCC implements (``mtk.KeyStash`` / ``btk.KeyStash`` bind theirs and
    # own where the keys physically live) and its pure defaults.
    "core_utils.engines.key_stash.key_stash_model": [
        "KeyStash",
        "StashedClip",
        "StashChanged",
        "KeyStashHost",
        "PureKeyStashHost",
    ],
    "core_utils.engines.lighting.shadow_rig": ["ShadowRigBase", "ShadowRigHost", "PureShadowRigHost"],
    # The Lightmap Baker's scene record, one set of rules over the host adapter each
    # DCC implements (``mtk.LightmapRecords`` / ``btk.LightmapRecords`` bind theirs),
    # and the half of a texture path editor that lists its maps.
    "core_utils.engines.lighting.lightmap_host": ["LightmapHost", "PureLightmapHost"],
    "core_utils.engines.lighting.lightmap_records": ["LightmapRecordsBase", "LightmapRowsMixin"],
    "core_utils.engines.lighting.lightmap_baker": ["LightmapBakeResult", "LightmapBakerBase"],
    # Look match: light a baked scene to match a reference (the engine's own
    # command line is `python -m pythontk.core_utils.engines.lighting.look_match`).
    "core_utils.engines.lighting.light_layers": [
        "LightLayers",
        "LightMix",
        "LayerKind",
        "LightLayerInfo",
        "LightLayerTarget",
        "LightLayerScene",
    ],
    # The rig payload a look match writes and a host's rig tool builds.
    "core_utils.engines.lighting.light_rig_payload": [
        "LightRigPayload",
        "LightRigLight",
        "LightRigFixture",
        "LightRigStatement",
    ],
    # One light in UsdLux's terms.
    "core_utils.engines.lighting.light_statement": ["LightStatement"],
    # The factor table between each host's light and the statement (both
    # hosts' light adapters and the rig's upgrade read it).
    "core_utils.engines.lighting.light_factors": ["LightFactors"],
    # The hand-off manifest's lights section: each light's statement by its node's path.
    "core_utils.engines.lighting.light_transfer": ["LightTransfer", "LightMatch"],
    # The light rig engine both hosts bind (``mtk.LightRig``, ``btk.LightRig``).
    "core_utils.engines.lighting.light_rig": [
        "LightRig",
        "LightRigHost",
        "PureLightRigHost",
    ],
    "core_utils.engines.lighting.light_predictor": ["LightPredictor", "ViewerTransform"],
    "core_utils.engines.lighting.look_match.target": ["LookTarget", "LookRegion", "RegionShape"],
    "core_utils.engines.lighting.look_match.measures": ["LookMeasures", "LookScore"],
    "core_utils.engines.lighting.look_match.fit": "LookFit",
    "core_utils.engines.lighting.look_match.sheet": "LookSheet",
    "core_utils.engines.lighting.look_match._look_match": "LookMatch",
    # The session file every look-match reader opens.
    "core_utils.engines.lighting.look_match.session": "LookSession",
    # One round of look matching, from a rig by role to a judged frame: bakes
    # only the roles that changed (a DCC worker), captures, fits, judges.
    "core_utils.engines.lighting.look_match.loop": "LookLoop",
    "core_utils.engines.shots.shot_plan": [
        "ShotMove",
        "MovePlan",
        "GapRetime",
        "ShotPlanner",
        "ShotBoundaryConflict",
    ],
    "core_utils.engines.shots.shot_detection": [
        "TRANSFORM_CHANNELS",
        "STANDARD_TRANSFORM_ATTRS",
        "ShotDetection",
    ],
    # The sequencer's ripple-editing orchestration; mayatk / blendertk
    # ``ShotSequencer`` subclass it and supply the scene I/O hooks.
    "core_utils.engines.shots.shot_sequencer": [
        "ShotSequencer",
    ],
    # Rig-graph engine — DCC-agnostic model of a rig's INTENT, plus the pure
    # planner that decides what ONE target can build from it. mayatk extracts
    # into it and blendertk builds from it; neither can import the other, and
    # the planner runs a pre-flight with no DCC open.
    "core_utils.engines.rig_graph.rig_model": [
        "RigGraph",
        "RigNode",
        "RigRecord",
        "RigRefusal",
    ],
    "core_utils.engines.rig_graph.rig_capability": [
        "RigCapability",
    ],
    "core_utils.engines.rig_graph.rig_ops": ["RigOp"],
    "core_utils.engines.rig_graph.rig_op_watch": ["RigOpWatch"],
    "core_utils.engines.rig_graph.rig_expr": ["RigExpr"],
    "core_utils.engines.rig_graph.rig_curve": ["RigCurve"],
    "core_utils.engines.rig_graph.rig_matrix": ["RigMatrix"],
    "core_utils.engines.rig_graph.rig_program": ["RigProgram"],
    "core_utils.engines.rig_graph.rig_program_writer": ["RigProgramWriter"],
    "core_utils.engines.rig_graph.rig_verify": ["RigVerify"],
    "core_utils.engines.rig_graph.rig_landing": ["RigLanding"],
    "core_utils.engines.rig_graph.rig_transfer": ["RigTransfer"],
    "core_utils.engines.rig_graph.rig_machinery": ["RigMachinery"],
    "core_utils.engines.rig_graph.rig_plan": [
        "RigPlanner",
        "PlanResult",
    ],
    "core_utils.engines.rig_graph.rig_report": ["ReportEntry"],
    # shot_apply's `apply` is deliberately NOT root-registered — same policy as
    # the comment below: generic names stay off the top level (consumers import
    # it via its module path).
    # Shot Manifest engine — pure CSV → shot-plan core (mapping/behaviors are
    # imported via their module path to keep generic names off the top level).
    "core_utils.engines.shots.manifest.manifest_model": [
        "ManifestModel",
        "ColumnMap",
        "BuilderStep",
        "BuilderObject",
        "PlannedShot",
        "PlannedInsert",
        "ObjectStatus",
        "StepStatus",
        "ShotPairing",
    ],
    "core_utils.engines.shots.manifest.manifest_engine": [
        "ShotManifest",
    ],
    "core_utils.engines.shots.manifest.manifest_actions": [
        "ManifestActions",
    ],
    "core_utils.engines.shots.manifest.manifest_placement": [
        "ManifestPlacement",
        "PlacementScene",
        "PlacementTarget",
        "HelperPlan",
        "HelperRow",
    ],
    "core_utils.engines.shots.manifest.manifest_edits": [
        "ManifestEdits",
    ],
    "core_utils.engines.shots.manifest.manifest_export": [
        "ManifestExport",
    ],
    "core_utils.engines.shots.manifest.manifest_tags": [
        "ManifestTags",
    ],
    "core_utils.engines.shots.manifest.range_resolver": [
        "RangeResolver",
    ],
    # Auto-instancing engine — separated-part clustering core (mayatk / blendertk)
    "core_utils.engines.instancing.assembly_sorter": "AssemblySorter",
    "core_utils.engines.instancing.assembly_reconstructor": [
        "AssemblyReconstructorBase",
        "AssemblyReconstructorHost",
        "PureAssemblyReconstructorHost",
    ],
    "core_utils.engines.instancing.auto_instancer": [
        "AutoInstancerBase",
        "AutoInstancerHost",
        "PureAutoInstancerHost",
    ],
    "core_utils.engines.instancing.geometry_matcher": [
        "GeometryMatcherBase",
        "GeometryMatcherHost",
        "PureGeometryMatcherHost",
    ],
    # ...and the grouping pass's signature merge + run summary (both AutoInstancers)
    "core_utils.engines.instancing.instance_grouping": "InstanceGrouping",
    # ...and the strategy decision tree (host bindings supply the triangle count)
    "core_utils.engines.instancing.instancing_strategy": [
        "InstancingStrategy",
        "StrategyConfig",
        "StrategyType",
    ],
    # PBR texture engine — map taxonomy / preparation / packaging
    # (mayatk / blendertk material tools + extapps texture apps)
    "core_utils.engines.textures.image_sequence": ["ImageSequence"],
    "core_utils.engines.textures.uv_placement": ["UvPlacement"],
    "core_utils.engines.textures.map_bake": ["MapBakeHost", "MapBakeTool", "PureMapBakeHost"],
    "core_utils.engines.textures.map_factory": ["MapFactory"],
    "core_utils.engines.textures.map_registry": ["MapRegistry", "MapType", "TextureTarget"],
    "core_utils.engines.textures.output_template": [
        "DeliveryBudget",
        "OutputSpec",
        "OutputTemplate",
        "OutputTemplates",
    ],
    "core_utils.engines.textures.map_compositor": [
        "MapCompositor",
        "BatchResult",
        "NormalOutputMode",
    ],
    "core_utils.engines.textures.map_optimizer": ["MapOptimizer"],
    # Emissive groups as materials: the host-free model each host library
    # drives through its own half (an ``EmissiveGroupsHost``).
    "core_utils.engines.textures.emissive_groups": [
        "EmissiveGroupsModel",
        "EmissiveGroupsHost",
        "PureEmissiveGroupsHost",
    ],
    "core_utils.engines.textures.mat_report": ["MatReport"],
    "core_utils._core_utils": "*",
    "core_utils.help_mixin": "HelpMixin",
    "core_utils.symbol_record": "SymbolRecord",
    # The one engine every reader of the public API goes through: the
    # registries, HelpMixin, the api.* operations, the drift gate.
    "core_utils.api_surface.api_surface": "ApiSurface",
    "core_utils.api_surface.package_surface": [
        "PackageSurface",
        "ModuleSurface",
        "ClassSurface",
    ],
    # One mechanism for retiring public surface, and the only thing in the
    # ecosystem that records WHICH release an alias stops working in.
    "core_utils.deprecation": ["Deprecation", "DeprecationRecord"],
    "core_utils.upstream_patch": ["UpstreamPatch"],
    # Markdown-example rot gate — validates doc code blocks against the live
    # surface (README gates here and downstream build on it).
    "core_utils.doc_audit": "DocAudit",
    "core_utils.package_manager": "PackageManager",
    "core_utils.package_requirement": "PackageRequirement",
    "core_utils.class_property": "ClassProperty",
    # LoggerExt / LevelAwareFormatter are reached by raw module path today
    # (uitk's example wiring, mayatk's scene_audit), which is a published
    # dependency on a private path -- register them so the surface says so.
    "core_utils.logging_mixin": [
        "LoggingMixin",
        "TableMixin",
        "LoggerExt",
        "LevelAwareFormatter",
        "RunLog",
    ],
    # Same case: mayatk's blender_bridge imports ScriptTemplate and the three
    # mode constants straight from this module.
    "core_utils.handoff.script_declaration": "ScriptDeclaration",
    # What a script a bridge runs asks of the host by name (its header's Tool),
    # and the bridge's table of them, read.
    "core_utils.handoff.script_tool": ["ScriptTool", "PureScriptTool", "ScriptTools"],
    "core_utils.handoff.script_template": [
        "ScriptTemplate",
        "SEND_TO",
        "SAVE_AS",
        "ROUND_TRIP",
    ],
    "core_utils.namespace_handler": "NamespaceHandler",
    "core_utils.namedtuple_container": "NamedTupleContainer",
    "core_utils.color": ["Color", "ColorPair", "ColorStops", "Palette"],
    "core_utils.aces_view": ["AcesView"],
    "core_utils.hierarchy_utils.hierarchy_diff": "HierarchyDiff",
    "core_utils.singleton_mixin": "SingletonMixin",
    "core_utils.step_toggle": ["StepToggle"],
    "core_utils.field_rules": ["FieldRules"],
    "core_utils.module_reloader": ["ModuleReloader", "ReloadReport"],
    "core_utils.execution_monitor._execution_monitor": "ExecutionMonitor",
    "core_utils.cancel_scope": ["CancelScope", "OperationCancelled"],
    "core_utils.containment": "Containment",
    # The named, typed actions every front end calls alike (the ops CLI, MCP,
    # panels): a declaration and its published forms, its run context and
    # result payloads, the host seam, and the catalog that discovers,
    # validates and runs them.
    "core_utils.agent_instructions._agent_instructions": "AgentInstructions",
    "core_utils.operation_catalog.operation": [
        "Operation",
        "OperationEntry",
        "OperationCatalogDocument",
    ],
    "core_utils.operation_catalog.op_context": ["OpContext"],
    "core_utils.operation_catalog.outcome": ["Outcome", "Issue", "Change", "OpCall", "OpRequest"],
    "core_utils.operation_catalog.batch_operation_host": [
        "BatchOperationHost",
        "RemoteProject",
        "SceneFiles",
        "PureSceneFiles",
    ],
    "core_utils.operation_catalog.session_operation_host": "SessionOperationHost",
    "core_utils.operation_catalog.remote_operation_host": "RemoteOperationHost",
    "core_utils.python_console": "PythonConsole",
    "core_utils.operation_catalog.operation_host": ["OperationHost", "PureOperationHost"],
    "core_utils.operation_catalog.operation_server": "OperationServer",
    "core_utils.operation_catalog._operation_catalog": "OperationCatalog",
    "core_utils.operation_catalog.operation_provider": "OperationProvider",
    "core_utils.qc_log": ["QcLog", "QcGate", "GateError"],
    "core_utils.status_badge": ["StatusBadge"],
    "core_utils.test_sandbox": ["TestSandbox"],
    # Golden-case documents for every model ported to another language, by
    # name -- what each port's test is held to.
    "core_utils.conformance": ["Conformance"],
    # Exit a DCC-hosted interpreter without running DLL_PROCESS_DETACH, whose
    # static destructors fault in Maya's own teardown and file a crash report
    # on every ordinary exit. os._exit does NOT skip it on Windows, so every
    # entry point that exits from inside a DCC host shares this one.
    "core_utils.process_exit": ["ProcessExit"],
    "core_utils.app_launcher._app_launcher": "AppLauncher",
    "core_utils.x11": "X11",
    "core_utils.app_installer": "AppInstaller",
    "core_utils.handoff.app_handoff": [
        # The carrier vocabulary beside USD_EXTENSIONS: one spelling for every
        # panel (uitk) and every producer (the DCC mixins).
        "CARRIER_PARAM",
        "RIG_MODE_PARAM",
        "REDUCE_KEYS_PARAM",
        "RIG_MODES",
        "RIG_CHOICES",
        "RigChoice",
        "CARRIER_EXTENSIONS",
        "CARRIER_BY_EXTENSION",
        "HandoffBridge",
        "AppSpec",
        "Deliverer",
        "HandoffRequest",
        "Payload",
    ],
    "core_utils.handoff.transfer_options": ["TransferOption", "TransferOptions"],
    # The kit's script-launch half: a rendered script run in the target app, the
    # spec that declares it, its two deliverers and the bridge over them.
    "core_utils.handoff.script_launch": [
        "ScriptLaunchBridge",
        "ScriptLaunchDeliverer",
        "ScriptRunDeliverer",
        "ScriptLaunchSpec",
    ],
    # A file delivered by copying it into a folder another application watches
    # (a game engine's project, a hot folder): the deliverer an app shapes, and
    # the bridge for a file already on disk.
    "core_utils.handoff.folder_delivery": ["FolderDeliverer", "FileDeliveryBridge"],
    # The toolkit an application's child runs, where the person has only their own
    # application's: looked for, and fetched into a private folder on their word.
    "core_utils.handoff.child_packages": ["ChildModule", "ChildPackages"],
    # Importing another application's scene: the conversion, its cache, the bakes a
    # project keeps and the sections every host lands alike; a host subclasses it.
    "core_utils.handoff.foreign_scene": ["ForeignSceneHost", "ForeignSceneImport", "PureForeignSceneHost"],
    # A tool's own document at its payload's head, beyond what the format
    # states: where it rides, the read/write rules, and the sections a tool
    # declares, each at its own version.
    "core_utils.sidecar.sidecar": ["Sidecar"],
    "core_utils.sidecar.sidecar_section": ["SidecarSection"],
    "core_utils.sidecar.sidecar_spec": ["SidecarSpec"],
    # A result reviewed by eye: what an agent marks, what our checks suggest, how often those were right.
    "core_utils.review.issue_mark": ["IssueMark"],
    "core_utils.review.issue_record": ["IssueRecord", "IssueScore", "IssueTrust"],
    "core_utils.review.issue_review": ["IssueReview"],
    # The transfer's sidecar, what an FBX / USD payload has no form for: its
    # section vocabulary and landing order. A section's CONTENTS stay with the
    # codec that owns them (e.g. ShotTransfer for `shots`).
    "core_utils.handoff.manifest": ["HandoffManifest"],
    # The Scope words (selected / all / visible) and their precedence: every
    # bridge panel, the preview push and the bakers resolve through the one
    # rule, each host passing its own scene reads in as lookups.
    "core_utils.handoff.handoff_scope": "HandoffScope",
    # Replay of those sections: an ordered, gated, best-effort-per-step plan
    # with one progress/cancel protocol, so adding a section is a line rather
    # than an edit to a hand-written chain in every consumer.
    "core_utils.handoff.manifest_plan": ["ManifestPlan"],
    # One import's landing: the steps every importer runs, declared once as rows,
    # each run by the part an importer registers for it, under one stop rule.
    "core_utils.handoff.scene_landing": ["LandingStep", "SceneLanding"],
    # The unit a scene is worked in, from one app's to another's: one rule for each host's reader and writer.
    "core_utils.handoff.scene_unit": ["SceneUnit", "SceneImage", "SceneColors"],
    # A scene's census in one shape both hosts count into, and what a trip changed of it.
    "core_utils.handoff.scene_census": ["CensusDifference", "CensusHost", "PureCensusHost", "SceneCensus"],
    # An application on another machine, passed where a blocking run takes an executable.
    "core_utils.handoff.remote_app": "RemoteApp",
    # Blocking run-script-collect-artifact counterpart of ScriptLaunchDeliverer
    # (backs pull-direction bridges, e.g. blendertk's Maya-scene import).
    "core_utils.handoff.script_run": [
        "ScriptRunResult",
        "ScriptRunner",
        "ProgressRelay",
    ],
    # Process/log line-stream primitives (composed by the app-specific
    # connection shells in mayatk/blendertk, e.g. SubstanceConnection).
    "core_utils.process_stream": [
        "OutputStream",
        "ProcessReader",
        "LogTailer",
        "TeeStream",
    ],
    "core_utils.user_config": ["UserConfig"],
    # Ecosystem SSoT for type-based name affixes (mesh -> _GEO, material -> _MAT).
    # Qt-free and DCC-free on purpose: uitk's affix picker resolves against it and
    # cannot import a toolkit, and extapps has no DCC at all.
    "core_utils.naming_convention._naming_convention": [
        "AffixRule",
        "NamingConvention",
    ],
    "core_utils.presets.store": [
        "PresetStore",
        "PresetReadOnlyError",
        "Codec",
        "JSON_CODEC",
    ],
    # Every preset store under the root at once: lock, collections, bundles.
    "core_utils.presets.library": [
        "PresetLibrary",
        "PresetDomain",
        "PresetEntry",
        "ImportPlan",
        "ImportItem",
        "ImportResult",
    ],
    "core_utils.schema_spec": [
        "SchemaSpec",
        "ValidationResult",
        "SchemaError",
        "FieldDoc",
    ],
    "core_utils.template_set": ["TemplateSet"],
    # Generic task/check pipeline base (shared by mayatk/blendertk scene exporters)
    "core_utils.task_factory": "TaskFactory",
    "core_utils.cli": "CLI",
    # Hierarchy utils
    "core_utils.hierarchy_utils.hierarchy_path": "HierarchyPath",
    "core_utils.hierarchy_utils.hierarchy_indexer": "HierarchyIndexer",
    "core_utils.hierarchy_utils.hierarchy_matching": "HierarchyMatching",
    "core_utils.hierarchy_utils.hierarchy_analyzer": [
        "HierarchyDifference",
        "HierarchyAnalyzer",
        "DifferenceType",
    ],
    "core_utils.hierarchy_utils.hierarchy_sync_session": [
        "HierarchySyncSessionBase",
        "HierarchySyncHost",
        "PureHierarchySyncHost",
    ],
    "net_utils.ssh_client": "SSHClient",
    "net_utils.remote_workspace": "RemoteWorkspace",
    "net_utils.credentials": "Credentials",
    "net_utils._net_utils": "NetUtils",
    "net_utils.rpc.client": "RpcClient",
    # Bytes behind an http(s) URL (share links normalized); the seam every
    # path-or-URL loader (manifest CSV, installer download) fetches through.
    "net_utils.remote_file": "RemoteFile",
    # A loopback port at a public HTTPS link, through a tunnel CLI (Cloudflare,
    # Tailscale) -- how a preview, or any local server, is shared by link.
    "net_utils.share_tunnel": "ShareTunnel",
    # Loopback static server + live manifest behind the WebXR/browser preview
    # loop. Localhost is a secure context, so this is all `navigator.xr` needs.
    "net_utils.preview.server": "PreviewServer",
    # Builds the GLB through the shared GlbPipeline and publishes it.
    "net_utils.preview.deliverer": "PreviewDeliverer",
    # ``PreviewBridge`` is the skeleton a DCC binds its export mixin to;
    # ``FilePreviewBridge`` is the host-free peer that previews an FBX or GLB
    # already on disk, so a panel outside any DCC drives the same chain.
    "net_utils.preview.bridge": [
        "PreviewBridge",
        "FilePreviewBridge",
    ],
    # The viewer, headless, for lighting work: a mix's bake swapped into a
    # template and shot -- the ground truth the look-match prediction is held to.
    "net_utils.preview.look_capture": "LookCapture",
    "net_utils.rpc.installer": [
        "PluginInstaller",
        "RpcPluginSpec",
    ],
    "net_utils.rpc.job": ["RpcJob"],
    # The in-application half of the RPC pair (`client` drives it from outside).
    # Exposed here for the plugin that loads in place and can import pythontk;
    # installed plugins stage `plugin_core.py` into their payload instead.
    "net_utils.rpc.plugin_core": ["OpRegistry", "MainThreadMarshaller", "RpcInstances", "RpcPlugin"],
    "str_utils.fuzzy_matcher": "FuzzyMatcher",
    "str_utils.hotkey_utils": "HotkeyUtils",
    # Pure-string rich-tooltip DSL; uitk's TooltipPresenter shows the result.
    "str_utils.tooltip_format": "TooltipFormat",
    "str_utils.report_doc": ["ReportDoc"],
}


# ``bootstrap_package`` derives ``__all__`` automatically from the resolved
# public surface (DEFAULT_INCLUDE), so it never has to be hand-maintained here.
#: Public names that left this package (CODE_STANDARD section 5): no alias, so a
#: read raises MovedNameError naming the new home. ``{name: (new home, version)}``;
#: a move adds its names here in the same change set.
MOVED_NAMES = {
    # Module names that went with what they served (2026-12-31).
    "core_utils.engines.rig_graph.FALLBACKS": ("removed with pythontk.RigPolicy", "0.33.0"),
    "core_utils.engines.rig_graph.DEFAULT_FALLBACK": ("removed with pythontk.RigPolicy", "0.33.0"),
    "core_utils.engines.rig_graph.KINDS": ("pythontk.ReportData (the choices of its kind)", "0.33.0"),
    "RecordNamesConformance": ("pythontk.core_utils.engines.scene_export._record_ids_conformance.RecordIdsConformance", "0.33.0"),
    # A file format is declared one way, whatever converts it.
    "MeshFormat": ("pythontk.FileFormat", "0.33.0"),
    # What a node calls a property a person gave it is asked one way (2026-12-27).
    "MaEval.own_name": ("pythontk.MaNodes.own_name", "0.33.0"),
    "MaMaterials.CLASSIC": ("pythontk.MaMaterials.NODE_TABLE (a classic shader's values)", "0.33.0"),
    # What a target cannot build is baked, and one distance holds every record: no graph ever
    # stated a policy, and what happened to a record is said in one form (2026-12-28).
    "RigPolicy": ("removed: no graph stated one. What cannot be built is baked, and the target says what it builds (pythontk.RigCapability)", "0.33.0"),
    "RigPlanRefused": ("removed with the fallback that raised it: read the plan's report", "0.33.0"),
    "RigGraph.policy": ("removed with pythontk.RigPolicy", "0.33.0"),
    "RigGraph.effective_policy": ("removed with pythontk.RigPolicy", "0.33.0"),
    "RigRecord.policy": ("removed with pythontk.RigPolicy", "0.33.0"),
    "PlanResult.entries": ("pythontk.PlanResult.report (each entry's severity)", "0.33.0"),
    "PlanResult.worst_severity": ("pythontk.PlanResult.report (each entry's severity)", "0.33.0"),
    "ReportEntry.recoverable": ("pythontk.ReportEntry.kind (it says what became of the record)", "0.33.0"),
    "RigVerify.DEMOTED_KINDS": ("pythontk.ReportEntry.DEMOTED", "0.33.0"),
    "RigVerify.PLANNED_KINDS": ("pythontk.ReportEntry.PLANNED", "0.33.0"),
    # What an op is, is stated once for both apps, a host its exceptions only (2026-12-24).
    "RigOpCapability": ("pythontk.RigOp (its rows: RigGraph.OPS; what a host leaves of one: RigCapability.refuses)", "0.33.0"),
    "RigCapability.op": ("pythontk.RigGraph.OPS", "0.33.0"),
    "RigCapability.ops": ("pythontk.RigCapability.builds", "0.33.0"),
    "RigCapability.shapes": ("removed: a target builds a shape where it builds an op of it (pythontk.RigCapability.builds)", "0.33.0"),
    "RigCapability.schema_version": ("removed: nothing read it", "0.33.0"),
    "RigCapability.target_version": ("removed: nothing read it", "0.33.0"),
    # One check of whether two pictures are the same, and where not (2026-12-23).
    "ImgUtils.are_identical": ("pythontk.ImageCheck (limits: ImageLimits.exact())", "0.33.0"),
    # One check of a UV layout, exact, in place of two on a picture of it (2026-12-23).
    "UvTransfer.layout_overlaps": ("pythontk.UvCheck.overlap", "0.33.0"),
    "UvTransfer.LAYOUT_TOLERANCE": ("pythontk.UvCheck.TOLERANCE", "0.33.0"),
    "UvPack.OVERLAP_PROBE": ("removed: islands are held apart exactly, at no size (pythontk.UvCheck.overlap)", "0.33.0"),
    # One measure of how far a mesh strays, exact, in place of three sampled ones (2026-12-22).
    "MeshReduction.deviation": ("pythontk.ShapeCheck.stray", "0.33.0"),
    "MeshReduction.PART_PAIRS": ("removed: a part of any size is read against its own surface (pythontk.TriangleTree)", "0.33.0"),
    "MeshReduction.MEND_SAMPLES": ("removed: a reduction is measured to its farthest point (pythontk.ShapeCheck.stray)", "0.33.0"),
    # What a .ma states is read from the file alone: no section restates it (2026-12-20).
    "MaterialReading.whole_images": ("removed: a material crosses as the shader it is, never as one its images fit", "0.33.0"),
    "MaRecords.own": ("pythontk.SceneRecords.scene_own", "0.33.0"),
    "MaText.COLORS": ("pythontk.MaText.NEW (its defaultColorMgtGlobals)", "0.33.0"),
    "FIDELITIES": ("removed: nothing read it (a mapping's fidelity is its row's own word)", "0.33.0"),
    "ShotStore.land_channels": ("removed: a file states an attribute's keys as its node's own curves", "0.33.0"),
    "ForeignSceneHost.land_channels": ("removed: a file states an attribute's keys as its node's own curves", "0.33.0"),
    "PureForeignSceneHost.land_channels": ("removed: a file states an attribute's keys as its node's own curves", "0.33.0"),
    "HandoffManifest.EMPTIES": ("removed: a writer states its empties itself (pythontk.MaLanding.land's empties)", "0.33.0"),
    "HandoffManifest.TRANSFORMS": ("removed: each node is made of the file (pythontk.MaNodes.node_type)", "0.33.0"),
    "HandoffManifest.CURVES": ("removed: a control lands as the curves it draws", "0.33.0"),
    "HandoffManifest.VISIBILITY": ("removed: each node is made of the file (pythontk.MaNodes.undrawn)", "0.33.0"),
    "HandoffManifest.KEYS": ("removed: a writer states its keys itself (pythontk.MaLanding.land's keys)", "0.33.0"),
    "HandoffManifest.KEY_FAMILIES": ("pythontk.MaLanding.KEY_FAMILIES", "0.33.0"),
    "HandoffManifest.key_channel": ("pythontk.MaLanding.key_channel", "0.33.0"),
    "HandoffManifest.WORLD": ("removed: the file states its sky dome (pythontk.MaReading.world)", "0.33.0"),
    "HandoffManifest.RIG": ("removed: the file states its rig (pythontk.MaReading.apparatus)", "0.33.0"),
    "HandoffManifest.MACHINERY": ("removed: the file states its rig (pythontk.MaReading.apparatus)", "0.33.0"),
    "MaReading.kinds": ("pythontk.MaNodes.node_type", "0.33.0"),
    # A value that plays is replayed from the keys behind it, a lens as a light's (2026-12-21).
    "MaNodes.lens": ("pythontk.MaNodes.replays", "0.33.0"),
    "MaLights.builds": ("removed: ask it of the whole statement (pythontk.MaLightTable.built_as)", "0.33.0"),
    "MaReading.undrawn": ("pythontk.MaNodes.undrawn", "0.33.0"),
    "MaReading.curves": ("removed: a control lands as the curves it draws", "0.33.0"),
    "MaLanding.key": ("pythontk.MaParts.key", "0.33.0"),
    # What Maya's nodes write as numbers is one table for reader, writer and evaluator (2026-12-24).
    "MaRigBuilder.SOLVERS": ("pythontk.MaIk.SOLVERS", "0.33.0"),
    "MaRigBuilder.SPLINE_FRONT": ("pythontk.MaIk.FRONTS", "0.33.0"),
    "MaRigBuilder.SPLINE_TOP": ("pythontk.MaIk.TOPS", "0.33.0"),
    "MaRigBuilder.SPLINE_UP": ("pythontk.MaIk.UP_TYPES", "0.33.0"),
    "UNIT_METRES": ("pythontk.MathUtils.LENGTH_UNIT_FACTORS", "0.33.0"),
    # A .ma is read by its text alone, so the reader asks no protocol of a scene (2026-12-21).
    "MaScene": ("removed: a scene is read from its file (pythontk.MaTextScene)", "0.33.0"),
    "MaTextScene.expression": ("pythontk.MaExpression (an expression as its node holds it)", "0.33.0"),
    "MaIk.stated": ("removed: Maya solves a chain as it opens the file", "0.33.0"),
    "MaLanding.CURVES": ("pythontk.MaParts.CURVES", "0.33.0"),
    "MaLanding.FIXED": ("pythontk.MaParts.FIXED", "0.33.0"),
    "MaLanding.INFINITY": ("pythontk.MaParts.INFINITY", "0.33.0"),
    "MaLanding.INTERPOLATIONS": ("pythontk.MaParts.INTERPOLATIONS", "0.33.0"),
    "MaLanding.LINEAR": ("pythontk.MaParts.LINEAR", "0.33.0"),
    "MaLanding.TANGENTS": ("pythontk.MaParts.TANGENTS", "0.33.0"),
    "MaLanding.NEAREST": ("removed: a light lands as the one it is stated to be (pythontk.MaLights)", "0.33.0"),
    # A material is written as the shader it is, by that shader's own row (2026-12-20).
    "MaShading.SLOTS": ("pythontk.MaShaders.SHADER_ATTRS", "0.33.0"),
    "MaShading.VALUES": ("pythontk.MaShaders.value_attrs", "0.33.0"),
    "MaShading.TURNS": ("removed: a map's scale and bias are its reading's own", "0.33.0"),
    "MaText.WIDTH": ("removed: a run is read by its type's own form (pythontk.MaText.row)", "0.33.0"),
    # A glTF's clips that do not play are kept as every scene's are (2026-12-23).
    "GltfToMa.CLIP": ("pythontk.MaKeyStash", "0.33.0"),
    "GltfToMa.CURVES": ("pythontk.MaKeyStash", "0.33.0"),
    "GltfToMa.KEYED": ("pythontk.MaKeyStash", "0.33.0"),
    "GltfToMa.NODES": ("pythontk.MaKeyStash", "0.33.0"),
    "TransferSections.empties": ("removed: a writer states its empties itself (pythontk.MaLanding.land's empties)", "0.33.0"),
    "TransferSections.transforms": ("removed: each node is made of the file (pythontk.MaNodes.node_type)", "0.33.0"),
    "TransferSections.curves": ("removed: a control lands as the curves it draws", "0.33.0"),
    "TransferSections.visibility": ("removed: each node is made of the file (pythontk.MaNodes.undrawn)", "0.33.0"),
    "TransferSections.keys": ("removed: a writer states its keys itself (pythontk.MaLanding.land's keys)", "0.33.0"),
    "TransferSections.world": ("removed: the file states its sky dome (pythontk.MaReading.world)", "0.33.0"),
    "TransferSections.rig": ("removed: the file states its rig (pythontk.MaReading.apparatus)", "0.33.0"),
    "TransferSections.machinery": ("removed: the file states its rig (pythontk.MaReading.apparatus)", "0.33.0"),
    "TransferSections.lightmap": ("pythontk.LightmapReturn.SPEC (its request section)", "0.33.0"),
    # The file states what these sections did (2026-12-21).
    "EmptyEntry": ("removed: the file states how an Empty draws (pythontk.MaNodes.look)", "0.33.0"),
    "CurveEntry": ("removed: a control lands as the curves it draws (pythontk.MaNodes.splines)", "0.33.0"),
    "WorldEntry": ("removed: the file states its sky (pythontk.MaSky)", "0.33.0"),
    # A bake's request rides the bake's own document, not the transfer's (2026-12-18).
    "HandoffManifest.LIGHTMAP": ("pythontk.LightmapReturn.SPEC (its request section)", "0.33.0"),
    "BakeLightmapEntry": ("pythontk.LightmapReturn (its request section's LightmapRequest)", "0.33.0"),
    # The vector a program computes with is the program form's, which a file's expression reads too.
    "file_utils.ma_file.Vec": ("pythontk.RigProgram.Vec", "0.33.0"),
    # Where a light points is its node's own turn, which the file states (2026-12-17).
    "LightTransfer.AIM": ("removed: the file states the light node's own turn", "0.32.0"),
    "LightTransfer.RIGHT": ("removed: the file states the light node's own turn", "0.32.0"),
    "LightTransfer.AXIS_UP": ("removed: the file states the light node's own turn", "0.32.0"),
    "LightTransfer.AXES_UP": ("removed: the file states the light node's own turn", "0.32.0"),
    "RigGraph.iter_edges": ("pythontk.RigGraph.iter_channel_edges", "0.32.0"),
    # A flat wrapper over the class it fronted (CODE_STANDARD section 4).
    "reload_package": ("pythontk.ModuleReloader().reload", "0.19.0"),
    # The graph's own check, renamed when the graph took the schema base, whose
    # ``validate(document)`` checks a saved document's shape (``SchemaSpec``).
    "RigGraph.validate": ("pythontk.RigGraph.problems", "0.32.0"),
    # Generic names off the root, on the class that owns them (the policy above).
    "Kind": ("pythontk.SceneRecords.Kind", "0.19.0"),
    "Merge": ("pythontk.SceneRecords.Merge", "0.19.0"),
    "Op": ("pythontk.MapOptimizer.Op", "0.19.0"),
    # Aliased off the root while the released extapps imported them (from 2026-10-29, due
    # out at 0.20.0); no extapps release since 0.9.0 does, so the window closed 2026-11-28.
    "Call": ("pythontk.RpcJob.Call", "0.27.0"),
    "Result": ("pythontk.RpcJob.Result", "0.27.0"),
    # Removed with the "speedrun" translation (2026-10-27, no replacement): a
    # retired template name now raises FileNotFoundError in load_mapping.
    "Mapping.retired": (
        "pythontk.core_utils.engines.shots.manifest.mapping.Mapping.load_mapping",
        "0.19.0",
    ),
    # The Scene Exporter panel reads its own rows (pythontk knows no Qt).
    "ExportProfile.read_values": (
        "tentacle.slots.tools.scene_exporter.SceneExporterSlots",
        "0.19.0",
    ),
    "ExportProfile.value_method": (
        "tentacle.slots.tools.scene_exporter.SceneExporterSlots",
        "0.19.0",
    ),
    "ExportProfile.CHECKBOX": (
        "tentacle.slots.tools.scene_exporter.SceneExporterSlots",
        "0.19.0",
    ),
    # Where a node-keyed record lists its nodes, declared on the record itself.
    "FbxMedia.NODE_ENTRIES": ("pythontk.RecordSpec.nodes", "0.19.0"),
    # The scene sidecar's material sections: the FBX's materials record states
    # every material (removed 2026-10-31).
    "MeshConvert.apply_scene_sidecar": ("pythontk.MeshConvert.apply_glb_materials", "0.19.0"),
    "MeshConvert.SIDECAR_APPLIERS": ("pythontk.MeshConvert.apply_glb_materials", "0.19.0"),
    "MeshConvert.embed_scene_sidecar": ("pythontk.MeshConvert.embed_glb_handoff", "0.19.0"),
    "MeshConvert.sidecar_foreign_packings": ("pythontk.MapFactory.foreign_packings", "0.19.0"),
    # The per-channel writers those sections ran (removed 2026-10-31).
    "MeshConvert.set_glb_base_color": ("pythontk.MeshConvert.apply_glb_materials", "0.19.0"),
    "MeshConvert.set_glb_emissive": ("pythontk.MeshConvert.apply_glb_materials", "0.19.0"),
    "MeshConvert.set_glb_metallic_roughness": ("pythontk.MeshConvert.apply_glb_materials", "0.19.0"),
    "MeshConvert.set_glb_alpha_mode": ("pythontk.MeshConvert.apply_glb_materials", "0.19.0"),
    "MeshConvert.set_glb_unlit": ("pythontk.MeshConvert.apply_glb_materials", "0.19.0"),
    # The host seam's one convention: a <Domain>Host Protocol beside the model,
    # a Pure<Domain>Host default, a HOST class attribute (2026-11-01).
    "EmissiveGroupsAdapter": ("pythontk.EmissiveGroupsHost", "0.19.0"),
    "EmissiveGroupsModel.adapter": ("pythontk.EmissiveGroupsModel.HOST", "0.19.0"),
    # The removed tasks["version"] pattern it carried: the Output Filename's own
    # {n} counter states a version (removed 2026-11-01).
    "ExportRun.version_format": ("pythontk.ExportProfile.VERSION_TOKEN", "0.19.0"),
    # One take per shot (2026-11-05): a file's takes are its shots, named after
    # them, so the Animation Clips modes (full / shots / both), the shot record's
    # frame ranges and the whole-timeline clip bookkeeping retire. Take ranges
    # at export time are the store's; after the write, the file's own.
    "ExportProfile.ANIMATION_CLIPS_OPTIONS": ("pythontk.ShotStore.declared_takes", "0.21.0"),
    "ExportRun.clip_mode": ("pythontk.ShotStore.declared_takes", "0.21.0"),
    "ExportRun.animation_clips_mode": ("pythontk.ExportRun.splits_takes", "0.21.0"),
    "ExportContext.clip_mode": ("pythontk.ShotStore.declared_takes", "0.21.0"),
    "ExportContext.clip_span": ("pythontk.FbxFile.take_spans", "0.21.0"),
    "SceneRecords.declared_takes": ("pythontk.ShotStore.declared_takes", "0.21.0"),
    "ShotStore.CLIP_MODE_KEY": ("pythontk.ShotStore.declared_takes", "0.21.0"),
    "MeshConvert.apply_glb_clips": ("pythontk.MeshConvert.apply_glb_animations", "0.21.0"),
    "MeshConvert.clip_spans": ("pythontk.FbxFile.take_spans", "0.21.0"),
    "MeshConvert.SHOT_CLIP_MODE_KEY": ("pythontk.ShotStore.declared_takes", "0.21.0"),
    "MeshConvert.ANIMATION_CLIP_MODES": ("pythontk.ShotStore.declared_takes", "0.21.0"),
    "MeshConvert.DEFAULT_CLIP_SPAN": ("pythontk.FbxFile.take_spans", "0.21.0"),
    "MeshConvert.CLIP_SPAN_DRIFT_FRAMES": ("pythontk.FbxFile.take_spans", "0.21.0"),
    "GlbClips.rebuild": ("pythontk.MeshConvert.apply_glb_animations", "0.21.0"),
    "ExportVerifier.check_clip_origin": (
        "pythontk.ExportVerifier.check_clips_vs_takes",
        "0.21.0",
    ),
    # One layout, two containers (2026-11-05): a GLB carries the 'animation'
    # record as it stands, each shot joined to the animation of its clip's
    # name, so the block that bound the shots to animation indices retires.
    "AnimationBlock": ("pythontk.AnimationRecord", "0.21.0"),
    "AnimationBlockClip": ("pythontk.AnimationRecord", "0.21.0"),
    # The 'audio' record v3 (2026-11-05): cues per clip in seconds, each with
    # its sound by the delivered file's name, its offset and its stop -- so
    # the frame scoping of one event per start retires, and the FBX reader
    # names the delivered sound files rather than track names.
    "AudioUtils.scope_events": ("pythontk.AudioUtils.clip_cues", "0.21.0"),
    "FbxMedia.audio_events": ("pythontk.FbxMedia.audio_sounds", "0.21.0"),
    # The 'render_effects' record v2 (2026-11-05): it names channels and the
    # curves ride the takes on their proxies, so the writers placing record
    # ramps per clip by frame retire for the one reading the file's curves.
    "GlbFades.apply": ("pythontk.GlbFades.apply_curves", "0.21.0"),
    "GlbFades.apply_channels": ("pythontk.GlbFades.apply_curves", "0.21.0"),
    # Emissive groups become materials (2026-11-07): a group's faces wear a
    # copy of their material per group, its emission keyed by the weight, so
    # the masks (vertex colors, the _EMask texture), the slots and the
    # emissive_groups record retire; an old scene converts in one action.
    "RegionGroup": ("pythontk.EmissiveGroupsModel", "0.21.0"),
    "RegionGroupRegistry": ("pythontk.EmissiveGroupsModel", "0.21.0"),
    "RegionMaskPacker": ("pythontk.EmissiveGroupsModel.convert_legacy", "0.21.0"),
    "EmissiveGroupsRecord": ("pythontk.RenderEffectsRecord", "0.21.0"),
    "EmissiveGroupsModel.set_default": ("pythontk.EmissiveGroupsModel.set_weight", "0.21.0"),
    "EmissiveGroupsModel.make_weights_keyable": ("pythontk.EmissiveGroupsModel.key_weight", "0.21.0"),
    "EmissiveGroupsModel.remove_keyable_weights": ("pythontk.EmissiveGroupsModel.remove_keys", "0.21.0"),
    "EmissiveGroupsModel.weight_attrs": ("pythontk.EmissiveGroupsModel.list_groups", "0.21.0"),
    "EmissiveGroupsModel.compact_slots": ("pythontk.EmissiveGroupsModel.convert_legacy", "0.21.0"),
    "EmissiveGroupsModel.bake_vertex_colors": ("pythontk.EmissiveGroupsModel.convert_legacy", "0.21.0"),
    "EmissiveGroupsModel.bake_mask": ("pythontk.EmissiveGroupsModel.convert_legacy", "0.21.0"),
    "EmissiveGroupsModel.export_record": ("pythontk.EmissiveGroupsModel.render_effect_materials", "0.21.0"),
    "EmissiveGroupsModel.refresh_export_metadata": ("pythontk.EmissiveGroupsModel.render_effect_materials", "0.21.0"),
    "EmissiveGroupsModel.merge_carrier": ("pythontk.EmissiveGroupsModel.transfer_in", "0.21.0"),
    "EmissiveGroupsModel.discard_carrier": ("pythontk.EmissiveGroupsModel.transfer_in", "0.21.0"),
    "SceneRecords.EMISSIVE_GROUPS": ("pythontk.SceneRecords.VISIBILITY", "0.21.0"),
    # The host seam those masks spoke (stores, carrier weights, color sets,
    # mask bakes) gives way to the material seam: each old member to the one
    # that now does its job, or, for the masks, to the conversion's removal.
    "EmissiveGroupsHost.add_members": ("pythontk.EmissiveGroupsHost.assign", "0.21.0"),
    "EmissiveGroupsHost.remove_members": ("pythontk.EmissiveGroupsHost.delete_material", "0.21.0"),
    "EmissiveGroupsHost.members": ("pythontk.EmissiveGroupsHost.material_faces", "0.21.0"),
    "EmissiveGroupsHost.membership_stores": ("pythontk.EmissiveGroupsHost.legacy_store_names", "0.21.0"),
    "EmissiveGroupsHost.carrier_weights": ("pythontk.EmissiveGroupsHost.copies", "0.21.0"),
    "EmissiveGroupsHost.weight_exists": ("pythontk.EmissiveGroupsHost.copies", "0.21.0"),
    "EmissiveGroupsHost.ensure_weight": ("pythontk.EmissiveGroupsHost.set_emission", "0.21.0"),
    "EmissiveGroupsHost.delete_weight": ("pythontk.EmissiveGroupsHost.clear_emission_keys", "0.21.0"),
    "EmissiveGroupsHost.sync_weight": ("pythontk.EmissiveGroupsHost.set_emission", "0.21.0"),
    "EmissiveGroupsHost.key_weight": ("pythontk.EmissiveGroupsHost.key_emission", "0.21.0"),
    "EmissiveGroupsHost.foreign_color_sets": ("pythontk.EmissiveGroupsHost.remove_legacy", "0.21.0"),
    "EmissiveGroupsHost.write_colors": ("pythontk.EmissiveGroupsHost.remove_legacy", "0.21.0"),
    "EmissiveGroupsHost.uv_triangles": ("pythontk.EmissiveGroupsHost.remove_legacy", "0.21.0"),
    "EmissiveGroupsHost.mask_path": ("pythontk.EmissiveGroupsHost.remove_legacy", "0.21.0"),
    "EmissiveGroupsHost.object_names": ("pythontk.EmissiveGroupsHost.faces", "0.21.0"),
    "EmissiveGroupsHost.face_count": ("pythontk.EmissiveGroupsHost.material_faces", "0.21.0"),
    "EmissiveGroupsHost.mesh": ("pythontk.EmissiveGroupsHost.material", "0.21.0"),
    "EmissiveGroupsHost.merge_stores": ("pythontk.EmissiveGroupsHost.copies", "0.21.0"),
    "EmissiveGroupsHost.discard_stores": ("pythontk.EmissiveGroupsHost.remove_legacy", "0.21.0"),
    "EmissiveGroupsHost.publish": ("pythontk.EmissiveGroupsModel.render_effect_materials", "0.21.0"),
    "PureEmissiveGroupsHost.add_members": ("pythontk.PureEmissiveGroupsHost.assign", "0.21.0"),
    "PureEmissiveGroupsHost.remove_members": ("pythontk.PureEmissiveGroupsHost.delete_material", "0.21.0"),
    "PureEmissiveGroupsHost.members": ("pythontk.PureEmissiveGroupsHost.material_faces", "0.21.0"),
    "PureEmissiveGroupsHost.membership_stores": ("pythontk.PureEmissiveGroupsHost.legacy_store_names", "0.21.0"),
    "PureEmissiveGroupsHost.carrier_weights": ("pythontk.PureEmissiveGroupsHost.copies", "0.21.0"),
    "PureEmissiveGroupsHost.weight_exists": ("pythontk.PureEmissiveGroupsHost.copies", "0.21.0"),
    "PureEmissiveGroupsHost.ensure_weight": ("pythontk.PureEmissiveGroupsHost.set_emission", "0.21.0"),
    "PureEmissiveGroupsHost.delete_weight": ("pythontk.PureEmissiveGroupsHost.clear_emission_keys", "0.21.0"),
    "PureEmissiveGroupsHost.sync_weight": ("pythontk.PureEmissiveGroupsHost.set_emission", "0.21.0"),
    "PureEmissiveGroupsHost.key_weight": ("pythontk.PureEmissiveGroupsHost.key_emission", "0.21.0"),
    "PureEmissiveGroupsHost.foreign_color_sets": ("pythontk.PureEmissiveGroupsHost.remove_legacy", "0.21.0"),
    "PureEmissiveGroupsHost.write_colors": ("pythontk.PureEmissiveGroupsHost.remove_legacy", "0.21.0"),
    "PureEmissiveGroupsHost.uv_triangles": ("pythontk.PureEmissiveGroupsHost.remove_legacy", "0.21.0"),
    "PureEmissiveGroupsHost.mask_path": ("pythontk.PureEmissiveGroupsHost.remove_legacy", "0.21.0"),
    "PureEmissiveGroupsHost.object_names": ("pythontk.PureEmissiveGroupsHost.faces", "0.21.0"),
    "PureEmissiveGroupsHost.face_count": ("pythontk.PureEmissiveGroupsHost.material_faces", "0.21.0"),
    "PureEmissiveGroupsHost.mesh": ("pythontk.PureEmissiveGroupsHost.material", "0.21.0"),
    "PureEmissiveGroupsHost.merge_stores": ("pythontk.PureEmissiveGroupsHost.copies", "0.21.0"),
    "PureEmissiveGroupsHost.discard_stores": ("pythontk.PureEmissiveGroupsHost.remove_legacy", "0.21.0"),
    "PureEmissiveGroupsHost.publish": ("pythontk.EmissiveGroupsModel.render_effect_materials", "0.21.0"),
    "ENCODING_CHANNELS": ("pythontk.EmissiveGroupsModel.convert_legacy", "0.21.0"),
    "ENCODING_ID": ("pythontk.EmissiveGroupsModel.convert_legacy", "0.21.0"),
    "ENCODING_VERTEX_COLOR": ("pythontk.EmissiveGroupsModel.convert_legacy", "0.21.0"),
    "SLOT_CHANNELS": ("pythontk.EmissiveGroupsModel.convert_legacy", "0.21.0"),
    "EmissiveGroupsEntry": ("pythontk.RenderEffectsRecord", "0.21.0"),
    # The 'lightmaps' record v3 (2026-11-07): one layout, two containers -- a
    # GLB carries the record as it stands, its files by bufferView name
    # (SceneRecords.GLB_MEDIA), so the index-bound block retires; the probe's
    # files are the delivery's in both containers, named for what they are.
    "LightmapsBlock": ("pythontk.LightmapRecord", "0.21.0"),
    "LightmapsBlockMaterial": ("pythontk.LightmapRecord", "0.21.0"),
    "LightmapsBlockProbe": ("pythontk.LightmapRecord", "0.21.0"),
    "LightmapsBlockHighlight": ("pythontk.LightmapRecord", "0.21.0"),
    "MeshConvert.FBX_HIGHLIGHT_NAME": ("pythontk.MeshConvert.HIGHLIGHT_COPY_NAME", "0.21.0"),
    # The GLB build carries that record and its files (2026-11-07): it binds
    # no material and clones none, so the block's builder, the clone marker
    # and the probe's separate embed go; the WebXR viewer binds at load.
    "MeshConvert.lightmaps_block": ("pythontk.SceneRecords.LIGHTMAPS", "0.21.0"),
    "MeshConvert.embed_glb_lightmap_probe": ("pythontk.MeshConvert.apply_glb_lightmaps", "0.21.0"),
    "MeshConvert.LIGHTMAP_CLONE_SUFFIX": ("pythontk.MeshConvert.lit_nodes", "0.21.0"),
    # The probe's highlight copies are the lightmaps record's own row's on
    # every carrier (2026-11-07), so the per-carrier text that said them --
    # empty on both since -- goes with its lighting clause.
    "HandoffCarrier.highlights": ("pythontk.SceneRecords.LIGHTMAPS.clauses", "0.21.0"),
    # The 'shadows' record v3 (2026-11-07): one layout, two containers -- a
    # GLB carries the record as it stands, its maps by bufferView name
    # (SceneRecords.GLB_MEDIA), so the index-bound block retires; the plane's
    # fields are one shape (no carrier shares them any more).
    "ShadowBlock": ("pythontk.ShadowRecord", "0.21.0"),
    "ShadowBlockPlane": ("pythontk.ShadowRecord", "0.21.0"),
    "ShadowBlockHorizon": ("pythontk.ShadowRecord", "0.21.0"),
    "ShadowPlaneModel": ("pythontk.ShadowRecord", "0.21.0"),
    # The GLB build carries that record and its files (2026-11-07): nothing is
    # bound by index and no glTF texture is made, so the sampler the horizon
    # map's texture took goes; a reader samples the map as the record says it
    # is read (whole texels: the WebXR viewer's texture, no mipmaps, clamped).
    "MeshConvert.SHADOW_DATA_SAMPLER": ("pythontk.SceneRecords.SHADOWS", "0.21.0"),
    # The 'articulation' record v2 (2026-11-08): one layout, two containers --
    # a GLB carries the record as it stands, its joints and parts bound by
    # name, so the index-bound block (and the aliases it was renamed from)
    # retires; the record is in meters (glTF's frame), so no runtime measures
    # its unit off the rest pose.
    "ArticulationBlock": ("pythontk.ArticulationRecord", "0.21.0"),
    "ArticulationBlockRig": ("pythontk.ArticulationRecord", "0.21.0"),
    "ArticulationBlockJoint": ("pythontk.ArticulationRecord", "0.21.0"),
    "ArticulationBlockGrab": ("pythontk.ArticulationRecord", "0.21.0"),
    "ArticulationModel.scale_of": ("pythontk.SceneRecords.FRAME", "0.21.0"),
    # The GLB block machinery retires whole with it (2026-11-08): articulation
    # was the last record a GLB carried bound to its indices, so a GLB carries
    # each record it carries as it stands (RecordSpec.glb_verbatim; False for
    # the deliverables a GLB states otherwise -- materials, as glTF's own; the
    # handoff, the GLB's own -- and every private record) -- nothing declares
    # a block, its node fields or its version apart from its record's, and no
    # build pass renumbers one when it removes nodes. A block version is its
    # record's: SceneRecords.resolve(item).version.
    "RecordSpec.glb": ("pythontk.RecordSpec.glb_verbatim", "0.21.0"),
    "SceneRecords.glb_shape": ("pythontk.SceneRecords.shape", "0.21.0"),
    "SceneRecords.glb_version": ("pythontk.SceneRecords.resolve", "0.21.0"),
    "SceneRecords.block_problems": ("pythontk.SceneRecords.problems", "0.21.0"),
    # Held as working aliases until 0.22.0 (the HELD_UNTIL_0_22 table, noticed
    # 2026-10-24, its window closed 2026-11-23), deleted 2026-11-26 with their
    # modules (scene_export/_retired.py, geo_utils/articulation/_retired.py,
    # textures/region_masks.py). The table's own row says where its rows went.
    "GlbBlock": ("pythontk.RecordSpec.glb_verbatim", "0.26.0"),
    "WebProjection": ("pythontk.RecordSpec.glb_verbatim", "0.26.0"),
    "record_block": ("pythontk.RecordSpec.glb_verbatim", "0.26.0"),
    "RecordSpec.web": ("pythontk.RecordSpec.glb_verbatim", "0.26.0"),
    "SceneRecords.web_shape": ("pythontk.SceneRecords.shape", "0.26.0"),
    "ArticulationWeb": ("pythontk.ArticulationRecord", "0.26.0"),
    "ArticulationWebRig": ("pythontk.ArticulationRecord", "0.26.0"),
    "ArticulationWebJoint": ("pythontk.ArticulationRecord", "0.26.0"),
    "ArticulationWebGrab": ("pythontk.ArticulationRecord", "0.26.0"),
    "RegionMaskManifest": ("pythontk.EmissiveGroupsModel.render_effect_materials", "0.26.0"),
    "MeshConvert.ANIMATION_WEB_VERSION": ("pythontk.SceneRecords.SHOTS.version", "0.26.0"),
    "MeshConvert.SHADOW_WEB_NODE_FIELDS": ("pythontk.SceneRecords.SHADOWS.nodes", "0.26.0"),
    "MeshConvert.ARTICULATION_WEB_NODE_FIELDS": ("pythontk.SceneRecords.ARTICULATION.nodes", "0.26.0"),
    "HELD_UNTIL_0_22": ("pythontk.MOVED_NAMES (its rows moved there)", "0.26.0"),
    # The build sheet's words named for their family at its most general: a
    # placing row's pointer is a pointer, whatever is drawn at it.
    "ManifestPlacement.ARROW": ("pythontk.ManifestPlacement.POINTER", "0.27.0"),
    "SpotPlacement.ARROW": ("pythontk.SpotPlacement.POINTER", "0.27.0"),
    # Removed with no caller left (2026-12-03), each a narrower copy of the
    # call named: detection's regions are defined one by one (``define_shot``);
    # an end grown without its keys, and a duration, are bounds given whole.
    "ShotStore.detect_and_define": ("pythontk.ShotStore.detect_regions", "0.28.0"),
    "ShotSequencer.expand_shot": (
        "pythontk.ShotSequencer.resize_shot_bounds",
        "0.28.0",
    ),
    "ShotSequencer.set_shot_duration": ("pythontk.ShotSequencer.resize_shot", "0.28.0"),
    # Removed with no caller left (2026-12-03), each a restatement of the
    # Pillow call named, with defects of its own (fill overwrote the caller's
    # image; convert_rgb_to_gray misread a grayscale one).
    "ImgUtils.set_contrast": ("PIL.ImageEnhance.Contrast", "0.28.0"),
    "ImgUtils.convert_rgb_to_hsv": ("PIL.Image.Image.convert('HSV')", "0.28.0"),
    "ImgUtils.convert_rgb_to_gray": ("PIL.Image.Image.convert('L')", "0.28.0"),
    "ImgUtils.fill": ("PIL.Image.new(mode, size, color)", "0.28.0"),
    "ImgUtils.im_help": ("help(PIL.Image.Image)", "0.28.0"),
    # Kept "for one release" in prose from 2026-09, with no notice and no
    # caller left: the windows closed long ago (2026-12-04).
    "HorizonMap": ("pythontk.HeightFieldMap", "0.28.0"),
    "ShotPlanner.objects_to_adopt": (
        "pythontk.core_utils.engines.shots.shot_apply.ShotApply.apply (objects_for)",
        "0.28.0",
    ),
    # Tests alone called it (2026-12-29); one shot's move is a shift of one.
    "ShotPlanner.plan_pivot_move": ("pythontk.ShotPlanner.plan_shift", "0.33.0"),
    "MeshConvert.OPTIMIZE_WORKERS": ("pythontk.ImgUtils.ENCODE_WORKERS", "0.28.0"),
    "PointerChannel.color_key": (
        "pythontk.file_utils.mesh_convert.glb.fades.PointerChannel.color_stops",
        "0.28.0",
    ),
    "DEFAULT_COLOR": (
        "pythontk.file_utils.mesh_convert.glb.fades.PointerChannel.color_stops (each stop's fallback)",
        "0.28.0",
    ),
    # Removed with no caller left (2026-12-04): the round trip whose target
    # edits the payload in place, judged by the file having changed. A round
    # trip is declared on run_spec; its target writes a new file _ingest reads.
    "ScriptRoundTripDeliverer": (
        "pythontk.ScriptRunDeliverer (a run_spec declaring ROUND_TRIP)",
        "0.29.0",
    ),
    "ScriptLaunchBridge.round_trip_spec": (
        "pythontk.ScriptLaunchBridge.run_spec (its modes naming ROUND_TRIP)",
        "0.29.0",
    ),
    "REWRITTEN": (
        "pythontk.ScriptRunner.run_script_in_place (a file the run edits and saves over)",
        "0.29.0",
    ),
    "CREATED": (
        "pythontk.ScriptRunner.run_script_to_artifact (a file the run creates)",
        "0.29.0",
    ),
    # The light rig is version 2 (2026-12-05): a light is its statement in
    # UsdLux's terms, built and read by each host's light statement adapter.
    "LightRigHost.defaults": (
        "pythontk.LightStatement.fallback (a key left out is UsdLux's fallback)",
        "0.29.0",
    ),
    "PureLightRigHost.defaults": (
        "pythontk.LightStatement.fallback (a key left out is UsdLux's fallback)",
        "0.29.0",
    ),
    "LightRigHost.gobo_filter": (
        "pythontk.LightRigPayload.upgrade (a version 2 light holds no gobo; the upgrade names one)",
        "0.29.0",
    ),
    "PureLightRigHost.gobo_filter": (
        "pythontk.LightRigPayload.upgrade (a version 2 light holds no gobo; the upgrade names one)",
        "0.29.0",
    ),
    "LightRig.TYPES": ("pythontk.LightStatement.TYPES (a version 2 light's type)", "0.29.0"),
    "LightRig.HOST_TYPES": (
        "pythontk.LightStatement.TYPES (a version 2 light's type)",
        "0.29.0",
    ),
    "LightRig.KELVIN_ATTRS": (
        "pythontk.LightStatement (enableColorTemperature, colorTemperature)",
        "0.29.0",
    ),
    "LightRig.NOTES": ("pythontk.LightRigLight.NOTES (version 1's notes)", "0.29.0"),
    # lightmaps is version 4 (2026-12-05): a delivery's record carries no
    # light; the highlight pass takes the export's lights in memory.
    "LightmapBakedLight": (
        "pythontk.LightStatement (an export's light, handed to the highlight pass in memory)",
        "0.29.0",
    ),
    # render_effects is version 3 (2026-12-06): the record states each curve
    # per take, in seconds, so no curve proxy is staged in a scene, written
    # into an FBX, read off it or stripped from a GLB, and no build overlay
    # states a still write's curves: the write states the take it plays.
    "Transport.parse": ("pythontk.SceneRecords.VISIBILITY (a curve names its target)", "0.31.0"),
    "Transport.proxy_name": ("pythontk.SceneRecords.VISIBILITY (a curve names its target)", "0.31.0"),
    "Transport.marker": ("pythontk.SceneRecords.VISIBILITY (no proxy rides a file)", "0.31.0"),
    "Transport.separator": ("pythontk.SceneRecords.VISIBILITY (no proxy rides a file)", "0.31.0"),
    "EmissiveGroupsModel.stage_export_proxies": (
        "pythontk.EmissiveGroupsModel.render_effect_materials (the record states each copy)",
        "0.31.0",
    ),
    "EmissiveGroupsModel.scope_export_proxies": (
        "pythontk.EmissiveGroupsModel.render_effect_materials (the record states each copy)",
        "0.31.0",
    ),
    "EmissiveGroupsModel.remove_export_proxies": (
        "pythontk.EmissiveGroupsModel.render_effect_materials (no proxy is staged)",
        "0.31.0",
    ),
    "EmissiveGroupsHost.stage_emission_proxy": (
        "pythontk.EmissiveGroupsModel.render_effect_materials (no proxy is staged)",
        "0.31.0",
    ),
    "EmissiveGroupsHost.emission_proxies": (
        "pythontk.EmissiveGroupsModel.render_effect_materials (no proxy is staged)",
        "0.31.0",
    ),
    "EmissiveGroupsHost.remove_emission_proxies": (
        "pythontk.EmissiveGroupsModel.render_effect_materials (no proxy is staged)",
        "0.31.0",
    ),
    "PureEmissiveGroupsHost.stage_emission_proxy": (
        "pythontk.EmissiveGroupsModel.render_effect_materials (no proxy is staged)",
        "0.31.0",
    ),
    "PureEmissiveGroupsHost.emission_proxies": (
        "pythontk.EmissiveGroupsModel.render_effect_materials (no proxy is staged)",
        "0.31.0",
    ),
    "PureEmissiveGroupsHost.remove_emission_proxies": (
        "pythontk.EmissiveGroupsModel.render_effect_materials (no proxy is staged)",
        "0.31.0",
    ),
    # Which fields of a record name a file is the record's own (2026-12-06): a
    # GLB's and a USD's files are found by it as an FBX's are.
    "FbxMedia.DEPENDENCY_FIELDS": ("pythontk.SceneRecords.with_files (each record's RecordSpec.files)", "0.31.0"),
    "FbxMedia.named_files": ("pythontk.SceneRecords.named_files", "0.31.0"),
    "MeshConvert.render_effect_curves": ("pythontk.MeshConvert.record_curves", "0.31.0"),
    "MeshConvert.take_preview_curves": ("pythontk.MeshConvert.record_curves", "0.31.0"),
    "MeshConvert.effect_preview_curves": (
        "pythontk.MeshConvert.clip_effect_curves (a still write states its take: ExportContext.take_window)",
        "0.31.0",
    ),
    "MeshConvert.strip_glb_curve_proxies": ("pythontk.MeshConvert.record_curves (no proxy rides a file)", "0.31.0"),
    "MeshConvert.EFFECT_PREVIEW_KEY": ("pythontk.SceneRecords.VISIBILITY (a preview states a record)", "0.31.0"),
    "MeshConvert.CURVE_PROXY_MARKER": ("pythontk.SceneRecords.VISIBILITY (no proxy rides a file)", "0.31.0"),
    "GlbFades.carriers": ("pythontk.core_utils.engines.scene_export.record_ids.RecordIds.find (by id)", "0.31.0"),
    # Every reader finds an object by the id it carries (2026-12-29): no rule matches one by its name.
    "Transport.join": ("pythontk.core_utils.engines.scene_export.record_ids.RecordIds.find (by id)", "0.35.0"),
    "Transport.target_name": ("pythontk.SceneRecords.VISIBILITY (a curve's `target`, and `target_id` beside it)", "0.35.0"),
    "NodeNames.TEXT": ("pythontk.core_utils.engines.scene_export.record_ids.RecordIds.TEXT", "0.35.0"),
    "ExportSnapshot.EXCLUDED": ("pythontk.HandoffRecord.EXCLUDED", "0.31.0"),
    # A payload goes with everything beside it under its name (2026-12-06).
    "HandoffBridge.PAYLOAD_SIDECARS": ("pythontk.TempArtifacts.reclaim", "0.31.0"),
    # An engine works on its own: panel wording goes to its panels (2026-12-09).
    "ShotReport": ("tentacle.slots.tools._shots.report.ShotReport", "0.31.0"),
    "core_utils.engines.shots.EPSILON": ("removed: the report's own tolerance, gone with ShotReport", "0.31.0"),
    # A hand-off carries each hand-set curve whole where its file states no
    # keys (2026-12-14); an FBX states its steps itself.
    "HandoffManifest.STEPPED_KEYS": (
        "pythontk.MaLanding.land's keys (each hand-set curve whole, where the carrier states no keys)",
        "0.32.0",
    ),
    # A manifest is a generic sidecar document read by the transfer's template
    # (2026-12-15): HandoffManifest.read / of / build return a ptk.Sidecar,
    # which holds what a manifest instance held.
    "HandoffManifest.HOLDERS": ("pythontk.Sidecar.HOLDERS", "0.32.0"),
    # A skeleton crosses as authored: the pull no longer flattens it (2026-12-15).
    "HandoffManifest.BONES": ("removed: the file states each skeleton's own hierarchy", "0.32.0"),
    # A skin's method is the file's own fact (an FBX's SkinningType, UsdSkel's
    # skinningMethod), which every import reads there (2026-12-15).
    "HandoffManifest.SKINS": ("pythontk.FbxFile.skinning_methods (the file states each skin's method)", "0.32.0"),
    "HandoffManifest.SKINNING_METHODS": ("pythontk.FbxFile.SKINNING_TYPES", "0.32.0"),
    "HandoffManifest.carries": ("pythontk.Sidecar.carries", "0.32.0"),
    "HandoffManifest.data": ("pythontk.Sidecar.data", "0.32.0"),
    "HandoffManifest.path": ("pythontk.Sidecar.path", "0.32.0"),
    "HandoffManifest.payload_path": ("pythontk.Sidecar.payload_path", "0.32.0"),
    "HandoffManifest.present": ("pythontk.Sidecar.present", "0.32.0"),
    "HandoffManifest.refused": ("pythontk.Sidecar.refused", "0.32.0"),
    "HandoffManifest.unreadable": ("pythontk.Sidecar.unreadable", "0.32.0"),
    "HandoffManifest.version": ("pythontk.Sidecar.version", "0.32.0"),
    "HandoffManifest.write": ("pythontk.Sidecar.write", "0.32.0"),
    "HandoffManifest.fold": ("pythontk.Sidecar.fold, with HandoffManifest.SPEC", "0.33.0"),
    # A transfer is a scene file of the receiver's own (2026-12-17), which states
    # its shared meshes and its shading groups: no section restates them.
    "HandoffManifest.INSTANCES": ("removed: the file states which objects share a mesh", "0.32.0"),
    "HandoffManifest.format": ("removed: the file states which objects share a mesh", "0.32.0"),
    "HandoffManifest.FORMAT_KEY": ("removed: the file states which objects share a mesh", "0.32.0"),
    "HandoffManifest.FORMAT_NAMES": ("removed: the file states which objects share a mesh", "0.32.0"),
    "HandoffManifest.FORMAT_PATHS": ("removed: the file states which objects share a mesh", "0.32.0"),
    "HandoffManifest.SHADING_GROUPS": ("removed: the file states its own shading groups", "0.32.0"),
    # Nothing called them (2026-12-16): a rebuilt rig is measured frame by frame
    # where it is built, and a conversion's cache is keyed by the code that makes it.
    "RigVerify.compare_frames": ("pythontk.RigVerify.compare (per frame; the worst is the largest)", "0.32.0"),
    "RigTransfer.capability_key": ("pythontk.CachedArtifact.code_key (what a cached conversion is keyed by)", "0.32.0"),
    "ExportContext.HANDOFF": ("pythontk.ExportContext.PIPELINE (every write runs every producer; what the scene stored stands)", "0.33.0"),
    "ExportContext.refreshes": ("removed: every mode refreshes every record", "0.33.0"),
    "ExportContext.ships_stored": ("removed: a stored entry stands where nothing states another (pythontk.ExportSnapshot.compose)", "0.33.0"),
    "LightmapRecord.withheld": ("removed: a producer refuses its own record (pythontk.ExportContext.withhold)", "0.33.0"),
    "StoreWriteRefused": ("removed: a host's store makes room for the scene's carrier", "0.33.0"),
    "SceneStoreBase.WriteRefused": ("removed: a host's store makes room for the scene's carrier", "0.33.0"),
    "SceneStoreBase.discard_if_empty": ("removed: a write makes no carrier in the scene", "0.33.0"),
    "ExportSnapshot.restore_scene_wide": ("removed: a write states its records in its file and never changes the scene's (pythontk.ExportSnapshot.compose)", "0.33.0"),
    "RecordTransfer.rederive": ("removed: each write states the derived records", "0.33.0"),
}

bootstrap_package(globals(), include=DEFAULT_INCLUDE, moved=MOVED_NAMES)


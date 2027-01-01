# pythontk user guide

Installing pythontk, calling it from a script, and the tools that have no guide of their own.

## Quick start

```bash
pip install pythontk
```

Extras add one feature each: `[mesh]` (`MeshOps`), `[cad]` (`CadImport`, Python 3.11+), `[usd]` (the USD layers, USD to GLB), `[mcp]` (the MCP server, Python 3.10+).

## Installing into a host application

Both requirements (`numpy`, `Pillow`) are declared as floors with no ceiling, so installing into a host application's own interpreter (`mayapy -m pip install pythontk`) leaves the `numpy` it ships untouched. Installing into a `--target` folder does not, because `--target` plans a full standalone closure: use `ptk.PackageManager().install_targeted`, which plans against the host's interpreter instead.

Inside a host, its own USD serves the USD features: never install `usd-core` there. The other optional tools gate one feature each, and nothing else breaks without them:

- `FFmpeg` (on PATH): audio conversion and compositing, video compression
- `OpenCV`: video frame extraction, image curation, exposure equalizing, a few `ImgUtils` operations
- `rembg`: background masks (`MaskGenerator`)
- `PyMeshLab` (`[mesh]`): mesh measure, repair, remesh, decimation, bakes, deviation and laying one mesh in another's place (`MeshOps`)
- `OpenCascade` (`[cad]`): STEP and IGES to per-part meshes and an assembled GLB (`CadImport`)
- `usd-core` (`[usd]`): layered USD assets, LOD variant sets, glTF materials in USD, USD to GLB (`UsdLayers`, `UsdJoints`, `UsdObjects`, `UsdAsset`, `UsdMaterials`)
- `xatlas`: UV island packing (`UvPack`)
- `toktx` (KTX-Software): KTX2 and Basis Universal encoding (`Ktx2Encoder`)
- `paramiko`: the SSH client; `keyring`: credential storage (else Windows Credential Manager, then environment variables)

## Calling it

```python
import pythontk as ptk

ptk.filter_list(["a_main", "a_old"], exc="*_old")    # bare: the *_utils classes' methods
ptk.ImgUtils.pack_channels({"R": "ao.png", "G": "roughness.png", "B": "metallic.png"})  # class-qualified
```

Every class is at the package root, and so are the `*_utils` classes' methods: `ptk.filter_list` is `ptk.IterUtils.filter_list`, and the class-qualified form never collides. Find any public name with `python -m pythontk ops run api.search "query=<words>"`, or `api_search` over MCP (the [agent setup](https://github.com/m3trik/m3trik/blob/main/docs/design/AGENT_INSTRUCTIONS.md#elsewhere)). Each subpackage's map is its docstring: `help(pythontk.file_utils)`.

## CAD to USD

`CadImport.convert` turns a STEP or IGES file into one OBJ per unique part per tessellation profile, an assembled GLB per profile, and a record of the tree: each part's placements, size, area and volume from its exact surfaces, its part number and properties, and a fingerprint of its shape. With `verify=True`, each mesh is measured against its part's exact surfaces, and a part over its profile's budget is tessellated again, tighter, until it is within. A profile is a name (`hero`, `standard`, `realtime`) or a deviation stated in mm: `CadImport.levels([0.005, 0.1])` makes one per deviation. `UsdAsset.write` makes one layered asset of the record: an interface layer over a payload, a look layer of color zones over the geometry, each part's levels of detail in a variant set `LOD`.

```python
record = ptk.CadImport.convert("product.step", profiles=("hero", "realtime"), verify=True)
ptk.UsdAsset.write(record)
glb = ptk.MeshConvert.cad_to_glb("product.step", profiles=("hero", "realtime"))  # one GLB, each profile a LOD level
glb = ptk.MeshConvert.cad_to_glb("product.step", profiles=ptk.CadImport.levels([0.005, 0.1]))  # the levels as deviations, in mm
```

A finish set on the asset's interface restates a color zone everywhere it appears, and an asset referenced twice wears each reference's own zones. `MeshConvert.cad_to_glb` runs the same conversion and returns the one GLB to open: a single profile's assembly, or several profiles as `MSFT_lod` levels. Needs `pythontk[cad]` (and `pythontk[usd]` for the asset).

## FBX, glTF and USD with no app

`MeshConvert` converts with no host application open. FBX to GLB runs FBX2glTF (pinned, installed on first use), then repairs what it leaves: each tangent's handedness from its UVs (FBX2glTF flips the normal map on every mirrored UV shell), skin skeletons valid to the spec, skins nothing binds removed, phantom opaque alpha. glTF back to FBX needs no converter: meshes welded back into shared points, instances, PBR maps as files named for their map type, skins, blend shapes, cameras, lights, and each clip a take. glTF to a Maya scene states the same in Maya's own text, which Maya opens with no importer: the first clip plays, and each other is kept beside it. USD to GLB reads the stage in glTF's frame, each `LOD` variant set an `MSFT_lod` group and a clip per shot.

```python
glb = ptk.MeshConvert.fbx_to_glb("prop.fbx")
fbx = ptk.MeshConvert.gltf_to_fbx("prop.glb", "prop_back.fbx")
ma = ptk.MeshConvert.gltf_to_ma("prop.glb", "prop.ma")
glb = ptk.MeshConvert.usd_to_glb("stage.usdc")        # pythontk[usd], or a host's own USD
fbx = ptk.MeshConvert.convert("stage.usdc", "fbx")    # USD to GLB to FBX: stage.fbx beside it
```

Each step is declared once (`MeshConvert.FORMATS`, `MeshConvert.STEPS`), and any pair they reach converts in one call: `MeshConvert.route("cad", "fbx")` plans it through GLB and `MeshConvert.convert` runs it, each step's arguments under its method's name. A file between two steps is scratch, so USD to FBX leaves no GLB beside its source; CAD's folder stays, with the FBX in it.

An installed package can add conversions of its own: an entry point in the group `pythontk.file_conversions` names a function returning a `ptk.ConversionTable` (its formats, its steps, and each step's settings as data). `MeshConvert.conversions()` joins them to these, as one planner with the same `sources`, `targets`, `route` and `convert`; mayatk adds `.blend` to `.ma` that way, and blendertk `.ma` to `.blend`. `MeshConvert.convert` itself keeps to its own steps, whatever is installed.

```python
planner = ptk.MeshConvert.conversions()
planner.convert("shot.blend", "ma", blend_to_ma={"rig": "bake"})  # with mayatk installed
```

`ptk.FbxMedia` edits a binary FBX's payload with no SDK (downsize its embedded textures, drop takes, embed or extract the files its records name), and `ptk.UsdzPackager` writes a spec-compliant `.usdz` with no USD library.

`ptk.MaText` reads, changes and writes a Maya ASCII scene with no Maya, the scenes it references and what it changes in them included; `ptk.MaReading` tells it as another app needs it: nodes placed and keyed at any frame, materials, lights, rigs and shots, with a sentence for each thing only Maya can work out (a simulation, a plug-in's node). A HumanIK character's skeleton is worked out from its controls and effectors where its solve is one measured in Maya (`ptk.MaHumanIk`), and stands as saved where it is not. Give it a `.ma`: a `.mb` is Maya's alone to read.

## LODs to a budget

`MeshOps.lods` writes `<stem>_LOD0..n` beside any mesh file, each level a decimation of LOD0 measured against it. Give a ladder (`levels`, `ratio`), or `budgets`: the largest deviation from LOD0 each lower level may have, in the file's units. Each budget is met by measurement, since no simplifier's own error bound holds: the level's triangle count is searched on the farthest of every vertex and 20,000 samples of either surface until it is within 10% of the lightest that holds, and a level is kept only when it is more than 10% lighter than the one above (`MeshReduction.lightest`, the search a host's Reduce and its LOD levels share). A textured mesh keeps its UVs and texture through every level.

```python
levels = ptk.MeshOps.lods("statue.ply", budgets=[0.5, 2.0, 8.0])   # pythontk[mesh]
```

## Texture maps

```python
# Pack grayscale maps into RGBA channels for game engines
ptk.ImgUtils.pack_channels(
    channel_files={"R": "ao.png", "G": "roughness.png", "B": "metallic.png"},
    output_path="packed_ORM.png",
)

# Spec/Gloss → Metal/Rough PBR conversion
base_color, metallic, roughness = ptk.MapFactory.convert_spec_gloss_to_pbr(
    specular_map="specular.png", glossiness_map="gloss.png", diffuse_map="diffuse.png",
)

# Bump/height → normal map
ptk.MapFactory.convert_bump_to_normal("height.png", output_format="opengl", intensity=1.5)

# Identify map types from filenames (50 types under 692 spellings)
ptk.MapFactory.resolve_map_type("character_Normal_DirectX.png")  # "Normal_DirectX"
ptk.MapFactory.resolve_map_type("material_BC.tga")               # "Base_Color"
# ...every OpenPBR lobe too; MapRegistry.LOBE_TYPE_CHANNELS names the shader input
ptk.MapFactory.resolve_map_type("car_Coat_Roughness.png")        # "Clearcoat_Roughness"
# ...and a batch read as one set: a set NAMED for a lobe word keeps its base maps
ptk.MapFactory.resolve_map_types(["Hero_Coat_BaseColor.png", "Hero_Coat_Roughness.png"])
# {"Hero_Coat_BaseColor.png": "Base_Color", "Hero_Coat_Roughness.png": "Roughness"}
```

`MapFactory.prepare_maps` prepares whole folders of texture sets at once: each set's maps found, converted where its workflow needs it, packed and optimized. The seven workflow presets (`MapRegistry.get_workflow_presets()`) are PBR metal-rough, Unity URP and HDRP, Unreal, glTF, Godot and spec-gloss. New map types, workflow handlers and conversions register without touching the engine ([worked example](https://github.com/m3trik/pythontk/blob/main/examples/texture_factory_extensibility_example.py)).

A target of your own, and a packing only it reads, are data:

```python
registry = ptk.MapRegistry()
registry.register(ptk.MapType(
    "RMA", aliases=["RoughMetalAO"], is_packed=True, config_key="rma_map",
    channels={"R": "Roughness", "G": "Metallic", "B": "Ambient_Occlusion"},
    replaces=["Roughness", "Metallic", "Ambient_Occlusion"],
))
registry.register_target(ptk.TextureTarget(
    "Our Engine", maps=["Base_Color", "RMA"], normal_type="DirectX",
))
ptk.MapFactory.prepare_maps("textures/", "textures/out", **registry.resolve_config("Our Engine"))
# ["textures/rock_Base_Color.png",            a map that needs no change stays where it is
#  "textures/out/rock_Normal_DirectX.png", "textures/out/rock_RMA.png"]
```

It joins the presets every panel lists. A packing with rules of its own takes a handler.

## Capture ingest

Fixed-step frame extraction wastes frames while the camera is still and starves overlap when it moves; the sharpest frame of each window covers every part of the timeline instead. Perceptual-hash curation then collapses the near duplicates:

```python
frames = ptk.FrameExtractor().extract_frames_sharpest(
    "capture.mp4", "frames/", window_sec=1.0,   # sharpest frame per second of footage
)

curated_dirs = ptk.ImageCurator().curate(
    ["frames/"], "curated/",
    hash_threshold=5,                 # Hamming distance on dHash: near duplicates cluster
    sharpness_floor_percentile=10,    # drop the blurriest tenth of the survivors
)
```

`ExposureEqualizer` evens exposure and white balance across sets shot at different times, and `MaskGenerator` masks backgrounds (`rembg`).

## More building blocks

The same include and exclude wildcards run through lists, dicts and folder walks:

```python
ptk.filter_list(
    ["mesh_main", "mesh_backup", "mesh_LOD0", "cube_old"],
    inc=["mesh_*", "cube_*"],
    exc=["*_backup", "*_old"],
)
# ['mesh_main', 'mesh_LOD0']

files = ptk.get_dir_contents(
    "/path/to/project",
    content="filepath",              # file | filename | filepath | dir | dirpath
    recursive=True,
    inc_files=["*.py", "*.pyw"],
    exc_files=["*test*", "*_backup*"],
    exc_dirs=["__pycache__", ".git", "venv"],
)
```

A class's own logger, with custom levels, spam prevention, a file tee and a ring buffer:

```python
class MyProcessor(ptk.LoggingMixin):
    def process(self):
        self.logger.info("Starting process")
        self.logger.success("Task completed")      # custom level
        self.logger.error_once("Connection failed") # logs once per 5 min, not per retry
        self.logger.log_box("Summary", ["Files: 10", "Errors: 0"])

MyProcessor.logger.setLevel("DEBUG")
MyProcessor.set_log_file("process.log")             # continuous tee
MyProcessor.enable_log_buffer(2000)                 # O(1) ring buffer, dump on demand
```

Any function taking one item or a list, threaded on request:

```python
@ptk.CoreUtils.listify(threading=True)
def process_texture(filepath):
    return expensive_operation(filepath)

process_texture("texture.png")                  # single result
process_texture(["a.png", "b.png", "c.png"])    # list, parallelized
```

Batch renames and fuzzy matching:

```python
ptk.find_str_and_format(["mesh_old", "cube_old"], to="*_new", fltr="*_old")
# ['mesh_new', 'cube_new']

matches, matched_missing, matched_extra = ptk.FuzzyMatcher.find_trailing_digit_matches(
    missing_paths=["group1|mesh_01", "group1|mesh_02"],
    extra_paths=["group1|mesh_03", "group1|mesh_05"],
)
```

Geometry and math:

```python
from pythontk import Polyline, ProgressionCurves

ordered = Polyline.order_points(scattered_points, closed_path=True)
smoothed = Polyline.smooth(ordered, window_size=3)
clean = Polyline.fit(traced, smooth=1.5, closed=True).corners()   # x, y, radius: straight sides, round and sharp corners

factor = ProgressionCurves.ease_in_out(0.5)      # also: bounce, elastic, weighted, ...
```

A long task that offers an abort past a threshold, and plugin discovery:

```python
@ptk.ExecutionMonitor.execution_monitor(threshold=30, message="Processing")
def batch_process():
    ...  # shows an abort dialog if it runs past 30s

plugins = ptk.get_classes_from_path(
    "plugins/", returned_type=["classobj", "filepath"], inc=["*Plugin"], exc=["*Base"],
)
```

## Links

- **[pythontk's front page](https://github.com/m3trik/pythontk#readme)**: what is in it, and the tools with guides of their own.
- **[Scene conversion](https://github.com/m3trik/pythontk/blob/main/docs/reference/formats/scene_conversion.md)**: what each thing in a Maya scene becomes in Blender and back, with its known issues.
- **[Contributing](https://github.com/m3trik/pythontk/blob/main/AGENTS.md)** and the **[changelog](https://github.com/m3trik/pythontk/blob/main/CHANGELOG.md)**.

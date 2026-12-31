[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![PyPI](https://img.shields.io/pypi/v/pythontk.svg)](https://pypi.org/project/pythontk/)
[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-12670%20passed-brightgreen.svg)](../tests/)
![Platform](https://img.shields.io/badge/Platform-Windows%2C%20Linux-lightgrey.svg)

# pythontk

**A pure-Python library of the building blocks custom pipeline tools are made from. It runs wherever Python does, with no host application.**

- **Materials and textures**: a shading graph read into one glTF material that FBX, GLB and USD files carry alike; 50 map types told apart by file name, converted between workflows (specular-gloss to metal-rough, bump to normal, DirectX to OpenGL) and packed as Unity, Unreal, glTF and Godot expect.
- **Meshes and files**: FBX, glTF, USD and STEP converted with no app open; meshes repaired, decimated and cut into LODs measured against the original; UVs unwrapped, packed and transferred.
- **Animation and rigs**: key curves, quaternions and easing; shot timelines whose ripple edits are planned before they apply; a prop's hinges, slides and ball joints proposed from its parts, and the grab solver that poses them.
- **Light**: baked light layers mixed to match a reference image; each light stated once in UsdLux terms, converted to and from each host's own by measured factors.
- **Capture and media**: the sharpest frame of each second of video, near duplicates dropped, exposure evened across shoots, backgrounds masked; audio converted, composited and narrated offline.

Python 3.9 and later: numpy and Pillow are its only requirements, everything heavier an optional extra.

## For any Python tool

A package root imports each module only on first use and tells old code where a moved name went (`bootstrap_package`). `LoggingMixin` gives a class its own logger: extra levels, tables, a file tee, a ring buffer, and a repeated error logged once per window with a count of the rest. `listify` lets a function take one item or a list, threaded on request, and one wildcard filter serves lists, dicts and folders. A cancel reaches a tool from any thread at its own checkpoints (`CancelScope`); temporary files are swept even when their process dies (`TempArtifacts`), and no reader sees a write half done. One dataclass gives a file format its validation, skeleton and docs (`SchemaSpec`), and a retired name or a patch to someone else's code fails a test the day it should go (`Deprecation`, `UpstreamPatch`).

## What's in it

<!-- map:pythontk:*,core_utils/engines/* -->
<!-- Each package's docstring, written here by m3trik/scripts/sync_doc_blocks.py: edit it there, never here. -->
| Package | What it holds |
|:---|:---|
| `audio_utils` | FFmpeg conversion, WAV compositing, silence trimming, waveforms, and [narration](https://github.com/m3trik/pythontk/blob/main/docs/reference/narration.md): lines `Narrator` voices on this machine |
| `core_utils` | What the rest runs on: operations and their MCP server, `AppLauncher` and `HandoffBridge`, presets, `DocAudit`, the public-API reader, logging, lazy imports, and the engines |
| `file_utils` | `MeshConvert` (FBX, glTF, USD), `CadImport` and `UsdAsset` (STEP, IGES), `MeshOps` (repair, decimation, LODs), USDZ, UV unwrapping, project workspaces |
| `geo_utils` | Polylines, point clouds, rail surfaces, cloth drape, UVs, ground shadows, probe and camera placement, quad straightening, mesh checks, rig proposals |
| `img_utils` | Channel packing, atlases, KTX2, picture comparison, exposure equalizing, near-duplicate curation, background masks |
| `iter_utils` | Flatten, dedupe, wildcard include and exclude filters, integer runs collapsed |
| `math_utils` | Vectors, quaternions, key curves, easing, noise, morphs and their weights, safe expressions |
| `net_utils` | SSH, credentials, a JSON-RPC pair for driving a running app, URL reads (a shared Google Sheet as CSV), the [live WebXR preview](https://github.com/m3trik/pythontk/blob/main/docs/reference/webxr_preview.md) |
| `str_utils` | Batch rename, fuzzy matching, hotkey parsing, reports, tooltips |
| `testing` | Tries tools over awkward scenes |
| `vid_utils` | Frame rates, compression, sharpest-frame extraction, image-sequence encoding |
| `core_utils/engines/instancing` | Meshes of one geometry made instances, repeated assemblies among them |
| `core_utils/engines/key_stash` | Keyframe clips parked outside the working animation until retrieved |
| `core_utils/engines/lighting` | Light layers mixed and predicted, [look match](https://github.com/m3trik/pythontk/blob/main/docs/reference/look_match.md) to a reference image, lights in UsdLux terms |
| `core_utils/engines/rig_graph` | Rig intent: a rig planned onto a target, each loss reported, the result measured against the source |
| `core_utils/engines/scene_export` | [The data a deliverable carries](https://github.com/m3trik/pythontk/blob/main/docs/reference/formats/deliverable_format.md), each record declared once; an export computed whole, then committed |
| `core_utils/engines/shots` | A shot timeline whose ripple edits are planned before they apply, and the reader of its [build sheets](https://github.com/m3trik/pythontk/blob/main/docs/reference/formats/build_sheets.md) |
| `core_utils/engines/textures` | Map types and their file-name spellings, conversions, workflow packing, compositing, optimization, export presets |
<!-- /map -->

## Install

<!-- embed:docs/USER_GUIDE.md#quick-start -->
<!-- Embedded from docs/USER_GUIDE.md#quick-start by m3trik/scripts/sync_doc_blocks.py: edit it there, never here. -->
```bash
pip install pythontk
```

Extras add one feature each: `[mesh]` (`MeshOps`), `[cad]` (`CadImport`, Python 3.11+), `[usd]` (the USD layers, USD to GLB), `[mcp]` (the MCP server, Python 3.10+).
<!-- /embed -->

## For scripts and agents

Every class is at the package root (`ptk.MeshOps`), as are the `*_utils` classes' methods (`ptk.filter_list`). Its operations are typed functions with a dry run and one result shape, called alike from the command line (`python -m pythontk ops`) or by an agent over MCP, where `api_search` finds any public function by its words and `api_describe` reads it, importing nothing.

```bash
pip install "pythontk[mcp]"
claude mcp add ops -- python -m pythontk ops mcp
claude mcp add ops-apply -- python -m pythontk ops mcp --apply
```

A package of your own declares its operations the same way (`operations.init`). Other clients: the [agent setup](https://github.com/m3trik/m3trik/blob/main/docs/design/AGENT_INSTRUCTIONS.md#elsewhere).

## Examples

Each linked to its guide:

- **[Look match](https://github.com/m3trik/pythontk/blob/main/docs/reference/look_match.md)**: region by region, each light baked once as a layer and any mix of them predicted in milliseconds; the match becomes a light rig to bake for real.
- **[Narration](https://github.com/m3trik/pythontk/blob/main/docs/reference/narration.md)**: lines voiced into WAV files by an open-source engine on this machine. No text leaves it, and an edited script re-voices only the lines that changed.
- **[Live WebXR preview](https://github.com/m3trik/pythontk/blob/main/docs/reference/webxr_preview.md)**: a GLB served to a page that swaps in each new version without a reload. On localhost the page is a secure context, so a tethered headset gets a real immersive session with no certificate.
- **[CAD to USD](https://github.com/m3trik/pythontk/blob/main/docs/USER_GUIDE.md#cad-to-usd)**: STEP or IGES to a mesh per part, each measured against its exact surfaces and tessellated again until within budget, then one layered USD asset with LOD variants and color zones.
- **[FBX, glTF and USD with no app](https://github.com/m3trik/pythontk/blob/main/docs/USER_GUIDE.md#fbx-gltf-and-usd-with-no-app)**: FBX to GLB, repaired where the converter falls short (normal maps flipped on mirrored UVs, skins nothing binds); glTF back to FBX with its skins, blend shapes, lights and clips; USD to GLB with its LOD groups and a clip per shot.
- **[LODs to a budget](https://github.com/m3trik/pythontk/blob/main/docs/USER_GUIDE.md#lods-to-a-budget)**: each level the lightest decimation of the original found to hold its deviation budget, measured against it, UVs and textures kept.

## Links

- **[User guide](https://github.com/m3trik/pythontk/blob/main/docs/USER_GUIDE.md)**: the quick start, installing into a host application's own Python, and the tools without a guide of their own.
- **[Deliverable format](https://github.com/m3trik/pythontk/blob/main/docs/reference/formats/deliverable_format.md)** and **[build sheets](https://github.com/m3trik/pythontk/blob/main/docs/reference/formats/build_sheets.md)**: the two file formats declared here, for anyone writing a reader.
- **[Contributing](https://github.com/m3trik/pythontk/blob/main/AGENTS.md)**, the **[changelog](https://github.com/m3trik/pythontk/blob/main/CHANGELOG.md)** and the **[issues](https://github.com/m3trik/pythontk/issues)**.

<!-- diagram:ecosystem/pythontk -->
<!-- Generated by m3trik/scripts/generate_readme_diagrams.py from the workspace's declarations: change those and re-run it, never this block. -->
<p align="center">
<a href="https://github.com/m3trik/tentacle" title="Marking menus (pie menus) and tool panels for Maya and Blender: one hotkey-driven Qt interface for modeling, UV, animation and export."><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r0-tentacle-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r0-tentacle-light.svg"><img alt="tentacle: Maya and Blender. Marking menus and tool panels: one toolset for Maya and Blender." src="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r0-tentacle-light.svg" width="55.028%" align="top"></picture></a><a href="https://github.com/m3trik/extapps" title="Standalone Qt tools for content pipelines: texture map compositing and conversion, photogrammetry, Substance Painter and Marmoset Toolbag automation, Unity and WebXR hand-off, and mesh conversion."><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r0-extapps-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r0-extapps-light.svg"><img alt="extapps: Standalone apps. Texture maps, photogrammetry, Painter, Toolbag, Unity, WebXR." src="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r0-extapps-light.svg" width="44.872%" align="top"></picture></a><br>
<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-band0-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-band0-light.svg"><img alt="" src="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-band0-light.svg" width="99.9%" align="top"></picture><br>
<a href="https://github.com/m3trik/mayatk" title="Python toolkit for Autodesk Maya: modeling, UV, materials, animation, rigging, lighting and scene-export utilities."><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r1-mayatk-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r1-mayatk-light.svg"><img alt="mayatk: Maya 2025+ library. Every tool&#x27;s Maya half, on maya.cmds and OpenMaya. No PyMEL." src="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r1-mayatk-light.svg" width="55.872%" align="top"></picture></a><a href="https://github.com/m3trik/blendertk" title="Python toolkit for Blender mirroring mayatk&#x27;s API: modeling, UV, materials, animation, rigging and export utilities."><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r1-blendertk-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r1-blendertk-light.svg"><img alt="blendertk: Blender library. Mirrors mayatk&#x27;s API by name and behavior: one panel, both hosts." src="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r1-blendertk-light.svg" width="44.028%" align="top"></picture></a><br>
<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-band1-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-band1-light.svg"><img alt="" src="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-band1-light.svg" width="99.9%" align="top"></picture><br>
<a href="https://github.com/m3trik/uitk" title="Convention-driven Qt UI toolkit for Python (PySide6 via qtpy): Designer .ui files or code-built UIs, signal-slot wiring by widget name, state persistence, custom widgets and presets."><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r2-uitk-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r2-uitk-light.svg"><img alt="uitk: Qt UI framework. Name a widget and it connects: a Designer file becomes a tool." src="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r2-uitk-light.svg" width="49.937%" align="top"></picture></a><a href="https://github.com/m3trik/unitytk" title="Unity import automation for DCC deliveries and a production toolset (the com.m3trik.unitytk package), with the Python beside it: an owned editor for agents, the test and demo project, a compile check."><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r2-unitytk-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r2-unitytk-light.svg"><img alt="unitytk: Unity integration. The Unity package, and the Python that drives Unity from outside." src="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r2-unitytk-light.svg" width="49.963%" align="top"></picture></a><br>
<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-band2-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-band2-light.svg"><img alt="" src="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-band2-light.svg" width="99.9%" align="top"></picture><br>
<a href="https://github.com/m3trik/pythontk" title="Python toolkit for DCC pipelines: files, math, geometry, images, video and audio, plus PBR texture, glTF/USD export and shot-timeline engines."><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r3-pythontk-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r3-pythontk-light.svg"><img alt="pythontk: Pure-Python core. Engines both DCCs share, data contracts, operations and MCP." src="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-r3-pythontk-light.svg" width="99.9%" align="top"></picture></a><br>
<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-legend-dark.svg"><source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-legend-light.svg"><img alt="pythontk (highlighted) in the ecosystem: uitk requires pythontk; unitytk requires pythontk; mayatk requires uitk; blendertk requires uitk; tentacle requires uitk; extapps requires uitk; tentacle installs mayatk as its [maya] extra; tentacle installs blendertk as its [blender] extra; tentacle opens extapps by name (its [apps] extra) and never imports it; mayatk and blendertk share a mirrored API. tentacle and extapps are products, which nothing imports." src="https://raw.githubusercontent.com/m3trik/m3trik/main/docs/diagrams/ecosystem-pythontk-tile-legend-light.svg" width="99.9%" align="top"></picture>
</p>
<!-- /diagram:ecosystem/pythontk -->

## License

MIT: see [LICENSE](https://github.com/m3trik/pythontk/blob/main/LICENSE). One vendored table keeps OpenUSD's license: [THIRD_PARTY_NOTICES.md](https://github.com/m3trik/pythontk/blob/main/THIRD_PARTY_NOTICES.md).

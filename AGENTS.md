# pythontk

<!-- packs (generated: edit the packs, then sync) -->
Shared rules (packs; Claude Code loads them, other agents read them first): [docs](.claude/rules/docs.md) · [principles](.agents/packs/principles.md) · [python](.agents/packs/python.md)
<!-- /packs -->

**Role**: Core Python utils (file IO, strings, math, audio). DCC-agnostic, zero-dependency where possible.

**Nav**: [← root](../AGENTS.md) · [docs](docs/README.md) · **Used by**: [uitk](../uitk/AGENTS.md) · [mayatk](../mayatk/AGENTS.md) · [blendertk](../blendertk/AGENTS.md) · [tentacle](../tentacle/AGENTS.md) · [unitytk](../unitytk/AGENTS.md) · [extapps](../extapps/AGENTS.md)

## Hard rules

- **No DCC imports.** No `maya`, `nuke`, `bpy`, `PySide`, `PyQt` — this is the bottom of the stack; everything above imports it. Sole exception: `net_utils/rpc/plugin_core.py` resolves its host app's own PySide lazily, inside that app (Painter, Toolbag).
- **Host adapters, not host subclasses.** A shared class reaches its host through a small `runtime_checkable` `<Domain>Host` Protocol beside it with a `Pure<Domain>Host` default each host's adapter subclasses (`ShotsHost` / `PureShotsHost`), injected or resolved from the running host: a `HOST` class attribute for a class-level model, `host=` for an instance, `HOST_CLASS` only for per-run state, `set_host` only for a process-global store (`test_host_seams.py`); a library class keeping its own name for it is a binding that configures and adds, never overrides ([CODE_STANDARD](../m3trik/docs/design/CODE_STANDARD.md) §0; `check_dcc_twins.py` `HOST_BINDINGS`).
- **Zero-dependency preferred.** If you must add a dep, justify it and keep it optional.

## API surface

Searched live (`api.search`; MCP `api_search`), never a committed file — rules in [root](../AGENTS.md). Bottom of the stack: no upstream.

## Placing shared logic — `*_utils` vs `core_utils/engines/`

Two homes, two contracts; both keep the Hard rules above and know no consumer:

- **`*_utils`** promises *generality* — plausibly useful to any Python program, placed by data type (strings, images, math). Try this **first**: decompose the logic into general primitives (the photogrammetry-ingest precedent, below).
- **`core_utils/engines/<system>/`** holds the host-free models mayatk and blendertk share: a *domain engine* is a complete, pure core (model + planning + algorithms) behind an adapter seam each host implements ([CODE_STANDARD](../m3trik/docs/design/CODE_STANDARD.md) §14); the host halves and the panels never come here. Tenants: `shots/` (timeline model + planner + manifest: the build sheet's format, [its rules](pythontk/core_utils/engines/shots/manifest/AGENTS.md)), `scene_export/` (scene records + export profile/snapshot + hierarchy baseline, and the exporter / sidecar shells both DCC Scene Exporters bind to their host; the delivery's data, [its rules](pythontk/core_utils/engines/scene_export/AGENTS.md)), `instancing/` (the auto-instancer's run and geometry match, separated-part clustering — the general PCA/NN math stays in `geo_utils.PointCloud`), `textures/` (PBR map taxonomy + prep + packaging), `rig_graph/` (rig-intent model + capability negotiation + planner), `key_stash/` (parked-keyframe clip store), `lighting/` (baked light layers + look match). **An engine works on its own**: on plain data or its `Pure<Domain>Host`, with no host bound; the words a panel shows belong to that panel, unless both hosts show the same row (`ptk.ExportRows`). A *single tool's* domain math is NOT an engine even when both DCCs need it: it goes to the `*_utils` home of its data type, beside the general primitive it composes, written once (`geo_utils.CurtainDrape` over `RailSurface`; `geo_utils.ProbePlacement`).
  - **Not every shared framework is an engine.** The bar is *model + algorithm/planner*, not merely "used by both DCCs." A *general* orchestration base with no domain-model/algorithm layer stays in `core_utils` beside the other infra (`app_launcher`, `presets/`): `handoff/` (the generic app-bridge kit, and the Maya-Blender transfer's document: [its rules](pythontk/core_utils/handoff/AGENTS.md); the converter it runs is `file_utils/ma_file`: [its rules](pythontk/file_utils/ma_file/AGENTS.md)), `sidecar/` (a generic document riding a payload, read and written by a template its caller gives as data; it knows no caller) is shared by mayatk and blendertk yet is **not** an engine. So are `net_utils.rpc` (generic JSON-RPC transport) and the `*_utils` primitives both DCCs happen to share (`PointCloud`, `Polyline`, `Color`, `Metadata`).

## Notable modules

- `Deprecation` — the ONE way to retire public surface (`@Deprecation.symbol` / `.parameter` / `.attributes` / `.class_attribute` / `.values`). `remove_in` is a version, not a sentence: the registry `--check` fails once it ships. Never hand-roll a `warnings.warn`. Rules in [CODE_STANDARD.md §5](../m3trik/docs/design/CODE_STANDARD.md).
- `UpstreamPatch` — the ONE way to correct a defect in code we do not own (`with patch.applied():`). Mirror of `Deprecation`: its point is `detects`, the probe that reproduces the defect against the STOCK code, so a sweep test fails when upstream fixes it and names the patch to delete. A patch with no replacement is a stand-in: our code filling a gap upstream (a form a standard lacks), retired by the same sweep. A fix one supported version has and an older lacks is stated (`fixed_in`, with `version` and `oldest`): `applied`/`needed` go by the version running, the sweep (`verdict`) holds on both and calls for the deletion when `oldest` rises. Declare them per package in one module (pythontk: `core_utils/upstream_patches.py`; mayatk, blendertk: `env_utils/upstream_patches.py`; unitytk: `upstream_patches.py`); never `setattr` a third party by hand.
- `AudioUtils` — ffmpeg-backed audio conversion and WAV compositing.
- `AppLauncher` — subprocess launcher; do not bypass it with raw subprocess.
- `PreviewServer` — the live WebXR preview; its page runtime's anatomy and type toolbox: [its rules](pythontk/net_utils/preview/AGENTS.md).
- `MapFactory` — PBR texture-map orchestrator, a `core_utils/engines/textures/` tenant (`map_factory/` package: `conversions` registry → `processor` context → `handlers` strategies → `_map_factory` orchestrator; siblings `map_registry`/`map_optimizer`/`map_compositor`), reached as `ptk.MapFactory`, `ptk.MapCompositor`.
- **Photogrammetry/SfM ingest cluster** — general media primitives that compose into a capture pipeline, each placed by data type: `FrameExtractor` (vid_utils), `ExposureEqualizer`/`ImageCurator`/`MaskGenerator` (img_utils), `QcLog`/`QcGate` (core_utils).

## Run tests

```powershell
& python pythontk\tests\run_tests.py test_str -k split  # pointed: modules, -k
& python pythontk\tests\run_tests.py                   # full suite: review / release
```

What a change reaches: `python m3trik/scripts/affected_tests.py <files> --run` (root Testing).

See [CHANGELOG.md](CHANGELOG.md) for history.

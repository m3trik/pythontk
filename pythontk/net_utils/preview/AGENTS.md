# pythontk/net_utils/preview

**Role**: The live WebXR preview: its server and the page it serves (`viewer.html`, `kernel/`, `features/`).

**Nav**: [← pythontk](../../../AGENTS.md) · [← root](../../../../AGENTS.md) · for a reader: [the WebXR preview reference](../../../docs/reference/webxr_preview.md)

## The page runtime's anatomy

The page is plain ES modules, served as written (no build step), laid out as the code standard's holon (§0):

| Part | Here |
|:---|:---|
| Surface | the `viewer` object, its events, and the manifest keys of `kernel/records.js` |
| Model | host-free modules on plain arrays, no three.js: each feature's `model.js` and `kernel/math.js` |
| Adapters | the three.js-bound modules: the kernel (`kernel/`, one part per module) and each feature's entry module |
| Seams | features activated through the manifest (`PreviewServer.SCRIPTS`, `add_script`); the kernel's events |
| Contracts | `kernel/records.js`, generated from `ptk.SceneRecords` by `m3trik/scripts/sync_scene_records.py` |
| Proof | `check_js_types.py` (`tsc --checkJs`), `check_layers.py` (features over the kernel, peers of each other), the Playwright suites, and the golden cases every model port is held to (`ptk.Conformance`) |

**Typed with JSDoc, checked by tsc.** The type toolbox in this runtime's spelling:

| Need | JavaScript |
|:---|:---|
| value object | an `@typedef` plus `Object.freeze` |
| vocabulary | a string-union `@typedef`, or a frozen object |
| JSON payload shape | an `@typedef` generated from the declaration (`kernel/records.js`) |
| structural contract | an `@typedef` of the kernel API (`PanelRow`, the `viewer` members) |
| distinct ids | a branded number type |
| variants | a discriminated union on a `kind` field |
| identity in saved data | a manifest key (`records.js`) |

three.js comes from a CDN, so the check declares its names `any` (`typings/` beside the `jsconfig.json`).

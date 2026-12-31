# Look match

**Light a baked scene to match a reference image, by eye and region by region.** Each light
of a rig is baked once as a *layer*; light adds, so any mix of the layers -- each weighted and
tinted -- is their sum, predicted in milliseconds and held up against the reference. When a
mix looks right it is saved as a light rig a DCC builds and bakes for real.

## The pieces

| Piece | What it is |
|---|---|
| `LightLayers`, `LightMix` | The layer store (one linear frame per light, captured alone) and a mix of it: a weight, a color temperature and a highlight level per layer. `LayerKind` says what a kind of layer is (a light, the scene's emission, a viewer-only panel); `register_kind` adds one. |
| `LightPredictor` | A mix's frame: the tinted, weighted sum of its layers, through the viewer's display transform. |
| `LookTarget`, `LookRegion` | The reference image and the regions measured on both sides (rectangles, ellipses, polygons, quads, lines, painted markers, objects -- `RegionShape` registers a new shape). |
| `LookScore` | The target's measures on a frame against the reference. `summary()` reads each region the way a person does: within tolerance or not, how much brighter on screen, and a word for a color that is off, or why it could not be measured. |
| `LookFit`, `LookMatch.solve` | Weights fitted to the measures; one layer's weight that brings a region's brightness to the reference's. |
| `LookSheet` | Comparison sheets a person judges by; `region_row` is one region close up, `difference` where one frame is brighter than another. Two frames of one geometry are held to each other by `ptk.ImageCheck`, pixel by pixel. |
| `LookMatch` | The facade over a session, and the command line. |
| `LookSession` | The session file, declared once. |
| `LookCapture` | The real WebXR viewer, headless: the ground truth a prediction is held to, and how a bake becomes a layer. |
| `LookLoop` | A round from a rig by role -- bake what changed (a DCC worker), capture it, fit, judge -- and `rebake`, the layers an older save of the scene made. |
| `LightRigPayload`, `LightLayerInfo` | The two contracts a host's tools trade with: the rig a mix becomes, and a bake folder's `layer.json`. |

## What is measured

A region takes its kind's own measures unless it names others (`LookMeasures.register` adds one):

| Kind | Measures |
|---|---|
| area | `mean` and `peak` (brightness as the screen shows it), `tint` |
| quad | `columns` and `rows` (the brightness along each side), `tint` |
| line | `profile` (the brightness along it), `peak_floor` (its brightest over its darkest) |

`tint` is how far the region's mean color is from the reference's, in two parts, red against green and yellow against
blue: 2 of 100 is the default tolerance. It took the place of `chroma`, `hue` and `warmth`, which a target may still
name; they read as before.

A region of which nothing is left to measure, or that holds a pixel that is no number, has no score, never a good one:
`LookScore.unmeasured()` names each with its reason, and a fit refuses unless the region weighs 0. The whole frame is
measured on the pixels that are numbers on both sides. A measure is given only the context its signature names.

## The session file

One JSON file names everything, relative to itself (`LookSession`):

```json
{"version": 1, "id": "room_moody",
 "layers": "cache:layers", "target": "target.json", "mix": "mixes/h4.json",
 "template": "cache:template/ROOM.glb", "size": [820, 480],
 "capture": {"camera": {"pos": [0, 2, 3], "target": [0, 1.6, 2.9], "up": [0, 1, 0], "vfov": 48}},
 "loop": {"queue": "cache:bake_queue",
          "worker": {"module": "mayatk.light_utils.light_layer_baker", "scene": "../scenes/ROOM.ma"}}}
```

A path spelled `cache:<path>` lives in the session's folder in the per-user cache
(`UserConfig.cache_dir("look_match", id)`): derived data -- the captured layers, bakes, renders --
rebuilt from its sources and kept off a synced project drive. Everything else (the reference,
the regions, the mixes) is authored and travels with the project. A session with no version or
id, its paths plain relative ones, still reads.

Its saved mixes are one `<name>.json` each and nothing else (the file `LightMix.save` writes; a
name's punctuation other than `-`, `_` and spaces becomes `_`) in the folder its
`mix` sits in, else `mixes/` beside it: `LookSession.mixes(path, data)` is that folder as a
`PresetStore`, which lists, saves and deletes them -- `delete(name, trash=True)` to the
platform's trash, where a mix can be restored.

## Rigs, fixtures and the library

`LookMatch.to_rig` writes a version 2 `LightRigPayload` and validates it: each layer's lights
as statements in UsdLux's terms, white at the layer's weight and tinted by its color temperature
(a layer spelled as version 1 is upgraded on the way), overrides on nodes the rig does not own,
and **fixtures**
(`LightRigFixture`) -- a light fixture in the scene and which of three ways lights the room from
it, exactly one at a time:

| Mode | The camera sees its emission | Its emission lights the room | Its lamps light the room |
|---|---|---|---|
| `glow` | yes | no | no |
| `emissive` | yes | yes | no |
| `lamp` | yes | no | yes, each at its `lamps` intensity |

A variant made in a mode other than glow says which (`MOODY_LAMP`, `MOODY_EMISSIVE`). mayatk's
`LightRig` sets a fixture's mode as ordinary overrides on its meshes (diffuse visibility) and
lamps (intensity), so apply, compare, swap back and undo treat them like any other.

`LightRigPayload.library()` is the rig library: one per user, unnamespaced, every host's and
tool's. Rigs saved where mayatk kept them before (`<config>/mayatk/light_rigs`) are copied in
on first use; the old folder stays.

## Baking layers

mayatk's `LightLayerBaker` bakes each layer alone, white, at one gain, in a worker -- a fresh,
minimized GUI Maya (`python -m mayatk.light_utils.light_layer_baker launch --queue Q --scene S`)
fed jobs through a `JobQueue` folder; no command port, and the scene is never saved. Each bake
folder's `layer.json` records the save of the scene it was baked from (`LightLayerScene`); the
worker opens its scene again before a job when the file was saved since. A caller that leases
the queue (`JobQueue.lease`) has the worker end once the lease lapses with nothing queued.

## Command line

```text
python -m pythontk.core_utils.engines.lighting.look_match score|sheet|fit|rig|layers|readout|owners|solve|tiles session.json ...
python -m pythontk.core_utils.engines.lighting.look_match.loop iterate|status session.json --rig rig.json ...
python -m pythontk.net_utils.preview.look_capture serve|exact|capture session.json ...
```

## Links

- [Look Match](https://github.com/m3trik/extapps/blob/main/docs/tools/look_match.md), the panel over all of this.
- [Live WebXR preview](webxr_preview.md), the viewer a look match is judged in and captured from.
- [Light Rig](https://github.com/m3trik/tentacle/blob/main/docs/tools/light_rig.md), which builds and bakes a saved
  mix in Maya.

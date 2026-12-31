# Shadow planes

The `shadows` record and the maps it names: the Shadow Rig writes them (mayatk, blendertk), and Unity (unitytk) and
the WebXR preview read them to place, fade and draw each plane every frame.

## The rule

- **A plane is a textured quad that follows its source.** Each frame a reader places it with
  `ShadowProjection.model` (the contact node's and the source node's world positions, or the direction a directional
  source shines) and `ShadowModel.placement(canvas)`: the quad's center, its extent along the bearing and across it,
  and yaw `atan2(bearing.x, bearing.z)`. It does so only while `follow_source` holds and both nodes resolve; otherwise
  the imported keys play.
- **Its fade is evaluated, never keyed**: `ShadowProjection.fade`, from the record's terms, every frame. The plane
  draws at its shadow times the fade, never past `intensity`; one whose source or contact does not resolve draws at
  `intensity`. A rig from before version 3 may still hold its fade as keys on the plane's `opacity` in its scene:
  they stay there, and the file states the fade in this record alone. Its `render_effects` record says only that the
  plane is shown, so an importer that ignores the record shows the plane at one fixed strength.
- **A fade the scene gives the plane multiplies it**: an `opacity` of its own in `render_effects`, held or animated. The
  alpha the plane's material rests at is no fade: it is the DCC's own preview, and no reader of this record draws by it.
  A plane the scene hides draws nothing, whether or not it follows its source.
- **Every plane carries a horizon map; the silhouette is an extension.** A **Projected** rig draws its silhouette
  (`silhouette.draw: true`); a **Horizon** rig marches its map and keeps the silhouette as the fallback. A reader that
  does not read the silhouette (unitytk) marches the map.
- **The horizon map is one RGBA8 PNG of data**: `S` tall and `S × (K + 2)` wide (`horizon.size`, `horizon.spans`),
  the layout `HeightFieldMap.to_rgba` states. Every texel is fetched (`texelFetch` / `Load`): no mipmaps, no filtering
  across texels, never sRGB-decoded. Row 0 of every tile is the frame's `b0` edge.
- **The map's frame** is the contact node's local frame, axes normalized: its origin, up its local Y as exported,
  `frame_a` and `frame_b` in FBX/glTF axes. Blender's FBX exporter turns only root nodes upright, so a Blender contact
  arrives Z-up and a reader turns it back, +90° about X (unitytk `ShadowPlane.contactAxes`, the viewer's `Z_UP_FRAME`).
- **The march is one text**: `pythontk/geo_utils/shadow_horizon.glsl`. The viewer's GLSL and Unity's HLSL are
  generated mirrors of it (`sync_shadow_shaders.py --check` holds them), and Maya and Blender assemble it from
  `ShadowHorizon.shader_source`. `HeightFieldMap.alpha` is the reference every port is pinned to, and
  `Conformance.cases("shadow_projection")` carries the placement and the fade, so a new reader is held to them.
- **Atlas rects** follow the lightmap convention: `[scaleX, scaleY, offsetX, offsetY]`, `uv' = uv × scale + offset`,
  origin bottom-left. `horizon.rect` is the map block's exact rect in the type's atlas, never inset for a gutter: the
  shader addresses texels through it. A packed silhouette plane's own UVs already point at its tile, so a reader that
  ignores the record still draws it.
- **Files ride by name.** The FBX embeds every map the record names, and Unity's import binds each by that name; a
  GLB carries the record on its `data_export` node and each file as the bufferView of that name
  (`SceneRecords.GLB_MEDIA`). Nothing is bound by index.

## Keys

The record's keys, their types and meanings are generated from its declaration (`ShadowRecord`):
[the `shadows` record](deliverable_format.md#shadows).
Every length is in meters, +Y up.

## Example

```json
{"version": 4,
 "planes": [{
   "name": "Box_shadow", "intensity": 1.0,
   "source": "shadow_source", "source_type": "point",
   "source_size": 0.0, "source_angle": 0.0, "follow_source": true,
   "contact": "Box_contact_loc", "ground": 0.0,
   "radius": 0.014142, "height": 0.02, "max_stretch": 6.0,
   "falloff_power": 1.2, "fade_height": 0.04, "source_ramp": 0.01,
   "canvas": [-1.0, 1.0, -0.5, 0.5],
   "horizon": {"texture": "shadow_atlas_horizon.png", "size": 128, "spans": 2,
               "bounds": [-0.03, 0.03, -0.015, 0.015], "height_scale": 0.025,
               "frame_a": [1, 0, 0], "frame_b": [0, 0, 1], "rect": [0.5, 1.0, 0.0, 0.0]},
   "silhouette": {"texture": "Box_shadow.png", "draw": true,
                  "atlas": {"texture": "shadow_atlas_projected.png", "rect": [0.5, 0.5, 0.0, 0.5]}}}]}
```

## Versions

| Version | What changed for a reader |
|---|---|
| 4 | Every length in meters, with no `unit_scale`. A version 3 record is refused: re-export. |
| 3 | The GLB carries the record as it stands and its files by name; no fade rides a material. Version 2 is refused. |

A horizon map of the earlier coverage encoding is refused by every reader, and the silhouette stands in. A map baked
before the interior distance field (no marker at the pyramid tile's `(S/2, S/2)`) still reads, its inner penumbra
taken from heights alone.

## Links

- [Shadow Rig](https://github.com/m3trik/tentacle/blob/main/docs/tools/shadow_rig.md), the tool that writes it.
- The code: `ShadowRecord` (the record), `ShadowProjection` (placement and fade), `ShadowHorizon` and
  `HeightFieldMap` (the map), in pythontk's `geo_utils`; `api.describe` reads each.
- The readers: unitytk's `ShadowPlane` and `ShadowPlaneImporter`; the WebXR preview's `shadow_rig` feature.

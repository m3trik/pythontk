# Live WebXR preview

A GLB served from this machine to a page that swaps in each new version without a reload: an orbit view on a
desktop, and a real `immersive-vr` session in a tethered headset, since a page on `127.0.0.1` is a secure context.
Baked lightmaps, clips, shadow rigs and articulated rigs ride the GLB, so the page shows the scene as it ships.

## How it is built

```
  Maya / Blender selection           scope: selected / visible / all
        |  the host's FBX write, inside the export bracket (the producers refresh the data_export carrier)
        v
  FBX                                geometry, embedded textures, the carrier
        |  GlbPipeline.build: the build the Scene Exporters' GLB task runs too
        |    downsize   FbxMedia.downsize, the embedded textures to the texture ceiling
        |    convert    MeshConvert.fbx_to_glb: FBX2glTF, then one edit session of repairs and records
        |    reduce     MeshConvert.reduce_glb_animations, when a key tolerance is named
        |    optimize   MeshConvert.optimize_glb_textures, last
        v
  GLB                                PreviewServer.publish(): version += 1
        |  the page polls /manifest.json every second and reloads only when the version changes
        v
  three.js page                      reads the file's `rendering` record and lights the model by it
```

The GLB's content is never the preview's own: materials, lightmaps, render effects and the texture policy all come
out of `GlbPipeline`, so a fix to any of them lands in the export and the preview at once. A push runs **no export
tasks and no validation checks**: those are the Scene Exporter's. To see an export's whole run, export the GLB and
publish that file.

| Part | Owns |
|---|---|
| `PreviewServer` | the loopback server, `/manifest.json` versioning, the page and its active scripts, the read-only guest listener a share fronts, `/scene.json` |
| `ShareTunnel` | a loopback port at a public HTTPS link: the tunnel clients, their lifetime, the stable alias; knows nothing of the preview |
| `GlbPipeline` | the GLB build, for the preview and the Scene Exporters alike |
| `PreviewDeliverer` | the build's dials (container, scratch, release) and the publish |
| `PreviewBridge` | the export defaults and the `push`, `publish_file`, `url`, `share`, `stop` surface |
| `MeshConvert` | every GLB edit, the handoff note, the materials, the lightmap binding, the published lighting recipe |
| `net_utils/preview/viewer.html`, `kernel/` | the page and the viewer it imports |
| `net_utils/preview/features/` | behavior the page gains by activation, never by being edited |
| mayatk, blendertk | the host's selection, the FBX write, the scene's state (`WebXrPreview`) |
| extapps `webxr_preview` | the WebXR Preview panel; standalone it drives a `FilePreviewBridge` |

## Pushing

```python
import mayatk as mtk

preview = mtk.WebXrPreview()       # btk.WebXrPreview in Blender
preview.push()                     # the first push opens a tab; later ones swap the model in it
preview.push(scope="visible")      # every visible mesh; "all" includes hidden objects
preview.scope_objects("visible")   # what a scope resolves to, without pushing
preview.url                        # the localhost URL, for a tethered headset's browser
preview.stop()                     # release the port, and end any share
```

One deliverer is shared per class, so the port, and the tab pointed at it, last the session. An unknown scope
resolves to the selection: a scope never widens a push. The export defaults (`PreviewBridge.params_defaults`):
materials on, textures embedded (the browser fetches only what the server hosts), animation off (the scene's render
effects still play), triangulation off (the converter triangulates).

**A GLB you already have** goes straight to the page, on the same server and tab:

```python
preview.publish_file("C:/assets/vendor_chair.glb")   # no host, no export, no conversion
```

It is copied, never moved, and published exactly as authored: no materials pass, no lightmap wiring, no texture
re-encode. A `.gltf` is refused: its `.bin` and textures would not be served.

**The parts of one scene** (a room, its props, a character, each exported on its own) are published as one version
and shown together, each at its authored place:

```python
ptk.FilePreviewBridge().push(objects=["C:/scene/room.glb", "C:/scene/props.fbx"])
```

What belongs to a file runs on each part: its fades, its lightmaps, its clips (all in one picker, each bound to its
own file's nodes). What belongs to the deliverable comes from the first part that carries it: the reflection probe
and the lighting recipe. The first file is the primary: `scene.json`, a still's and a recording's name read it.
**View** lists the parts, each a switch that hides it, kept across pushes by name; two files named alike are
numbered.

**A push can be shown what the scene does not carry.** `push(data_export={...})` overlays the GLB's in-band records
for that push only (`MeshConvert.overlay_data_export`; `None` clears one), and nothing upstream is written. The
Render Effects option boxes' **Preview in WebXR** uses it (`MeshConvert.effect_preview_channels`): the selection
plays the fade or pulse at the box's settings, alone on one clip. The push's result lists the records the overlay
replaced under `data_export`.

## The page

The model stands at its true size, centered on the floor. The bar is a menubar, one button per category, and a
category shows only while something under it applies to the model on screen:

| Menu | Items |
|:---|:---|
| View | Frame model (`f`); Turntable (`t`); Clip descriptions; Sounds; one switch per part |
| Environment | Reflection probe; Show capture point and box; Lighting details (window) |
| Inspect | Performance (window, `i`) |
| Export | GLB (one per part); Image…; Playblast… |
| Rig | Pose rigs (window) |

An item is an action (a label ending in `…` asks first), a switch, or a window that stays up, top right. One table
holds every key, so a key has one owner. **Clip descriptions** captions the view with the shot's note from the
DCC's Shots panel, never in a still or a playblast. **Sounds** plays the file's `audio` cues with their clip, from
wherever the playhead stands; a paused or scrubbed page is silent, and a browser plays nothing before the first
press on the page. Both are on by default and kept by the browser. **Export ▸ GLB** saves the file as served, for a
guest too.

**The overlay** says what the deliverable is, in meters:

```
● v12 · 9.5 MB · updated 3:04:24 PM
757 objects · 98,212 tris · 12.4 × 3.1 × 8.2 m
46 of 50 objects lightmapped · 13 clips · 3 animated materials
⚠ 2 baked objects render unlit — no lightmap bound: wall_A, wall_B
```

- **Objects** are the file's mesh nodes; three.js draws each primitive as its own mesh, so draws are Inspect's
  count.
- **Lightmapped** counts objects, the unit a bake is made in.
- **Animated materials** are those a fade, highlight or animated emission drives. A faded material is opaque at rest
  and blends only while its alpha is below 1; at 0 its node is hidden. A highlight over an emissive map sets the map
  aside for the spans the highlight is above 0.
- **An indicator light** (a `render_effects` material with `states`) wears a glow card while lit, never under 8 px
  across, so its color and blinking read from afar; unitytk's `IndicatorGlow` draws the same.
- **The warning line** is what the load found wrong that the render cannot show: a baked object with no lightmap
  bound, a lightmapped object without its second UV set, a name two nodes answer (left alone, never guessed), a map
  the page cannot read. The first is on the overlay; all of them, with every name, go to the console.

Scripts read the same measurement as `viewer.specs`.

**Inspect** (the `inspect` script, **Inspect ▸ Performance** or `i`) measures what the preview costs on the device
rendering it: frame time against the display's budget (the headset's own in a session) and the frames that missed
it; CPU time, GPU time where the browser exposes a timer; draw calls and triangles; estimated GPU memory, the
environment maps included; what the file's bytes are; the load's phases. **Copy report** puts it on the clipboard as
JSON. In a headset it rides beside the view as a card (**B** or **Y**).

**The Environment menu** says what lights the model: the bake's reflection probe when the file carries one, else
the page's studio. **Reflection probe** switches it off for this view, which draws exactly as the file shipped
without a probe would; each load starts with it on. **Show capture point and box** draws where the probe was
captured and the box its reflections project onto. The menu is not drawn in a headset: set it before entering.

## In a headset

**Enter VR and you stand in the model at its true size**, under the start camera (below), else at the center of the
model's footprint on its floor.

| Control | Does |
|---|---|
| **Left stick** | walk where you look, with a comfort vignette; it follows the floor up a step (0.45 m) or down a drop (1 m) |
| **Right stick, sideways** | snap-turn 45° about your head |
| **Right stick, forward** | aim a teleport arc (cyan where you can land, red where you cannot); release to jump through a short blink, pull back to cancel |

A jump puts your head over the landing, facing the way you were. The controllers are drawn from the WebXR
input-profiles CDN; unreachable, they are simply not drawn.

**Locomotion off** (`preview.deliverer.locomotion = False`, the panel's **Locomotion** box) keeps a session where it
starts: free to look round and step about the room, but not to go anywhere. The page reads it on every poll, so a
session under way, a share's guests included, stops within a second and is brought back to its start.

**A recenter** (holding the headset's system button) puts a viewer still standing at the start back there, facing
its way; one who walked off with the sticks keeps their place.

**Where a view starts: a camera named `user_pos`.** The headset arrives on the floor under it, facing its view
direction; the desktop view opens through it, with its horizontal field of view, orbiting about what it looks at.

- The push ships it whatever the scope.
- The name is `preview.deliverer.user_pos` (`None` for no start); a new name reaches the next session without a
  publish.
- A Maya namespace is looked through (`set:user_pos`), and a tie (two nodes answering alike) starts no view and is
  named on the warning line.
- In Blender, keep it visible: Blender's export ships only what it can select.
- A locator or an Empty with the name places the headset only; the desktop frames the model as usual.

## Sharing a link

**Turn sharing on, send the link, keep pushing.** Anyone with the link opens it in a browser, a standalone headset's
included (the link is HTTPS, so it gets its VR button). A share is view-only and live: every push reaches every guest
on their next poll, each guest renders on their own device, and nothing a guest does writes to this machine. Only the
builder installs anything (a tunnel client).

```python
info = preview.share()               # {"url": the link to send, "guests": 0, ...}
preview.share(provider="tailscale_funnel")
preview.share(private=True)          # a fresh random link, good for this share only
preview.ping_share()                 # {"ok", "ms", "route", "verified", ...}: can a guest reach it?
preview.share_url                    # None once the share ends, or its tunnel dies
preview.unshare()                    # the owner's page and server are untouched
```

**A link is checked before it is announced as working.** `ping_share` asks the link for the guest manifest the way a
guest would: the name resolved by public DNS (`NetUtils.public_addresses`), never this machine's resolver, which can
answer with a tailnet address; the certificate checked with the trust a browser has (`NetUtils.tls_context`). It
passes only when this share, at this server's version, answers. A name public DNS lacks fails; a tailnet-only link
goes through this machine (`route: "local"`). It asks up to three times, two seconds apart.

**A private link** (`private=True`) adds a random path segment (96 bits) that the guest listener requires: anything
outside it is a 404. The next share has another, so the last link opens nothing; a private share keeps no alias.

**How the share is kept read-only.** `PreviewServer.share()` opens a second listener on loopback and fronts that
one with the tunnel. Who may write is decided by which listener a request arrived on, never by a header a client
could claim. The guest listener:

- serves an allow-list: the page and its kernel modules, the manifest, exactly the files the manifest names, and
  `scene.json`; it never lists a folder;
- refuses every write (`/settings`, `/snapshot`, `/playblast/*`: 403) and any body over 4 KiB; the owner-only scripts
  (`playblast`, `snapshot`) are not served, and its manifest says `"guest": true`;
- counts guests per tab (`guest_count`), never as the owner's viewer, so a guest watching never stops a push from
  reopening the owner's closed tab;
- answers only the names admitted: loopback and the tunnel's public name. The owner listener admits no public name.

**Providers** are a registry of plain values (`ShareTunnel.PROVIDERS`):

| Provider | Link | Trade-off |
|---|---|---|
| `cloudflared` (the default when installed) | random `https://<words>.trycloudflare.com` per share | no account; any number of shares at once; TLS ends at Cloudflare's edge |
| `tailscale_funnel` | stable `https://<machine>.<tailnet>.ts.net` | TLS ends on this machine; relayed, so large pushes load slower; Funnel must be enabled for the tailnet; three shares at once (on ports 443, 8443 and 10000); a new name can take minutes to reach public DNS |
| `tailscale_serve` | the same name, tailnet only | nothing public; a headset needs the Tailscale app |

`provider=None` takes `PYTHONTK_SHARE_PROVIDER`, else the first installed of `ShareTunnel.PREFERENCE`. A start returns
only once a public resolver answers the link. A provider that stops on a one-time step in a browser (Tailscale, until
the tailnet enables Funnel) hands that page to `share(on_step=)` and waits up to ten minutes; with no `on_step`, the
share raises `ShareTunnel.StepRequired`. A first share fails at once, with the step to take, when the tailnet has not
enabled Serve or Funnel, when an outbound firewall blocks the client (it names the executable to allow), when the
client is missing (the panel offers cloudflared's download), or when every Tailscale port is serving.

**Lifetime.** The client runs in a kill-on-close job on Windows, so it dies with the DCC however the DCC ends.
`stop()` ends any share first, and an `unshare()` or `stop()` landing while a share still waits on its provider
cancels it.

**A link that never changes (the alias).** Point two environment variables at a page your own web server serves:

```
PYTHONTK_PREVIEW_ALIAS      = me@myserver:/srv/www/vr/index.html   (or a local or UNC path)
PYTHONTK_PREVIEW_ALIAS_URL  = https://example.com/vr
```

Every share rewrites that page to redirect to the live link (over `scp`, batch mode), and every stop rewrites it to
"nothing is being shared", which reloads itself: a bookmark in the headset lands on the next share by itself. The
alias is handed out only while its last update landed (`alias_error` says why not).

**What a share does not change**: the link is the deliverable, and a guest can save the GLB. There is no guest
authentication: a share is for the people you send the link to.

### Reading the scene as data

`/scene.json` says how the scene is built and lit, for a reader that cannot run the page (a developer's agent
comparing an engine's render, say). It is two sources, neither restated: the published GLB's own JSON, verbatim but
for embedded `data:` URIs, cut to their type and size; and the lighting recipe the page renders with (the asset's
`rendering` record, else `HandoffRecord.RENDERING_POLICY`; `renderingSource` says which). The share's link to it is
the panel's **Copy Scene Link**; the page's head names it too.

A production GLB's JSON is megabytes, so the overview inlines the smallest sections up to
`PreviewServer.SCENE_INLINE_BYTES` (128 KiB) and indexes every section; a section is read a page at a time:

```
GET /scene.json                              overview: about, rendering, viewer, gltf (inlined), sections
GET /scene.json?section=nodes                {"section", "total", "start", "items", "next"}
GET /scene.json?section=nodes&start=1880     follow "next" until it is null
```

Every answer carries `schema` (`pythontk.preview.scene/1`), `asset` and `version`. What the page measured on its
device is not in it: that is Inspect's **Copy report**.

## Extending it

Work on the deliverable goes into the build; work in the page is a script. Neither edits a DCC bridge.

**The build.** `GlbPipeline.build` is the call both Scene Exporters make. A channel repair, an encode, a resolution
ceiling goes into that chain (`MeshConvert.fbx_to_glb`'s edit session for anything that reads the JSON, the
pipeline's stages for anything that rewrites the container), and the preview shows it on the next push. A failed
downsize is a warning; a failed conversion or texture pass raises.

**Scripts.** The page gains behavior when the server activates an ES module, which the page imports and calls once
with its `viewer` object:

```python
bridge.push(scripts=["turntable", "inspect"])          # this push
bridge.push()                                          # leaves the active set alone
bridge.push(scripts=[])                                # clears it
bridge.push(scripts={"mine": "C:/tools/overlay.js"})   # your own module
```

`scripts=None` leaves the server's set alone, since the server outlives every push. `add_script`, `remove_script` and
`set_scripts` are for code that owns a server directly; what they register persists.

Seven ship with the page (`PreviewServer.SCRIPTS`): `turntable` (holds still in a headset), `inspect`, `snapshot`
(Export ▸ Image…), `playblast` (Export ▸ Playblast…), `shadow_rig` (the shadow planes, as
[Shadow planes](formats/shadow_planes.md) states them), `articulated_rig` (poses and grabs the `articulation` record's rigs;
see [Articulated Rig](https://github.com/m3trik/tentacle/blob/main/docs/tools/articulated_rig.md)) and
`look_capture` (drives `viewer.lighting` for `LookCapture`). `shadow_rig`, `articulated_rig` and `playblast` turn on
by themselves for a GLB carrying `shadows`, `articulation` or `animation` (`PreviewServer.AUTO_SCRIPTS`), and the
page holds a load until every script its manifest names has registered.

**The `viewer` object** a script is handed (`kernel/api.js`, versioned by `viewer.apiVersion`: a renamed or removed
member bumps it, and the old name works with a warning for one window):

| Member | For |
|:---|:---|
| `THREE`, `scene`, `renderer`, `camera`, `controls`, `pivot`, `model`, `parts`, `bounds` | the stage; `parts` is `[{name, model, gltf}]` in publish order |
| `policy`, `specs`, `guest` | the lighting recipe, the load's measurement, whether this is a view-only share |
| `menu(category, {title})` | a menubar menu; its `add('action' \| 'toggle', {label, title, key, group, order, when, enabled, run \| value, onChange})` files an item, `setBadge(text, owner)` marks the button while a job runs, `refresh()` re-asks `when` |
| `window(category, {title, label, key})` | a persistent panel: `section(title)` with `setRows`, `addButton`, `addSlider`, `addToggle`; `show`, `toggle`, `onShow` |
| `addButton`, `addPanel`, `showDialog({title, fields, confirm})` | a bar button; a free panel of rows; the page's one modal, which resolves to `{key: answer}` or `null` |
| `addHeadsetCard({name, width, height, metres, over})` | a card of text in the headset, where the page's chrome is not drawn |
| `environment`, `lighting` | the probe and the environment maps held; `relight({maps, images, probe, highlights})`, `restore()`, `renderLinear({camera, width, height})` |
| `nodeResolver(gltf, model)`, `nodeName(gltf, index)`, `materialsOf(node)` | a glTF node index to the object the loader made of it, through the loader's own table |
| `mixer`, `playClip`, `playing`, `setPlaying`, `poseAt`, `shotAt`, `descriptionAt`, `clip` | the transport; `clip` is `{name, duration, fps, sequence}`, `fps` 0 where the file states none |
| `captureSize(maxEdge)`, `refusal(response)`, `download(url, name)` | writing a file through the server: the size to render at, the server's reason for a refusal, a download by a path relative to the page |
| `grab` | grabbing, below |
| `setRendering(on)` | stops or restarts the frame loop, for a page driven headless |
| `on('load' \| 'frame' \| 'rendered' \| 'key', fn)` | the page's events; `'rendered'` carries `cpuMs` and `renderMs` |

A script that throws is logged and contained: an optional module never makes a good preview look broken, in a
headset where the console is not visible. A hook the page does not emit never fires, silently.

### The runtime's anatomy

The page is plain ES modules, served as written (no build step), laid out as the code standard's holon (§0):

| Part | Here |
|:---|:---|
| Surface | the `viewer` object, its events, and the manifest keys of `kernel/records.js` |
| Model | host-free modules on plain arrays, no three.js: each feature's `model.js` and `kernel/math.js` |
| Adapters | the three.js-bound modules: the kernel (`kernel/`, one part per module) and each feature's entry module |
| Seams | features activated through the manifest (`PreviewServer.SCRIPTS`, `add_script`); the kernel's events |
| Contracts | `kernel/records.js`, generated from `ptk.SceneRecords` by `m3trik/scripts/sync_scene_records.py` |
| Proof | `check_js_types.py` (`tsc --checkJs`), `check_layers.py` (features over the kernel, peers of each other), the Playwright suites, and the golden cases every model port is held to (`ptk.Conformance`) |

**Served as laid out.** The kernel is served at `kernel/`, each active packaged feature at `features/<name>`, a
caller's own module at `scripts/<name>.js`, so relative imports resolve as on disk. A script may import the kernel's
pure modules (`../kernel/math.js`, `../kernel/records.js`), or a feature's model while that feature is active. An
edit to any kernel module reloads an open tab.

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

### Grabbing

`viewer.grab.register(object, {begin, move, end})` makes an object, and every mesh under it, a thing a
hand takes hold of. Every way of holding it is the same three calls:

| Call | Carries |
|:---|:---|
| `begin({source, point, pose})` | the world point taken hold of and the pose of what took it; return `false` to refuse |
| `move({source, point, rotation})` | where that point should be now, and the holder's turn since `begin` (`null` from a mouse) |
| `end({source})` | the hold is over |

`source` is `'mouse'`, `'left'` or `'right'`. On the desktop a press on a registered object is taken ahead of the
orbit controls, the drag carries the point across the camera-facing plane, and the wheel pushes it away or pulls it
closer. In a headset a grip, a trigger or a hand's pinch takes what the hand is inside of or within 10 cm of, else
what its ray points at within 20 m. The page moves nothing itself; a script that poses nodes over a playing clip
re-applies its pose in `'frame'`. Tests drive the same path with `grab.press`, `grab.drag`, `grab.release` and
`grab.step`.

## What the GLB carries

WebXR renders through WebGL 2, an OpenGL ES profile, so normal maps are **+Y green (OpenGL)**, as glTF requires; a
DirectX map previews with its lighting inverted on every slope.

**Materials.** The FBX's `materials` record is literal glTF 2.0; the build copies each record material onto the GLB
material of its name (`MeshConvert.apply_glb_materials`), so the GLB's materials are the record's. A file without a
record is read into the same model from its own materials.

| glTF slot | Source |
|---|---|
| `baseColorTexture` | the record's; a packed `Albedo_Transparency` map passes through as it is |
| `normalTexture` | the record's, on UV set 0, with its tangents repaired (below) |
| `metallicRoughnessTexture`, `occlusionTexture` | the packed ORM (`<base>_ORM.png`): R occlusion, G roughness, B metallic; no occlusion on a material only lightmapped objects wear, whose bake holds it |
| `KHR_texture_transform` | the DCC's UV repeat and offset, in glTF's UV space |
| `emissiveTexture`, `emissiveFactor`, `KHR_materials_emissive_strength` | emission above 1 is the strength, since glTF caps the factor at 1 |

Every normal-mapped primitive ships a `TANGENT`. FBX2glTF writes its handedness as +1 everywhere, wrong on a
mirrored UV shell, so `MeshConvert.fix_glb_tangents` sets each vertex's from the way its UVs run and rebuilds a zero
tangent. If a normal map reads inverted on one object only, check whether its UV shell is mirrored. Any registered
packing (ORM, MRAO, MSAO, Metallic_Smoothness) is repacked to glTF's ORM, smoothness turned to roughness, and an
absent channel stands at its absent value (dielectric, matte, unoccluded), never a white map that would make the
scene metallic.

**Lightmaps** bind no material slot. The DCC's bake commits a `lightmaps` record on the `data_export` carrier; the
FBX carries it as a user property, and the build carries it into the GLB as it stands, every file it names riding
as the bufferView named by that file (`SceneRecords.GLB_MEDIA`). A lightmap's range does not fit a PNG, so the encoder
divides by the map's peak and states the divisor as the view's `extras.scale`; lightmaps re-encode lossless and are
never resampled, and the probe rides as OpenEXR. The page resolves each entry to its node (exact name, then
namespace-tolerant, same-named objects told apart by `hierarchy`; a tie is left unlit and said) and binds the map on
UV set 1 at the entry's `scaleOffset`. Objects that light differently each take a copy of their material at load,
so none wears another's lighting and an unbaked wearer stays as authored. The record names each map by file name
alone; the build looks in the host's texture folders (`PreviewBridge.lightmap_search_dirs`) and the GLB's folder, and a map
found nowhere leaves its objects unlit and is reported in the push result's `lightmaps` (`expected`, `bound`,
`unbound`). A missing `TEXCOORD_1` means no lightmap: the export left out the lightmap UV set.

**How a baked material is lit** is the file's `rendering` record, which every reader follows:

- The key light goes off once anything is baked: the bake already holds the diffuse light.
- A baked material takes only the environment's specular, never its diffuse, which the bake already holds; its
  reflections are scaled by how lit its bake is (`lightmappedMaterials.reflectionNormalization`).
- A baked normal map is relieved along the key light's direction (`lightmappedMaterials.normalRelief`), so normal
  detail reads on a lightmapped surface.
- A texel is a white card's radiance, drawn as stored: a surface's baked diffuse is texel × albedo, as in Unity and
  Arnold.
- **The bake's reflection probe replaces the studio**: the page prefilters it, box-projects reflections onto the
  room, and plays it at `environment.probeIntensity` 1. The bake's lights are drawn into copies of the probe, one
  per group of receivers (`probe.highlights`), so metals show their highlights at no per-frame cost; a light the GLB
  carries as `KHR_lights_punctual` stays off over a bake.
- Unbaked materials in the same asset are ordinary PBR surfaces and take the full environment.

A lightmap costs one texture fetch and a multiply; a desktop probe is about 1.3 MB in the file and a 6.3 MB map in
GPU memory, which takes the studio's place.

**Why a lightmap, not a fused unlit bake** (albedo × light in one texture): light is smooth and albedo is detailed,
so one map for both pays albedo's resolution for the light, or leaves the albedo at the light's; and objects that
share a tiled material would each need a copy of it. A lightmap also keeps the normal and roughness response, and
light past white. Fusing wins only where every surface has texels of its own and fragment cost or portability decides,
as on a mobile turntable; the bakers have no such level.

**The GLB says what it is.** Every record rides the node named `data_export` at the root, under its key, its JSON in
the node's `extras`; the note, `handoff`, rides `asset.extras`: its instructions, the approved scene part by part,
each record by name and size, and what was left out. Every record and field is in
[the deliverable format](formats/deliverable_format.md),
generated from the declarations the readers enforce. A file read with no pythontk:

```python
handoff = ptk.MeshConvert.read_glb_handoff("scene.glb")   # or any glTF JSON reader
print(handoff["instructions"])
```

A reader that ignores the records shows the scene as authored, without its bake. `MeshConvert.verify_glb` checks a
file against what it says of itself. A host's own glTF export is finished by the same pass
(`MeshConvert.finish_glb`), so its records land alike.

## Preview and export are one deliverable

The preview is the approval gate, so the GLB a developer receives is the one the artist signed off. The WebXR
Preview panel's **Textures** rows are the Scene Exporter's own (`ExportProfile.glb_options`, the same labels),
resolved by the same method (`ExportRun.glb_texture_params`), and a push hands them on:

```python
preview.push(glb_options={"optimize_textures": 4096, "texture_file_type": "ktx2"})
```

Set the two panels alike and the GLB's textures are alike. One row starts apart: a push's Texture File Type starts at
**WebP**, small on the wire, and an export's at **Original**, which any importer reads. The preview offers only what
a GLB can carry, and no Template Budget (the export's Texture Template conversion does not run in a push). A plain
**Optimize** takes the web ceiling (`MeshConvert.WEB_DELIVERY_MAX_SIZE`, 2048 px); **OFF** resizes nothing. KTX2
ships without PNG or JPEG twins unless asked (the exporters' **KTX2 + PNG/JPEG**).

A scene that declares shots ships one take per shot, and the GLB's clips are those takes;
`MeshConvert.apply_glb_animations` warns when the `animation` record names takes the file has no clip for.

## Watching shots

A deliverable with clips gets a picker and a transport. A shot deliverable carries one clip per shot, in timeline
order, and the page builds `FULL SEQUENCE` from them, each cut holding the clip's last frame for one frame at the
record's rate. It opens on the first shot whose clip plays. The readout names the shot the playhead stands in and the
time, never a frame number:

```
  SHOT_B · 3.40 / 4.03s
```

A record of a version the page does not read gives no shots or descriptions; the clips play by name. Re-export the
file.

## Recording a clip

**Export ▸ Playblast…** writes the clip the transport is on, a shot or `FULL SEQUENCE`, to a movie. It is a playblast,
not a screen recording: the page poses frame *i* at *i* / rate seconds, renders and hands the pixels over, so a busy
device, a headset and a desktop all write the same file at the scene's rate. A file that states no rate is asked for
one (24 fps by default).

```
  page          poseAt(i / rate) -> render -> snapshot         one per frame
  workers       snapshot -> PNG -> POST /playblast/frame       several at once
  encode        pythontk.SequenceEncoder -> ffmpeg -> <deliverable>_<clip>.mp4
```

The encode is the code Maya's playblast exporter runs (`SequenceEncoder`), so "MP4 (H.264)" means one thing.

| Preset | Long edge | CRF |
|---|---|---|
| Draft (720p) | 1280 | 23 |
| Standard (1080p) | 1920 | 20 |
| **High (1440p)**, the default | 2560 | 16 |
| Maximum (4K) | 3840 | 16 |

- The frame is rendered at the preset's size, never upscaled, within what the GPU allocates.
- The prompt states what will be written and offers the preset and two burn-ins, both off by default: the shot
  name and time, and the shot's description. Its answers are kept for the tab.
- A push landing mid-recording drops it, and one landing while the prompt is up dismisses it.
- Recording inside an immersive session is refused: the canvas there is the mirror.
- A dropped frame fails the encode rather than shortening the movie.

A push of an exporter's GLB, or of a file, records beside that file as `<glb stem>_<clip>.mp4`; a scene push records
into the serve root, and the page downloads it. Either way `/playblast/<token>` serves the finished file.

## Exporting a still

**Export ▸ Image…** saves the view as it stands, the pose the transport holds included, as a PNG: *As shown*, or
1920, 2560 (the default) or 3840 px on the long edge, rendered at that size. The overlay and the menubar are not in
it. It lands where a recording does, numbered and never overwritten (`<deliverable>_view_001.png`); the name is the
server's, so nothing in the request can name or place the file. The route takes a PNG only, under
`PreviewServer.MAX_SNAPSHOT_BYTES` (64 MiB). It is refused inside an immersive session and with no model loaded.

## Cost and budget

Every push reports where its time went (`timings`, and `PreviewBridge.timing_summary` renders it):

```
Push took 333 s: export 6.7 s, downsize 7.5 s, FBX2glTF 290 s (87%), GLB passes 9.1 s, texture pass 10 s.
```

**The converter is the push, and its cost is the animation bake, not the bytes.** FBX2glTF evaluates every node at
every frame of every take, animated or not, so the levers are on the DCC side: the take and timeline range, and the
node count (hidden rig helpers; **Visible** scope leaves them behind). Textures off still leaves a conversion of
minutes on an animated scene. The server's part is a rounding error: a manifest poll round-trips in milliseconds.

**GPU memory, not the download, limits how large a scene previews**, since every image decodes to RGBA. **KTX2**
(`texture_file_type: "ktx2"`, the Texture File Type row) keeps textures block-compressed on the GPU: UASTC for normal
and data maps, ETC1S for color, lightmaps kept lossless. It needs KTX-Software's `toktx` (the push raises with the
install link when it is missing). Two levers ride with it: **Secondary Map Size** caps the packed data maps below the
primary ceiling, and **KTX2 RDO** trades a measured quality cost for smaller UASTC. **GLB Key Tolerance** reduces the
per-frame animation keys (`GlbPipeline.build(key_tolerance=...)`).

## Gotchas

- **The page needs `unpkg.com`**: three.js loads from a CDN. Blocked, the page says so after 8 s rather than staying
  dark.
- **WebXR needs localhost or HTTPS.** Over a plain-HTTP LAN address the VR button never appears; a standalone
  headset gets HTTPS from a share.
- **A VR runtime made active after the browser started is invisible to it** until the browser restarts
  (`edge://restart` keeps the tabs); the page names the switch when it sees one.
- **On a hybrid-graphics laptop, start the browser on the GPU the headset uses** (Windows Settings ▸ Display ▸
  Graphics ▸ High performance). Otherwise the page ends the failed session and presses Enter VR again by itself, once.
- **Draco-compressed GLBs do not load**: the page has no decoder.

## Links

- [WebXR Preview](https://github.com/m3trik/extapps/blob/main/docs/tools/webxr_preview.md), the panel.
- [The deliverable format](formats/deliverable_format.md):
  every record the GLB carries.
- [Shadow planes](formats/shadow_planes.md) and [Look match](look_match.md), whose readers run in the page.

# Live WebXR preview

**Select geometry in Maya or Blender, press one button, and see it in a headset — then keep
pressing it.** The page does not reload, is not re-opened, and needs no interaction: a tab left
open in a PC-tethered headset picks up each new push on its next poll, so the loop is *change the
scene, push, look up*.

This is the shared preview pipeline: how the deliverable is built, what survives the trip, and
which parts are load-bearing when it looks wrong.

**Nav**: [← pythontk docs](README.md) · Related: [mayatk scene data nodes](https://github.com/m3trik/mayatk/blob/main/docs/data_nodes.md) · panel: [extapps `webxr_preview`](https://github.com/m3trik/extapps/tree/main/extapps/webxr_preview)

---

## The one-paragraph description

> A live glTF preview bridge. The DCC exports the selection to FBX, `MeshConvert` converts it to
> GLB and repairs the channels FBX translation loses, a loopback HTTP server publishes it under a
> version number, and a bundled three.js page polls that version and hot-swaps the model. Because
> the server binds `127.0.0.1` it is a *secure context*, which is what makes `navigator.xr`
> available — so the same page is an orbit-controls preview on a desktop and a real `immersive-vr`
> session with a headset attached. Baked lightmaps ride along in-band, so a baked scene previews
> lit with no extra step.

The design rule worth repeating to devs: **the deliverable is self-describing.** Everything the
viewer needs — complete materials, the lightmap block, the handoff that says how to read it all
— is in the GLB itself, its own `extras` holding the rest. There are no side files to keep together, and no viewer-specific data
format: a third-party glTF tool opens it and gets a sane, if plainer, result.

## The chain

```
  Maya / Blender selection            (scope: selected / visible / all)
        |
        |  MayaExportMixin / BlenderExportMixin._export_fbx  (the hand-off mixin's
        |  FBX write, inside the export bracket: the producers refresh the
        |  data_export carrier, the render effects' curves among them, viewport
        |  material bindings are suspended for the write and put back after): the
        |  carrier states every material and the handoff, as the Scene Exporter's
        |  FBX does.
        v
  FBX   (payload: geometry + embedded textures + the carrier)
        |
        |  GlbPipeline.build  --  the SAME build TaskManager.create_glb runs for the
        |  Scene Exporter's GLB deliverable; the two callers hand it dials only:
        |    downsize   FbxMedia.downsize the embedded textures to the texture ceiling
        |    convert    MeshConvert.fbx_to_glb: FBX2glTF reads the FBX with its grayscale
        |               embeds expanded (FbxMedia.expand_grayscale -- it packs a gray
        |               roughness/metallic map as white); then alpha repair, image
        |               dedupe, materials record, handoff, dead-texture sweep, lightmaps (the host's
        |               live map folders),
        |               shadow rigs, clips, visibility gates, fades,
        |               skin + tangent repairs, animation manifest -- one edit
        |               session, and a report back
        |    reduce     MeshConvert.reduce_glb_animations when a key tolerance is
        |               named: each clip keeps only the keys its interpolation needs
        |    optimize   MeshConvert.optimize_glb_textures, last, on the closed file
        v
  GLB   (deliverable)  --  PreviewServer.publish()  ->  version += 1
        |
        |  page polls /manifest.json every 1s, reloads only when `version` changes
        |  and imports whatever `scripts` the manifest names
        v
  three.js viewer  (localhost => secure context => WebXR)
        |
        |  reads the `rendering` record out of the GLB it just loaded
        v
  the lighting the asset was signed off in
```

The preview's job is to show what the target platform will get, so the GLB **content** is never
the preview's own: the materials, the lightmaps, the render effects, the texture policy all come out
of `GlbPipeline`, and a fix to any of them lands in the export and the preview at once. Its texture
settings are the Scene Exporter's own rows, resolved by the exporters' own method (see *Preview and
export are one deliverable*). What the preview decides for itself stops at where its scratch files
live, and the fact that it runs **no export tasks or validation checks** -- those
belong to the Scene Exporter, and the preview must stay fast enough to press after every tweak.
When you want the exporter's *whole* run checked, export the GLB and publish that file (see
*Publishing a GLB you already have*).

Ownership, because it decides where a fix goes:

| Layer | Owns |
|---|---|
| `pythontk.PreviewServer` | the loopback server, `/manifest.json` versioning, viewer liveness, materializing the page **and the active viewer scripts**, the **read-only guest listener** a share fronts, and **`/scene.json`**, the published scene as data |
| `pythontk.ShareTunnel` | a loopback port at a public HTTPS link: the tunnel CLIs (registry), their lifetime, the HTTPS port a share takes beside another, the stable alias -- knows nothing about the preview |
| `pythontk.GlbPipeline` | **the GLB build** -- downsize, convert, optimize, in that order, for the preview AND the Scene Exporters' GLB output |
| `pythontk.PreviewDeliverer` | the build's dials (container, scratch, release) and the publish |
| `pythontk.PreviewBridge` | the glTF-appropriate export defaults and the `push()` / `publish_file()` / `url` / `share()` / `stop()` surface |
| `pythontk.MeshConvert` | every GLB edit, the handoff block's schema, the materials record's application, the lightmap binding, **the published rendering policy** |
| `net_utils/preview/viewer.html` + `kernel/*.js` | the page (markup) and the viewer it imports: binding each lightmap the `lightmaps` record names on its object, framing, headset locomotion, and **spending** the rendering policy it reads out of the file |
| `net_utils/preview/features/` | optional behavior the page gains by activation, never by being edited |
| `mayatk` / `blendertk` | reading the host's selection, exporting the FBX inside the export bracket, reading scene state |
| extapps `webxr_preview` | the WebXR Preview panel and its Slots class: standalone it drives a `FilePreviewBridge`; a DCC that opens it injects its `WebXrPreview` as the engine, adding that host's scopes |

Both DCC bridges are about a hundred lines each, most of that docstring and comments. Everything else is shared, because
mayatk and blendertk cannot import each other and anything written twice drifts twice.

## Using it

```python
import mayatk as mtk
preview = mtk.WebXrPreview()
preview.push()      # first call opens a tab; later calls swap the model in the open one
preview.url         # the localhost URL — paste into the headset's browser
preview.share()     # a view-only HTTPS link anyone can open -- see *Sharing a link*
preview.stop()      # release the port (and end any share)
```

`btk.WebXrPreview` is the Blender twin, same surface. One `PreviewDeliverer` is shared per class,
so the port — and the tab pointed at it — survives across pushes and panel reopens for the life of
the session.

**Scope** is the ecosystem's, not this bridge's — the same `selected` / `all` / `visible`
vocabulary every other hand-off offers, declared once by `uitk.bridge.Parameters.scope_spec` and
resolved here through the export mixins' host hooks (`_scene_objects` / `_visible_objects`):

```python
preview.push(scope="visible")     # every visible mesh — what the artist actually sees
preview.push(scope="all")         # the whole scene, hidden objects included
preview.scope_objects("visible")  # what that scope resolves to, without pushing
```

`scope_objects` is public because a *caller* needs the answer: pushing blind collapses "nothing
selected", "the scene is empty" and "the export failed" into one failure message, and the first two
are the user's own next action. An unknown scope resolves to the selection — a scope must never
silently *widen* a push.

### Publishing a GLB you already have

```python
preview.publish_file("C:/assets/vendor_chair.glb")   # no host, no export, no conversion
```

The one delivery shape with no DCC in it: an authored `.glb` goes straight to the page, on the
**same** server, port and tab a push already owns — so an outside asset and your own export
alternate in one viewer instead of needing a second one. It is what makes the preview usable as a
plain GLB viewer (check what an exporter actually wrote; compare a vendor's asset against your
push).

Two rules it does not bend. The file is **copied, never moved** — it is your asset, not a scratch
artifact the bridge minted. And it is published **exactly as authored**: no materials pass, no lightmap
wiring, no texture re-encode. Those passes exist to repair what a DCC export loses, and a finished
GLB has already answered them; what you see is the file. A `.gltf` is refused rather than served,
because the server publishes one file into its root and the sibling `.bin` and textures would
simply 404 — an empty scene with nothing to explain it.

In the WebXR Preview panel this is the **Source Files** row. Standalone it is the only source, so
the panel shows no Source list; opened from a DCC, the list appears above the rows with the scene's
scopes and **File on Disk** last. An empty field is not an error: **Push** opens the row's own
browse and writes the pick back, so the next push is one press — and a path is never restored from
a past session, where it would be pushed by the press meant to ask. It lives on the panel rather
than in `scope_spec`: it is a *source*, not a scope, and every other hand-off bridge would inherit a
choice it has no way to honor. The rows follow what the push will build: the texture rows come
with an FBX or a USD (an empty field or GLBs alone show none — nothing re-encodes a GLB), and the
viewer-script rows always apply — those describe the page, and the page is the same one either
source publishes to.

In the page, the model stands at its true size, centered on the floor; the view opens through the
scene's start camera when it has one (see *Where a view starts*), and **View ▸ Frame model**
frames the whole model (`f`).

The bar is a **menubar**: one button per category -- **View**, **Environment**, **Inspect**,
**Export**, **Rig** -- each opening a dropdown of what the page and its scripts offer under it.
An item is one of three kinds: an **action** (Export ▸ GLB; a label ending in `…` asks before it
acts), a **switch** (View ▸ Turntable, checked while on -- the dropdown stays open on one, so a
run of them is set in one go), or a **window** item that opens a persistent panel, top right, for
what has to stay up: Inspect ▸ Performance (the profiler), Environment ▸ Lighting details, Rig ▸
Pose rigs (an articulated rig's sliders). What shows is what applies to the model on screen: the
probe's switches only with a probe, Clip descriptions only when a clip has one, Sounds only when the file has some, a part per file
only with several, Playblast only with a clip -- and a category shows on the bar only while
something under it applies, so the bar stays the same few buttons however many scripts a push
activates, and a phone-sized viewport keeps every control in reach.

| Menu | Items |
|:---|:---|
| View | Frame model (`f`); Turntable (`t`, the `turntable` script); Clip descriptions; Sounds; one switch per part |
| Environment | Reflection probe; Show capture point and box; Lighting details (window) |
| Inspect | Performance (window, `i`; the `inspect` script) |
| Export | GLB (one per part); Image… (`snapshot`); Playblast… (auto with a clip) |
| Rig | Pose rigs (window; an articulated rig) |

Each item's key is shown beside it, and one table holds every key, so a key has one owner: a
second item claiming it is left without one (and the console says so). With a dropdown open the
arrows walk it and step to the next category's, Escape shuts it, and a press outside does too. A
window shuts from its item or its own ×. The bar's Export button says when a still or a playblast
is being written with the menu shut.

**Clip descriptions** (View) captions the shot on screen with the note the DCC's Shots panel
recorded for it -- the segment's on FULL SEQUENCE, so it changes at each shot boundary -- over the
view and never in a still or a playblast (whose own burn-in is asked as it records). On by
default; the choice is the browser's, so a reviewer who turned it off is not handed it back by
the next push.

**Sounds** (View) plays the file's own, each cue of its `audio` record with the clip it belongs to,
from wherever the playhead stands in it: a seek or a loop lands mid-sound where it should. A paused
or scrubbed page is silent, and so is a playblast. A browser plays no sound before the first press
on the page, or a touch screen's first tap (a headset's session counts). The parts of one scene each
carry the scene's sounds, and each plays once. On by default, and kept by the browser as the
captions' switch is.

**Export ▸ GLB** saves the file the page is showing, as served -- for a guest on a share too: the
link is the deliverable -- under the published file's own name.

### Previewing the parts of one scene

```python
ptk.FilePreviewBridge().push(objects=["C:/scene/room.glb", "C:/scene/props.fbx"])
server.publish_parts(["room.glb", "props.glb"])   # the server's own form
```

Several files are the **parts of one scene** -- a room, the props in it, a character, each exported
on its own -- and the page shows them **together, each at its authored place**, so they line up
the way they do in the scene they came from. One push publishes them as ONE version (a page
polling between two publishes would show half a scene); each is built as one file is (an FBX
or a USD converted, a GLB as authored). In the panel, **Source Files** takes several (`;` between them;
Browse picks as many as you select).

What belongs to a FILE runs on each part: its fades, its lightmaps (by its own manifest), and its
clips -- all of them in the one clip picker, each bound to its own file's nodes by uuid, since a
node name is unique within a file only. What belongs to the DELIVERABLE is answered once: the
reflection probe and the lighting recipe come from the first part that carries one. The first file
is the **primary**: `scene.json`, a still's and a recording's name, and a script reading the
deliverable's extras by node index (`load`'s `gltf`) read it; `viewer.parts` names every part.
**View** lists the parts, each a switch that hides it -- and a hidden part stays hidden across
pushes, by name -- and **Export ▸ GLB** saves each under its own name. Two files called alike are
numbered (`model (2).glb`), since the page tells parts apart by name.

A second slot, `#lookdev`, is the area for dials that tune how the model *reads*: the **Normals** dial (`normalTexture.scale`, saved into the GLB through `POST /settings`).
Each dial hides itself when the model gives it nothing to do, and the area follows them;
`LOOKDEV_ENABLED` holds the whole area back until there is a SET of dials worth a permanent
seat. Adding the next dial is markup inside `#lookdev`, a sync called from `syncLookdev`, and
its element in that function's `controls` list.

### What the page tells you

The overlay in the corner says what the deliverable on screen **is**, in the units you author in:

```
Maya
● v12 · 9.5 MB · updated 3:04:24 PM            the version live, and the file's size
757 objects · 98,212 tris · 12.4 × 3.1 × 8.2 m
46 of 50 objects lightmapped · 13 clips · 3 animated materials
⚠ 2 baked objects render unlit — no lightmap bound: wall_A, wall_B
```

- **Objects** are the file's mesh nodes -- what the DCC exported. three.js draws each *primitive*
  as a mesh of its own, so an object wearing three materials is three draws; that count is
  Inspect's.
- **Size** is in meters: glTF's unit, and what a headset shows 1:1 -- to hundredths below 10 m,
  tenths below 100 m, whole meters past that. It is the model's own, however a script has turned
  it.
- **Lightmapped** counts objects, never materials, and never as a bare fraction. It once read
  "51/57 lightmapped materials": a fraction of three.js material *instances* -- the lightmap bind
  gives objects that light differently their own copy of a material they share, and the loader
  clones one per vertex-color or tangent variant -- over a denominator that included every
  material nobody meant to bake. Right numbers, misleading sentence. How much of the model its bake lights is the
  fact the lighting policy turns on (see *Are they combined with the viewer's default lighting?*),
  counted in the unit the bake is made in and the panel's push report uses.
- **Animated materials** are the materials a fade, highlight or animated-emission track drives. A
  track that is not being driven looks like an object that simply pops, so the count is how you
  know they are. A faded material is **opaque at rest**: the file keeps its authored alpha mode,
  and the page blends it only for the frames its alpha is below 1 (writing no depth then: a ghost,
  held see-through for its span, shows what is behind it the whole time), back to
  opaque -- sorted, writing depth -- at full opacity; at 0 its node is hidden by the file's own
  stepped scale. A **highlight over an emissive map** keeps the map in the file: for the spans the
  channel states its highlight is above 0 (`extras.render_effects.active`) the page sets the map,
  and its strength, aside and the glow is the highlight itself; at rest the map is back
  (`render_effects` v2's contract, for every reader).
- **An indicator light** (a `render_effects` material entry with `states`: off, green, amber...)
  wears a glow card while it is lit: a soft disc in its emission's color, never under 8 px across
  (`kernel/indicators.js` `MIN_PIXELS`). A real indicator covers a pixel or two from where a person
  stands, and the look keeps bloom off, so without it neither its color nor its blinking reads
  from afar; close up the card sits just past the lens. Unity's runtime draws the same (unitytk
  `IndicatorGlow`, held to this rule by a test).
- **The warning line** is what the load found wrong, because the render cannot show it. A finished
  file states its bake in its `lightmaps` record alone -- an object is baked when an entry resolves
  to it and its map rides the file -- so the page compares what the bake meant to light with what
  bound: a **baked object with no lightmap** (its map unreadable) renders unlit, exactly like one
  never baked; a **lightmapped object without its second UV set** reads one texel of its map. A
  baked object nothing tells apart from a namesake (left unlit, never guessed), a start camera or
  an indicator's material in the same case (no start, no glow), and a lightmap the file carries but
  the page cannot read are said the same way. The first issue is on the HUD; every one, with every name,
  goes to the console.

The same measurement is `viewer.specs` for a script (and the `specs` of the `'load'` event).

### Inspect -- what the preview costs

**Inspect** -- tick it among the WebXR Preview's viewer scripts, then **Inspect ▸ Performance**
or `i` -- opens a window of what the preview *costs*, measured on the device rendering it:

| Section | Reads |
|---|---|
| **Frame** | frame time (average, 95th percentile, worst) against the display's budget -- the headset's own rate in a session -- and the frames that missed it; the page's CPU time and the part spent submitting the draw; the GPU's time where the browser exposes a timer query (desktop Chromium does; many mobile and headset browsers do not, and the row says so); draw calls and triangles per frame |
| **Model** | objects, draws, triangles, materials in the file and in three.js, lightmap coverage, what lights the model (the reflection probe on or off, its size; else the studio), animation |
| **GPU memory** | estimated from what the model uploads: block-compressed KTX2 at its transcoded size, a mip chain where one is generated, and an image several materials share once (every lightmapped object samples its atlas through a texture of its own, and all of them share one image); and the **environment** maps the page holds -- the probe and the studio, prefiltered, each by name and marked idle when it lights nothing |
| **File** | what the GLB's bytes are: images, geometry, animation, the reflection probe, its JSON |
| **Load** | download, parse, setup -- with the reflection probe's decode and prefilter as a line of its own, a part of setup -- and the first frame's program compile and texture upload |
| **Issues** | the warning line's list, whole |

The probe's per-pixel cost is the frame time with the Environment menu's switch on against
off; in a headset, set it before entering and read the card. **Copy report** puts all of it on the
clipboard as JSON for a bug report, and every load logs a summary table to the console. In a headset, where the page's own chrome is not drawn at all, the
panel rides beside your view as a card: open it on the desktop before entering, or press **B** or
**Y** in the session. How long the *push* took is the panel's business rather than the page's --
see *Cost and budget*.

### The Environment menu

What lights the model: the bake's **reflection probe** when the file carries one (see *A bake's
reflection probe replaces the studio*), else the page's studio. **Lighting details** opens a window
that says which, and what the probe is -- its size in the file, where it was captured, the box its
reflections project onto, and which faces of that box are open (read as distant). While the model
has a probe the menu holds two switches:

- **Reflection probe** turns it off and on for this view. Off, the model draws exactly as the same
  file shipped without a probe would (the Lightmap Baker's own switch): the studio lights it and its
  materials go back to their own programs. That is a preview the export can produce, not a page-only
  look, and it is what makes Inspect's frame time with it on against off the probe's cost alone.
  Each load starts with the probe on -- the deliverable as it ships -- and the HUD says "probe off"
  while it is not.
- **Show capture point and box** draws where the bake captured the probe and the box its
  reflections project onto, over the model, in its frame -- the check that the bake put its probe
  where it can see the room. An open face is drawn at the model's reach. It is no part of the model:
  Frame model and the HUD measure without it.

The menu is the page's chrome, so it is not drawn in a headset: set the switch on the desktop
before entering. Scripts read the same through `viewer.environment`.

### In the headset

**Enter VR and you are standing in the model, at its true size**, under the scene's start camera
(see *Where a view starts*); a scene without one starts you at its origin -- the center of the
model's footprint, on its floor. Getting around -- *locomotion*, which can be switched off (see
below) -- is on the thumbsticks, the scheme most VR apps default to:

| Control | Does |
|---|---|
| **Left stick** | walk where you look -- eased in and out, with a comfort vignette narrowing the view while you move; it follows the floor up a step (0.45 m) or down a drop (1 m), and a ledge taller than a step holds your height |
| **Right stick, sideways** | snap-turn 45° about your head; one turn per flick |
| **Right stick, forward** | aim a teleport arc -- cyan where you can land, red where you cannot (a wall, anything steeper than 40°); **release** to jump through a short blink, **pull back** to cancel |

A jump puts your *head* over the landing, at its height, facing the way you already were -- the
ring's arrow shows it before you commit. A controls card appears once per session where you first
look, and fades as soon as you use them. The controllers are drawn from the WebXR input-profiles
CDN (`cdn.jsdelivr.net`); unreachable, they are simply not drawn and nothing else changes.

**Locomotion off** keeps a session where it starts: under the start camera when the scene has one,
free to look round and step about the room -- the headset tracks the head, and locking that is what
makes people sick -- but not to go anywhere, and nothing of locomotion is drawn. It is the
deliverer's switch, like the start's name, applied with every publish:
`mtk.WebXrPreview.deliverer.locomotion = False`, or the **Locomotion** box in the panel's Viewer
section, which applies at once without a push. Either way the manifest carries it (`locomotion`)
and the page reads it on every poll, so a headset already in a session -- a share's guests
included -- stops within a second, and a viewer the sticks had already carried off is taken back
to where the session started, through the blink.

**A recenter** (holding the headset's system button) resets the tracked space under the viewer.
One still standing where the start put them -- always, with locomotion off -- is put back there,
facing its way, so the viewpoint holds wherever they have stepped to in the room; one who has
walked off with the sticks keeps their place while locomotion is on.

The page keeps three concerns apart, and they meet in one place:

| | Owns | Viewer API |
|---|---|---|
| **rig** | where the headset stands in the scene, and the blink that hides a cut | `viewer.rig` -- `place`, `toScene`, `directionToScene`, `fade` |
| **start** | where views begin: the desktop view through the start camera, and a session's first place | `viewer.headset.start` |
| **locomotion** | the sticks, and everything drawn for them (arc, ring, card, vignette); moves only the rig | `viewer.locomotion` -- `enabled`, `aiming`, `arc`, `target` |

`viewer.headset` is the meeting point, and the page's whole headset behavior on plain values:
`begin()` as a session starts, `step(delta, input)` each frame -- poses in the tracked space and
each stick's `[x, y]` -- `end()`, `recenter()`, and `read(frame)`, which reads an XRFrame into
that input (a stick from xr-standard's axes 2-3, or 0-1 on a controller with only a touchpad). It
is how `test_preview_viewer_live` drives every behavior above in a headless browser. The viewer
moves, never the scene: the rig re-anchors the tracked space through an offset reference space, so
the headset, the controllers and every camera three.js derives from them move together while the
model stays put. three.js drives the desktop camera from the headset while a session runs; the
page keeps the desktop view aside -- where the orbit camera stood, its field of view, its clip
planes and what it turned about -- and puts it back as the session ends (a push landing
mid-session, or **View ▸ Frame model**, re-frames the view that comes back). The session draws with a
headset's near plane, 2 cm, whatever the model's size: the desktop's is sized to the model -- 23 cm
for a 150 m ground framed whole -- and would cut away the blink, the comfort vignette and a
controller brought near the face. The surfaces a walk and an arc strike are indexed per mesh as the
session starts, so a frame tests the few dozen triangles near its casts however dense the mesh is
(a skinned, morphed, instanced or multi-material mesh keeps three.js's own raycast). The packaged
`turntable` holds still while a headset is presenting: at true scale a turning model is the world
turning around you.

### Where a view starts

**Put a camera named `user_pos` where the viewer should stand, looking where they should look.** A
camera rather than a locator or an Empty: you can look through it in Maya or Blender and see the
start before you push, and it carries the field of view the desktop view opens with.

| View | What it takes from the camera |
|---|---|
| **Headset** | where it stands and which way it looks. You arrive on the floor under it (the first walkable surface below, so a camera at eye height stands you where its feet would be), facing its view direction, through a short fade-in. Its height, tilt and field of view are the headset's own: the floor has to stay where your feet are. With locomotion off, it is where you stay |
| **Desktop** | all of it. The page opens looking through it with its *horizontal* field of view (the one Maya's film-gate fill and Blender's sensor fit both hold for a landscape frame), orbiting about what it looks at. **View ▸ Frame model** (`f`) still frames the whole model |

- **The push ships it whatever the scope.** The page reads it, so a selection that left it out would
  start every view on the whole model with nothing to say why -- the reason the data-export carrier
  ships too. Cameras are otherwise kept out of a hand-off (a receiving DCC has its own); the preview
  is the one receiver that reads one, so any other camera in the pushed set rides along and the page
  ignores it.
- **The name** is `PreviewDeliverer.user_pos` -- `"user_pos"` by default, `None` for no start --
  applied to the server with every publish, so the node a bridge ships and the node the page looks
  for cannot differ: `mtk.WebXrPreview.deliverer.user_pos = "shot_start"`. The server's own
  `user_pos` is live: a new name reaches the next session without a publish, and leaves a session
  under way (and the desktop view) where it is.
- **A Maya namespace is looked through**: a referenced set's `set:user_pos` answers when no node is
  named `user_pos` exactly.
- **A tie is never guessed**: two nodes that answer the name alike -- two `user_pos`, as in the
  parts of one scene that each ship the start camera, or `a:user_pos` and `b:user_pos` with none
  named exactly -- start no view, and the warning line names them.
- **A camera the conversion moved still starts the view.** The FBX-to-GLB conversion moves a
  camera whose node holds a child or a rotation key onto a child named `<node>_camera` (numbered
  past a name the file already has), turned to glTF's axes; the start is the node's own camera --
  itself, or that child -- never any other camera below it.
- **Keep it visible in Blender.** Blender's export ships only what it can select, so a hidden start
  camera (or one in an excluded collection) is left out with the export's own "cannot be selected
  and will be DROPPED" warning, and the views start on the whole model. Maya ships a hidden one.
- **A push with materials off** (`INCLUDE_MATERIALS=False`) still finds it: the strip copies only
  what holds a material, so the camera ships as itself rather than as a renamed copy.
- **A locator or an Empty** with the name places the headset too, and only the headset -- a marker
  on the floor is no place to put an eye, so the desktop view frames the model as usual. It faces
  the way a camera with the same rotation would look, or, for one that would look straight down, the
  way the top of that view points: an unturned Blender Empty (whose -Z points down) faces its +Y,
  Blender's forward.
- **Verified through the real push** in fresh Maya 2025 and Blender 5.1 sessions: an *unselected*
  camera under an offset, turned parent (namespaced, in Maya) arrives where it stood, looking its
  way, with its field of view -- Maya's vertical and Blender's horizontal to 0.01 degrees. The clip
  planes are not used: the view has its own, which fit the model.

Export defaults (`PreviewBridge.params_defaults`): materials on, **textures embedded** (the browser
can only fetch what the server hosts, so a path-referencing FBX previews with every map missing),
animation off (the scene's render effects still play, see below), and **triangulation off** —
Maya's FBX exporter refuses triangulation combined with smoothing groups, and the converter
triangulates on the way to glTF anyway.

## Sharing a link

**Turn sharing on, send the link, keep pushing.** The person who built the scene serves it; anyone
with the link opens it in a browser -- desktop, phone, or a standalone headset's browser, which
gets its VR button because the link is HTTPS. The share is **view-only** and **live**: every push
reaches every guest on their next poll, and nothing a guest does writes to this machine. Each
guest downloads the GLB and renders it on their own device; this machine serves files and renders
nothing for anyone. Guests need no install -- only the builder does (a tunnel client).

```python
info = preview.share()               # {"url": the link to send, "guests": 0, ...}
preview.share(provider="tailscale_funnel")
preview.share(private=True)          # a fresh random link, good for this share only
preview.ping_share()                 # {"ok", "ms", "route", "verified", "error", ...}: can a guest reach it?
preview.share_url                    # None once the share ends -- or once its tunnel dies
preview.unshare()                    # the owner's page and server are untouched
```

In the WebXR Preview panel the **Sharing** row is the switch: **Off**, **Auto** or a provider.
Picking one brings the link up at once, copies it, and checks it answers (below); it then stays up
across pushes, and every push
logs it -- the same link each time, since a guest's page picks each push up by itself and a new link
per push would strand everyone holding the last one. A share that dropped is brought back by the
next push; one that cannot come up is logged there rather than put in a dialog. **Off** takes it
down. A provider that needs a one-time step first (Tailscale, until the tailnet enables Funnel) is
offered -- **Open Page** -- and the share waits for it in the background, the panel free meanwhile:
once the step is taken the link comes up by itself, and the footer says what it waits on until then.
The row's option box carries **Share Now** (also the retry after a failed share), **Copy Link**
(which brings the link up when the row is on and it is not), **Test Link** (the check again),
**Copy Scene Link** (the scene as data, for someone's agent --
[below](#reading-the-scene-as-data)), **Stop Sharing** and **Remember Sharing** -- the row starts
**Off** each session unless that keeps it, and a kept row brings the link up with the first push,
never when the panel opens (the footer says it *shares with the first push*) -- and the footer
shows the link and how many guest tabs have it open right now (`guest_count`: polled within the
viewer timeout), re-read every two seconds while the panel shows. A link the check below finds
closed to guests is said in **red** (log and footer) and checked again every 15 s for fifteen minutes,
quietly, until it opens -- said in green -- or the wait runs out, said in red again.
**Scenes:** the **+** beside Source Files adds another scene -- its own files, page and server
(`FilePreviewBridge` with a `PreviewDeliverer` of its own) and, while the row is on, its own link
(see *Several shares at once* below). Push publishes every scene; the other rows apply to them all;
an added scene not pushed yet shares with its first push, and its **-** stops its server and link. Every address the panel logs --
the link, the page a step takes, where to install a missing client -- is a link in the log.
Without **Remember Sharing** the row starts **Off** each session: a link is a door to this machine,
and a session opens it only when asked -- a row left on yesterday would otherwise share today's
first push unprompted.

**Is it up? (`ping_share`).** A provider can report a link before a guest can open it: a quick
tunnel's new name not yet in every resolver, a Funnel name not yet in public DNS (below), a client
that dropped as it came up, a provider's error page answering in its place. So every new link is
**checked**, off the UI thread, and the log says so -- *Link checked: a guest can reach it (412 ms)*,
or why not. The check asks the tunnel's own link for the guest manifest, end to end (public DNS, the
provider's TLS, the tunnel, the guest listener), and passes only when it is THIS share at this
server's version that answers -- a 200 from anything else does not pass.

It takes a **guest's route, not this machine's** (`route: "public"`): a public link's name is
resolved by public DNS (`NetUtils.public_addresses`) and that address is asked, the name still the
one TLS and `Host` carry. This machine's resolver can answer otherwise -- Tailscale's MagicDNS gives
a tailnet member the `100.x` address of a `ts.net` name, so a request through it never meets the
public ingress a guest uses, and proved nothing. A name public DNS lacks fails the check (no
stranger can find it); a tailnet-only link, or no public resolver to ask, goes through this machine
(`route: "local"`). The certificate is checked with the trust a browser has
(`NetUtils.tls_context`: the OS stores without their expired entries, plus `certifi` when it is
installed). `ssl.create_default_context()` failed every Let's Encrypt site on a Windows machine
whose store kept an expired cross-signed *ISRG Root X2* (measured 2026-10-15: *certificate has
expired*, while browsers opened the link); a certificate this machine still cannot verify is asked
again unverified, and the share answering then passes with `verified: False` -- the provider's
certificate is a browser's to judge. It sends no page id, so it never counts as a guest; it asks the
tunnel, never an alias (a page on another server); and a miss is asked again (three tries, two
seconds apart) before it is reported, since a brand-new name is usually seconds from answering.

**A link per share (Private Link).** `share(private=True)` -- the panel's **Private Link** row --
adds a fresh random path segment to the link (`https://<name>/<16 characters>/`, 96 bits) and the
guest listener answers nothing outside it: a 404, the same as a name that does not exist, so a
probe learns nothing; the bare segment is redirected inside it, or the page's relative URLs would
resolve one level up. The segment is compared in constant time. A link is then good for ONE share:
the next has another, and the last one opens nothing -- which is what makes Tailscale's link, your
machine's name for good, disposable (a cloudflared link is random per share already). A private
share keeps no alias (below): a redirect that never changes would be a lasting door to every
private link. Flipping the row while shared re-shares at once, with a new link.

### How it works

```
  owner's tab ──► 127.0.0.1:8118  ─┐  the owner listener: every route, as always
                                   ├─ one serve root, one manifest, one version
  guest ──HTTPS──► tunnel ──► 127.0.0.1:<ephemeral>  the GUEST listener: read-only
```

**A second door, and the role is the socket's.** `PreviewServer.share()` opens a second listener
on loopback (`start_guest`) and fronts *that one* with a `ShareTunnel`. Who may write is decided by
which listener a request arrived on -- never by a header or a token a client could claim -- so the
owner's loop is untouched: its tab, its settings saves, its recordings and stills work exactly as
before. The guest listener:

- **reads an allow-list** -- the page and the kernel modules it imports, its manifest, and exactly
  the files that manifest names (the asset, the active scripts with the modules beside them), plus
  `scene.json`: that same asset's JSON, read for the guest (see
  [Reading the scene as data](#reading-the-scene-as-data)). A scene push's stills and recordings land in the serve root too, a
  publish passes through a `.part` file, and a folder (`scripts/`, `features/`, `kernel/`) would
  list itself; none of it is the share.
  It never lists a folder -- not even `/` on a root that holds no page.
- **refuses every write** (`/settings`, `/snapshot`, `/playblast/*`: 403), and takes no body past
  4 KiB on any route (413, never buffered): its one write, the close beacon, carries none, and a still's
  64 MB is the owner's. Its manifest says `"guest": true`, and the page hides
  what it cannot do: the owner-only scripts (`PreviewServer.OWNER_SCRIPTS`: `playblast`, `snapshot`)
  are not even served, and the Normals **Save** is hidden. `xrRuntime` is left out -- it describes
  the builder's machine, not the guest's.
- **counts guests per tab** (`guest_count`, from the `?id=` each page polls with), never toward
  `has_viewer` -- a guest watching must not stop the next push from reopening the owner's closed tab.
  A tab's close beacon retires that tab only, and a poll that crosses its own beacon (each request
  has its own thread) is ignored for `CLOSED_LINGER` seconds rather than reviving it for 90.
- **answers only the names admitted**: loopback, plus the tunnel's public name, admitted *before* the
  link is announced. The owner listener never admits a public name, so even a misconfigured tunnel
  pointed at it gets 403 for every route.

**The tunnel is generic.** `pythontk.ShareTunnel` exposes any loopback port at an HTTPS link through a
tunnel CLI and knows nothing about the preview. Its providers are a registry of plain values
(`ShareTunnel.PROVIDERS`: arguments, the pattern the link is printed in, what "ready" looks like,
where to install) -- a provider is an entry, not a branch:

| Provider | Link | Trade-off |
|---|---|---|
| `cloudflared` (default when installed) | random `https://<words>.trycloudflare.com` per share | no account; fast; TLS ends at Cloudflare's edge, which sees the traffic. Any number of shares at once. The panel offers the download (one executable, `AppInstaller`'s `binary` type) |
| `tailscale_funnel` | stable `https://<machine>.<tailnet>.ts.net` | bookmark once; TLS ends on this machine; relayed, so large pushes load slower; Funnel must be enabled for the tailnet. Three shares at once per machine (below). **Each share's name reaches public DNS minutes after it starts -- 5.5 on one run, not within 8 or 25 on two others (ts.net's authoritative servers said NXDOMAIN) -- and leaves within a minute of it ending** (measured 2026-10-15, 1.102.2): no stranger can open a new link before then; cloudflared's answers in seconds |
| `tailscale_serve` | the same name, tailnet only | nothing public; a headset needs the Tailscale app |

**Several shares at once.** Each preview server has its own ports (the owner listener falls back
from 8118 to an ephemeral port; the guest listener is always ephemeral), so two DCCs -- or two
servers in one -- can each share. A quick tunnel is its own process and link, so cloudflared has no
limit. Tailscale serves on the machine's one name, which holds **one share per HTTPS port**: a second
foreground share on 443 is refused at once (`listener already exists for port 443`, exit 1 --
measured on 1.102.2, also against a `tailscale serve --bg` of your own). A share therefore walks the
provider's `https_ports` -- 443, 8443, 10000, the three Funnel accepts -- and takes the first free
one, so the second share's link is `https://<machine>.<tailnet>.ts.net:8443` and the third's
`:10000`. Tailscale forwards the Host a guest sent, port included, which is the spelling the share
admits. A fourth fails naming the limit and the way past it (stop one, or share through cloudflared).
Only that refusal moves a share; any other failure fails it as before. The first share on a machine
keeps the bare name, so a bookmark of it stays right -- but which share gets it is first come, first
served.

`provider=None` takes `PYTHONTK_SHARE_PROVIDER`, else the first installed of `ShareTunnel.PREFERENCE`
(public providers only) -- what the machine has, rather than a download it did not ask for. A
provider that stops on a one-time step in a browser -- Tailscale, until the tailnet enables Funnel
-- prints the page that takes it and waits, carrying on by itself once someone does. `share(on_step=)`
hands that page to the caller as a `ShareTunnel.StepRequired` (`url`, `label`) and keeps waiting --
up to ten minutes, the step being a person's; with no `on_step`, or once the wait runs out, the
share raises that `StepRequired` instead. Tailscale's step needs two things on
the tailnet -- HTTPS certificates, and the `funnel` node attribute in its policy -- and the client
waits until the machine holds both (`tailscale status --json`: `https` and `funnel` in
`Self.CapMap`). A start returns only once guests can actually reach the link: after the
provider's own ready line, and -- for a quick tunnel, whose name is new every time -- after a public
resolver answers it (measured: NXDOMAIN for 6-18 s after the tunnel registers). The resolver is asked
directly (`NetUtils.resolves_publicly`), never through this machine's DNS, because a lookup made too
early caches the miss for minutes -- on the builder's machine and, worse, on a guest's.

**Lifetime.** The client runs through `AppLauncher.spawn`, which on Windows puts it in a kill-on-close
Job Object: it dies with the DCC however the DCC ends, a crash included. An orphaned tunnel would keep
a public link pointed at a port that whatever binds it next would be published through. `stop()`
ends any share first, and `unshare()` / `stop()` landing while a share still waits on its provider
end that one too, without waiting on it (`ShareTunnel.cancel()`): the waiting start stops its client
at its next check and raises, and one whose link was already in stops its tunnel. Off Windows a
crash can still orphan the client; a normal exit is covered by `atexit`.

### A link that never changes (the alias)

A quick tunnel's link changes every share, and typing forty characters into a headset is where
sharing dies in practice. Point two environment variables at a page your own web server serves:

```
PYTHONTK_PREVIEW_ALIAS      = me@myserver:/srv/www/vr/index.html   (or a local/UNC path)
PYTHONTK_PREVIEW_ALIAS_URL  = https://example.com/vr
```

Every share rewrites that page to redirect to the live link (over the system `scp`, batch mode --
a missing key fails rather than prompting), and every stop rewrites it to "nothing is being shared",
which reloads itself -- so a guest who bookmarked `https://example.com/vr` in the headset once opens
it, waits, and lands on the next share by itself. The alias address is what `share()` hands out,
but only while its last update landed; a stale alias is never what gets sent (`alias_error` says why).

### First-time setup, and what a failed share says

Each of these fails the share at once with the next step, rather than waiting out a timeout:

- **Tailscale Serve/Funnel not enabled for the tailnet** -- the CLI prints an enable link and waits on
  it; the share fails naming that link. Enabling it is a tailnet admin change.
- **An outbound firewall that denies by default** -- the client dies with WinError 10013; the share
  says the firewall blocked it and names the executable to allow.
- **The CLI is missing** -- the message names the install; the panel offers cloudflared's download
  (`ShareTunnel.settle`, the same shape as the KTX2 encoder's).

- **Every Tailscale port already serving** -- three shares are up on this machine (or a serve of your
  own holds a port); the share says so and names cloudflared, which has no such limit.

What a share does not change: the link **is** the deliverable -- a guest can save the GLB (Export ▸
GLB), so stop sharing when the review is over. The Cloudflare quick tunnel's name is unguessable but
not secret once sent; the Funnel name is stable and guessable unless the share is private. There is
no guest authentication; a share is for people you send the link to.

### Reading the scene as data

**`/scene.json` says how the scene is built and lit, for a reader that cannot run the page.** The
case it exists for: a developer whose engine renders the same asset differently points their agent
(or their own tooling) at it and compares, rather than reverse-engineering a 4,000-line page. The
panel's **Copy Scene Link** (on the Sharing row's option box) copies the share's
(`share_info()["scene_url"]` -- always on the tunnel, since an alias is one redirect page, not a
site); unshared, it copies this machine's (`PreviewServer.scene_url`), for a reader on it. The
page's head names it too (`<link rel="alternate" type="application/json">`), for a reader handed
only the page.

Nothing in it is a re-description. It is two sources that are already the truth:

- **the published GLB's own JSON chunk, verbatim** -- materials, textures, samplers, extensions,
  extras (the note, `lightmaps` ...), nodes, meshes -- but for a base64 `data:` URI in
  `buffers` / `images`, cut to its media type and size (bytes, not structure: one embedded texture
  would be megabytes in a single item);
- **the lighting recipe** the viewer renders it with (`rendering`): the asset's own `rendering`
  record, found where the viewer's `renderingOf` looks (`HandoffRecord.glb_rendering`: the record in
  its current version, else the note of a file written before the lighting became a record,
  `HandoffRecord.RELEASED_LIGHTING`) -- or, for an asset that publishes none, `HandoffRecord.RENDERING_POLICY`, the viewer's own fallback. `renderingSource` says which
  (`"asset"` / `"viewer default"`), and `viewer.three` names the three.js release the served page
  imports. The recipe is where most "renders differently" answers are: a lightmapped material takes
  no environment diffuse and no key light, only reflections normalized by its bake -- an engine that
  adds its usual ambient on top washes every baked surface out.

**Sized for a reader with a context window.** A production GLB's JSON is megabytes (measured: 3.5 MB,
two thirds accessors and buffer views), while what decides how it *looks* is tens of kilobytes. So
the overview inlines the smallest top-level sections up to `PreviewServer.SCENE_INLINE_BYTES`
(128 KiB) and indexes **every** section (`sections`: item count, bytes, inlined or not, and a `url`);
a section is then read a page at a time within the same budget:

```
GET /scene.json                              overview: about, rendering, viewer, gltf (inlined), sections
GET /scene.json?section=nodes                {"section", "total", "start", "items", "next"}
GET /scene.json?section=nodes&start=1880     ... follow "next" until it is null
GET /scene.json?section=asset                a section that is not a list: {"section", "value"}
```

Measured on that production GLB: a 71 KB overview (materials, extras, textures and the recipe
inline), and its 2,202 nodes in five pages. Every answer carries `schema`
(`pythontk.preview.scene/1`), `asset` and `version`, so a reader paging across a push can tell. The
JSON is read per request rather than held (parsed, a production GLB's JSON is tens of megabytes of
Python objects, in a server that lives as long as the DCC). Before a publish, or for an asset that
is not a GLB, a `note` says why there is nothing more; an unknown section is a 404 and a bad
`start` a 400. A guest reads it as it reads the asset -- it is that asset's JSON, read for them --
and reading it counts as no tab.

What it does not carry: what the page *measured* on the device rendering it (the Inspect panel's
frame times, GPU memory, the materials it actually treated as baked). That stays on the page --
**Copy Report** in Inspect.

## Extending it

Two seams, and the rule for choosing is where the work happens: **in the deliverable** (the shared
GLB build) or **in the page** (a script). Neither is an edit to a DCC bridge: the build is one chain
both producers run, and the scripts are a registry the page imports from.

### The build — work on the deliverable

The GLB's content is made by `GlbPipeline.build`, which is the same call `TaskManager.create_glb`
makes in both Scene Exporters. A step that belongs in the deliverable -- a channel repair, a Draco
encode, a per-slot resolution ceiling -- goes into that chain (`MeshConvert.fbx_to_glb`'s edit
session for anything that reads the JSON chunk, the pipeline's stages for anything that rewrites the
container), and the preview shows it on the next push because it never had a chain of its own. The
rule of thumb: if a fix would need to be made twice, it is in the wrong place.

A build can also be shown something the scene does not carry. `push(data_export={...})` overlays
the GLB's in-band channels for that push only (`MeshConvert.overlay_data_export`, applied ahead of
every pass that reads one; `None` clears a channel), so the passes build as if the FBX had carried
it and nothing upstream -- scene or exported file -- is written. `MeshConvert.effect_preview_channels`
states one render effect that way: the Render Effects option boxes' **Preview in WebXR** button
pushes the selection with the fade or pulse at the box's settings -- keys planned by `RampKeys`, the
same plan the key tools write -- with the objects' own tracks replaced and the take list and shot
record cleared, so the effect plays alone on one clip over its own extent. The push's result lists
the channels the overlay replaced under `data_export` (`[]` when none landed -- a finished-GLB
source, or a bridge that predates the knob and swept it into the export bag), and the panel reads
that before telling anyone the page shows the effect.

A push with animation off (the default) plays the scene's own effects too: they are the
`render_effects` record's curves, per take and in seconds, and such an FBX carries the record as an
animated one does. It has no take, so the build makes each clip the record's curves name, held to
its window: the file's one clip, or, in a scene with shots, one per shot, so the page offers the
shots, their sequence and their descriptions as it does for an animated push.

The three stages have three failure policies, and they are the exporters' policies: the downsize is
a speed win the texture ceiling re-applies anyway, so its failure is a warning; a failed conversion
or texture pass raises and the push reports it, rather than publishing a GLB that quietly skipped
the 94.7 MB -> ~15 MB pass.

### Scripts — work in the page

The viewer page is the stable path. It gains behavior when the server *activates* an ES module,
which the page imports and calls once with its own API object (the runtime's layout, and what of
it is published, are under *The runtime's anatomy* below):

```python
bridge.push(scripts=["turntable", "inspect"])            # this push only
bridge.push()                                            # leaves whatever is active alone
bridge.push(scripts=[])                                  # clears them
bridge.push(scripts={"mine": "C:/tools/overlay.js"})     # your own module, nothing vendored
```

The mapping form is the one to reach for from a DCC: a bridge creates its server lazily on the
first delivery, so there is no `PreviewServer` to call `add_script()` on until a push has happened.
`add_script` / `remove_script` / `set_scripts` are for code that owns a server directly (a test, a
tool serving a GLB it produced itself), and what they register persists across pushes.

`scripts=None` (the default) deliberately means *leave the server's set alone* rather than *use the
default* — the server outlives every push, so a script registered once must not be dropped by the
next push that simply says nothing about scripts. An explicit `[]` is still an instruction.

A module's default export receives the viewer API -- `apiVersion` (see below), `THREE`, `scene`, `renderer`, `camera`,
`controls`, `pivot`, `model` (with several parts, the root they hang under), `parts` (`[{name,
model, gltf}]`, the published files in order -- see *Previewing the parts of one scene*), `bounds`,
`policy`, `specs` (the load's measurement -- see *What the
page tells you*), `guest` (true on a view-only share, where every
write is refused -- see *Sharing a link*), `setStatus`, `menu(category, {title})` (the menubar's
menu for a category -- `'View'`, `'Environment'`, `'Inspect'`, `'Export'`, `'Rig'` or one of the
script's own -- made on first ask with its bar button, shared by every script that names it.
`add(kind, spec)` files an item: `'action'` (`run()`; a label ending in `…` asks first) or
`'toggle'` (`{value, onChange(on)}`), each with `{label, title, key, group, order, when(),
enabled()}` -- `key` a single-key shortcut, owned once across the page; `group` the items a
separator sets apart; `order` the place; `when()` whether the item applies to what is on screen,
asked as the menu opens and after every load (a bar button shows only while something under it
applies); `enabled()` whether it can act now. It returns `{element, kind, label, value, hidden,
disabled, remove()}`, `label` and `value` settable -- `value` without calling `onChange`. The
menu's `setBadge(text, owner)` marks the bar button while a job runs -- each owner (the script's
name) sets and clears its own, and the button shows the newest one standing -- and `refresh()`
re-asks `when` after something it reads changed that a load did not. A script's controls go here,
not on the bar), `window(category, {title, label, key})` (a persistent panel, opened from an item
in the category's menu -- `label`, `'<category> panel'` by default, checked while open -- for what
has to stay up: `section(title)` adds a block the script owns, with `setRows`, `addButton`,
`addSlider`, `addToggle(label, {value, title}, onChange)` and `remove`; `show`, `toggle`, `shown`,
`onShow(fn)`, `item` and the menu's `setBadge`), `addButton(label, onClick)` (a bar button of its
own, for the rare action that cannot wait
a click), `addPanel(title)` (a free panel of label/value rows in the page's chrome, stacked
top-right after the windows -- `setRows`, `show`, an `addButton` of its own, `addToggle`, and
`addSlider(label, {min, max, step, value, format}, onInput)` for a labeled slider under the rows,
whose `value` a script can set without firing `onInput`; hidden until shown, written as text),
`environment` (what lights the model: `probe` -- the bake's reflection probe on screen or null,
`{on, width, height, bytes, bufferView, position, box, copies, decodeMs, prefilterMs}` -- `setProbe(on)`,
the Environment menu's switch, and `maps`, the environment maps held in GPU memory, its
highlight copies among them),
`lighting` (the bake on screen, swapped without a reload: `relight({maps, images, probe, highlights})`
puts half-float lightmaps -- `maps` names each lightmap's image by the record's file name for it
(a material's name still answers) -- and a probe in place of the file's, with `highlights` its
copies: complete ones for the nodes each names (`objects`), or layers added to the probe for the
materials each names (see *Highlights: the bake's lights, drawn into the probe*); `restore()` brings the file's back, and
`renderLinear({camera, width, height})` reads a view as linear light before the tone map; the
`look_capture` feature and `ptk.LookCapture` drive it to hold a lighting prediction to what the
viewer actually shows),
`addHeadsetCard({name, width, height, metres, radius, over})` (a card of text in the headset,
where the page's chrome is not drawn -- a canvas in its colors on a plane in the headset's layer,
hidden until shown, `over` the model when asked; `draw(paint)` repaints it and hands
`paint(context, width, height)` the canvas, `place(head, look, {ahead, aside, below, ease},
delta)` stands it in front of a head and eases it after one, and `mesh` shows, hides and fades
it -- the page's controls card and `inspect`'s ride it),
`formatBytes(bytes)` (a size as the status line quotes one) and `materialsOf(node)` (a node's
materials as a list, whether it carries one, an array or none),
`nodeResolver(gltf, model)` (a glTF node index -- what a manifest in the file's extras binds by --
to the object the loader made of it, through the loader's own association table, never by a name a
production assembly repeats), `nodeName(gltf, index)` (that node's name as the file spells it, or
`node <index>`, for what a script reports), `grab` (see *Grabbing* below),
`showDialog({title, fields, confirm})`, and `on(event, fn)` for `'load'` / `'frame'` /
`'rendered'` / `'key'` -- `'load'` names the primary part's `gltf` and every part (`parts`), and
`'rendered'` fires after each frame is drawn, with the page's CPU time
for it (`cpuMs`) and the part spent inside `renderer.render` (`renderMs`).
A script that writes a file through the server gets the page's half of that too:
`captureSize(maxEdge)` — the size to capture at and the pixel ratio to *render* at for it, clamped
to what the GPU allocates, the one sizing rule a playblast and a still share — `refusal(response)`,
the server's own reason for a refused request, for the status line, and `download(url, name)`, which
saves a served file -- under *name*, or the served one -- rather than navigating the page to it. Hand `download` a path **relative to the
page** (or a route that answers `Content-Disposition: attachment`): a browser honors `download`
only on the page's own origin, and the page is as validly open at `localhost` as at the
`127.0.0.1` the server's `url` spells — an absolute link navigates a `localhost` tab to the file.
`showDialog` is the page's one modal — a script asks for options through it rather than through
`window.confirm` for the reason it adds buttons through `addButton` rather than `createElement`:
one look, one place. Its `fields` are `{key, label, type, value, title}` — `'check'` by default,
`'choice'` for a picker over `choices: [{value, label, title}]`, `'note'` for a read-only line —
and it resolves to `{key: answer}` on confirm (`checked` for a check, the chosen `value` for a
choice) and to **null** on cancel, so a caller branches on the answer rather than on a flag inside
it. While it is up the page behind it is inert: no shortcut fires, and focus cannot leave the
prompt. The transport is on it too: `mixer`, `playClip(name)`, `playing` / `setPlaying(state)`,
`poseAt(seconds)`,
`shotAt(seconds)`, `descriptionAt()` — the shot record's own note for whatever the model is posed
at — and `clip`, the selection as
`{name, duration, fps, sequence}`: `duration` in seconds, glTF's unit, and `fps` the scene's frame
rate as the file's `animation` record states it -- 0 for a file that states none (an older or a
foreign GLB), where the page guesses none (a rate read off a clip's key spacing is wrong wherever key
reduction left a gap) and a script that steps frames brings its own, as the playblast then asks for.
No frame numbers: a shot is named, and need not start at any frame. `setRendering(on)`
stops (`false`) or restarts the frame loop: a page driven headless sleeps between its requests,
because an idle viewer still draws every frame -- in software GL, several cores -- and explicit
renders (`lighting.renderLinear`, `renderer.render`) work while it sleeps. A script that throws is
logged and contained —
an optional module must never make a good preview *look* broken, because the one place this is read
is a headset where the console is not visible.

Six ship in the box: **`turntable`** (hands-free rotation on the desktop, on the pivot so it
survives a push; it holds still in a headset; View ▸ Turntable, `t`),
**`inspect`** (the profiler: frame time against the display's budget, CPU and GPU time, draw calls,
estimated GPU memory, the file's composition and the load's phases -- the numbers a GLB's size does
not tell you; see *Inspect -- what the preview costs*) and **`shadow_rig`** (the runtime half of the DCC shadow
rigs: reads the `shadows` record the file carries as the DCC published it -- `data_export.shadows`,
each map it names riding as the bufferView named by its file, both written by
`MeshConvert.apply_glb_shadows` during the conversion -- resolves each plane, its source and its
contact by name, by the rule the `lightmaps` record is resolved by (`kernel/resolve.js`), gives
every plane one `ShaderMaterial` — the silhouette where the rig draws it, else the horizon march,
else the silhouette as its fallback, in one program — batches the silhouette planes that share an
atlas into an `InstancedMesh`, and every frame re-places each following plane from its source and
contact nodes and fades every plane, with ports of `ShadowProjection.model` and
`ShadowProjection.fade` (its source ramp the plane's own `source_ramp`; a plane whose source or
contact is not in the file draws at its `intensity`, unplaced, and says so once in the console);
a horizon map is data, decoded off its own bytes and sampled with no mipmaps, clamped; a
silhouette is color -- the atlas, else the plane's material's own map, else the plane's own
image -- sRGB, sampled as glTF's default sampler (repeat); the contract is
`mayatk/docs/shadow_rig_morphing.md`),
**`articulated_rig`** (the runtime half of the DCC articulated rigs: reads the `articulation`
record the GLB carries as it stands in `data_export.articulation` (`MeshConvert.apply_glb_articulation`;
glTF's frame: meters, so no unit is measured), resolves each rig's joints by name over every node
as one assignment and each grabbed part by name under its joint's node (`kernel/resolve.js`, the
rule every record's reader shares: exactly, else the name after the last `:`; a joint two nodes
answer leaves its rig unposed, said in the console), builds each rig's `ArticulationModel` -- a
port of pythontk's, anchors included, pinned by its golden cases, `Conformance.cases("articulation")` --
and poses every part from its parent JOINT's pose: a node nested under its parent joint's takes
its local as it stands, any other (a flat model, every part under the root) is placed where that
joint's pose puts it, each root's chain in the space its root hangs in; it registers every grabbed
part with `viewer.grab`, and shows each rig's section of the Rig window, Rig ▸ Pose rigs; see
*Grabbing* below and `mayatk/docs/articulated_rig.md`), and
**`snapshot`** (**Export ▸ Image…**: the current view saved as a PNG — see
*Exporting a still* below). `turntable`, `inspect` and `snapshot` are checkboxes on the WebXR Preview option box,
which passes an explicit list every push: the panel
is authoritative, so a script registered on the server by other code is cleared by the next push
from there. **`playblast`** records the clip the transport is on to a movie file (see *Recording a clip*
below). `shadow_rig`, `articulated_rig` and `playblast` are **on by themselves**:
`PreviewServer.AUTO_SCRIPTS` maps each to the extras key it reads -- the record's own key
(`SceneRecords.SHADOWS.key` ...), never spelled there -- and `publish()` activates it —
appended to whatever the push named — for any GLB carrying that record (`shadows`,
`articulation` and `animation` respectively; the JSON chunk is probed, never the geometry).
Opt out by removing the registry entry or with `remove_script(name)` after the
push. A script the push activates is registered before the model it came with loads: the
activation reaches the manifest no later than the asset, and the page holds a load until every
script the manifest names has registered -- including one an earlier poll is still importing -- so
even a deliverable that parses before a 40 KB module arrives is seen by it.

### The runtime's anatomy

The page is plain ES modules, served as they are written (no build step) and laid out the way the
code standard's holon is (`m3trik/docs/CODE_STANDARD.md` section 0):

| Part | Here |
|:---|:---|
| Charter | the composition root's header (`kernel/main.js`) and this document |
| Surface (published) | the `viewer` object a script is handed (`kernel/api.js`) -- its menus (`menu`, `window`) among it -- its events (`'load'`, `'frame'`, `'rendered'`, `'key'`), and the manifest keys of `kernel/records.js` |
| Model | host-free modules on plain arrays, no three.js: each feature's `model.js` (`ArticulationModel`, the shadow model) and the shared vector and quaternion math (`kernel/math.js`) |
| Adapters | three.js-bound modules: the kernel, and each feature's entry module |
| Parts and kernel | `kernel/` is the viewer, one part per module (the stage, the model, lightmaps and the reflection probe, specs, animation and the indicator lights' glow, the headset's rig, surfaces, grab, start and locomotion, the session, the menubar and the windows its items open, the Environment menu, the parts, the clip captions and the sounds, the API, the load, the poll, the controls); `features/<name>` are the plug-ins -- a file, or a folder once a feature has a model of its own |
| Seams | features activated through the manifest (`PreviewServer.SCRIPTS`, `add_script`); the kernel's events |
| Contracts | `kernel/records.js`, generated by `m3trik/scripts/sync_scene_records.py` from `ptk.SceneRecords`: every record a GLB carries on its `data_export` node -- each as it stands, a "block" in the page's word (its key, the record's, and the version the page reads) -- and the JSDoc typedefs of each declared record shape (`ArticulationRecord` ...) |
| Proof | `m3trik/scripts/check_js_types.py` (`tsc --checkJs` over `jsconfig.json` at the repo root), `check_layers.py` (features over the kernel, peers of each other, by their imports), the Playwright suites, and the golden cases every model port is held to (`ptk.Conformance`) |

**Served as laid out.** The server copies the page as `index.html`, the kernel to `kernel/`, and
each active packaged feature to its own path -- `features/turntable.js`, or
`features/shadow_rig/` with the model beside its adapter -- so a module's relative imports resolve
in the page as they do on disk. A caller's own module (`add_script(name, path)`) is served at
`scripts/<name>.js` and may import the kernel's pure modules by their served path
(`../kernel/math.js`, `../kernel/records.js`), or a feature's model while that feature is active
(`../features/articulated_rig/model.js`): a feature's folder is served only while it is active, so
a script importing one needs that feature activated beside it. A managed root is swept of whatever
is no longer active; the manifest's page fingerprint covers the kernel, so an edit to any module of
it reloads an open tab.

**The API is published and versioned.** A feature inside this package is internal; the `viewer`
object, its events and the manifest keys are what outside scripts and an app that vendors one
depend on. `viewer.apiVersion` (`API_VERSION` in `kernel/api.js`, 1) is what a script checks it is
written against: a member renamed or removed bumps it, and the old name keeps working, with a
warning, for one window first -- the same rule `ptk.Deprecation` applies in Python.

**Typed with JSDoc, checked by tsc.** The type toolbox, in this runtime's spelling:

| Need | JavaScript |
|:---|:---|
| value object | an `@typedef` plus `Object.freeze` |
| vocabulary | a string-union `@typedef`, or a frozen object |
| JSON payload shape | an `@typedef` generated from the declaration (`kernel/records.js`) |
| structural contract | an `@typedef` of the kernel API (`PanelRow`, the `viewer` members) |
| distinct ids | a branded number type |
| variants | a discriminated union on a `kind` field |
| identity in saved data | a manifest key (`records.js`) |

three.js reaches the page from a CDN, so the check declares its names `any` (`typings/` beside the
`jsconfig.json`): what it holds is the runtime's own modules and the contracts between them.

### Grabbing — testing an interactive rig

The page has one hand on the model, and any script can hand it something to hold:
`viewer.grab.register(object, {begin, move, end})` makes an object -- and every mesh under it -- a
thing a hand takes hold of, and returns the unregister. The page delivers every way of holding one
as the same three calls on plain values, so a script is written once:

| Call | Carries |
|:---|:---|
| `begin({source, point, pose})` | the world point taken hold of, and the world pose (`{position, quaternion}`) of what took it; return `false` to refuse |
| `move({source, point, rotation})` | where that point should now be, and the holder's turn since `begin` (a world quaternion), or `null` from a mouse |
| `end({source})` | the hold is over |

`source` is `'mouse'`, `'left'` or `'right'`. **On the desktop** a press on a registered object is
taken AHEAD of the orbit controls (the page listens on the window in the capture phase and stops the
event, so the camera never moves), the drag carries the point across the camera-facing plane through
it, and the wheel pushes the plane away or pulls it closer; the cursor turns to a hand over anything
grabbable. **In a headset** a controller's grip or trigger -- or a tracked hand's pinch -- takes
whatever the hand is inside of or within 10 cm of (held where the hand is), else whatever its ray
points at within 20 m; the held point then rides the controller. The page moves nothing itself: what
a hold does is the handler's, and since a playing clip poses the model before the scripts' `'frame'`
hooks run, a script that poses nodes re-applies its pose there.

Tests drive the same path on synthetic input: `grab.press(source, origin, direction, pose)`,
`grab.drag(source, point, rotation)`, `grab.release(source)` and `grab.step(input)` (the headset's
`{grips, aims, squeeze}` as `readHeadsetInput` returns it) -- `pick(origin, direction, far)` asks what
a ray would take, and `holding` lists who holds what. `test_articulated_rig_web.py` pins the mouse
drag (the rig moves, the camera does not) and its wheel depth, a grip carrying a part, a grab
against the Python solve -- on a nested rig, an anchored one, a flat model and a rig whose roots
hang under different nodes -- the panel's sliders and buttons, and a posed rig held over its
playing clip.

The `articulated_rig` panel is the rig's test bench: a slider per channel (bounded by its limits;
a slide in centimeters off the record's meters), the joints' values, **Reset** to rest, **Return
to animation**, and **Joint axes**. A grabbed or slid rig holds its pose while the clip plays on,
until **Return to animation** or the next Play. What a reader cannot pose -- an ambiguous joint, a
rig only partly in the file, a part not grabbable -- the build says as it carries the record, and
`MeshConvert.verify_glb` notes under `data_export.articulation`.

## Does WebXR use OpenGL?

Effectively yes: WebXR renders through **WebGL 2, which is an OpenGL ES 3.0 profile**. That settles
the normal-map convention — **+Y green (OpenGL), which is also what glTF mandates**. A DirectX
(-Y) normal map previews with its lighting inverted on every sloped surface. The maps in a
correct set are named accordingly (`*_Normal_OpenGL`, `*_NRML_OGL`).

## What travels, channel by channel

The FBX's `materials` record is literal glTF 2.0 (record version 2): a glTF document of the
file's materials, textures, images (by file name) and samplers. The GLB build **copies** each
record material onto the GLB material of its name (`MeshConvert.apply_glb_materials`), every map
bound to the GLB's image of the file the record names -- so the GLB's materials ARE the record's,
and the GLB carries no second copy of it. A file without a record is read into the same model from
its own materials, its metal and roughness packed by the build.

| glTF slot | Source | Notes |
|---|---|---|
| `baseColorTexture` | the record's `baseColorTexture` | A packed `Albedo_Transparency` map passes through **as-is** — its RGB+A layout already *is* glTF's base-color layout |
| `normalTexture` | the record's `normalTexture`, `texCoord` 0 | The map itself travels intact, and its `TANGENT` handedness is repaired (below) |
| `metallicRoughnessTexture` | the record's packed image, a delivery file the export writes into the pack store and embeds (`MaterialFamilies.pack_metallic_roughness`, `<base>_ORM.png`) | glTF ORM: **R=occlusion, G=roughness, B=metallic**; the occlusion map, when the material has one, packed with them |
| any map's `KHR_texture_transform` | the record's: the DCC's UV repeat and offset (Maya's `place2dTexture`, Blender's Mapping node, a StingrayPBS's `uv_scale` / `uv_offset`) in glTF's UV space | Copied with each map; three.js reads it as the texture's `offset` / `repeat` |
| `emissiveTexture` / factor | the record's `emissiveTexture` / `emissiveFactor` and `KHR_materials_emissive_strength` | Emission weight folded in; emission above 1 is the strength (glTF caps the factor at 1). A **highlighted** object keeps its map: glTF emission is factor × map, so a mapped material (factor at white) would clamp an added glow to nothing and mask its color where the map is black -- the highlight's channel states the spans it is above 0, over which a reader sets the map aside and the glow is the highlight alone; at rest the map is back |
| `occlusionTexture` | the packed ORM (`texCoord` 0); none on a material only lightmapped objects wear (their bake holds the occlusion) | a lightmap rides no slot; see below |

### Normal maps are wired

Measured on a production interior scene: **54 of 57 materials carry a `normalTexture` at
`texCoord` 0**, all pointing at OpenGL-convention maps. The three without simply have no normal map
in their source set. Every primitive ships `TEXCOORD_0` and `TEXCOORD_1`.

Every normal-mapped primitive also ships a `TANGENT` (the hand-off mixins pin
`FBXExportTangents` / `use_tspace`): left to the receiver, three.js swaps in a screen-space
derivative frame and flips green to compensate, which other viewers do not, so the same file read
differently in each. One repair rides with it. FBX2glTF carries the FBX's tangents but not its
binormals, where the handedness lives, and writes `w = +1` on every vertex — right on a plain UV
shell, and green-inverted on every **mirrored** one, because three.js trusts a shipped tangent over
its own frame. Measured on the first production push to carry tangents: 7 of 61 primitives, each
wrong on exactly its mirrored triangles (a button and four light fixtures whole, 29% of a table),
reported as "bad normals" on the button — and 8 zero-length tangents on UV slivers the DCC could
not orient, which glTF forbids and three.js turns into NaN. `MeshConvert.fix_glb_tangents`
(`GlbTangents.repair`) sets each vertex's `w` from the way its UVs run, the rule Blender's
MikkTSpace glTF export follows, and rebuilds a zero tangent along its UVs, inside the conversion
session both producers share. If a normal map reads inverted on one object only, check whether its
UV shell is mirrored before suspecting the map.

### MSAO / mask maps work; you do not have to author ORM

glTF only understands ORM, but the writer does not require it. `MapFactory.pack_orm_texture`
**decomposes any registered packing** — ORM, MRAO, MSAO, Metallic\_Smoothness,
Albedo\_Transparency — into channels and repacks to the glTF convention, converting smoothness to
roughness (`1 - x`) on the way. So an HDRP mask map (R=metallic, G=AO, B=detail, A=smoothness)
delivers correct metallic *and* roughness.

This matters because getting it wrong is catastrophic and silent. When the converter cannot resolve
the real maps it writes a **solid-white ORM**, and glTF reads metallic from blue — so the whole
scene becomes `metallic=1`. A fully metallic surface has no diffuse response, a lightmap
contributes only to diffuse, and a lightmapped viewer turns its own lights off: three correct
behaviors compounding into a black room, with nothing naming the lost roughness map. That is the
failure the materials record prevents: every ORM is the record's own image, packed at export from
the scene's maps (or by the build from the FBX's own maps, for a file without a record), an absent
channel standing in its absent value (dielectric, matte, unoccluded).

Repacking is still reconstruction, not authoring, so the pass logs one highlighted summary naming
the counts (`2 MSAO maps`, …). The scene exporters also offer a **texture-template** selector that
converts the source set to a chosen registry workflow up front and then gates on what did not
convert — the same registry definition drives both the conversion and the check.

## Lightmaps

### How they are carried

glTF 2.0 has **no lightmap slot**, and the deliverable binds none: one layout, two containers.

1. **Bake** (in the DCC) commits to the *scene*: per-object markers plus a `lightmaps`
   record on the shared `data_export` carrier node. Platform-agnostic -- the Unity/FBX path and
   the Maya round trip read the same commitment.
2. **Carry.** Maya's FBX exporter writes that record as an FBX user property; `FBX2glTF
   --user-properties` transcribes it into node `extras`. So the record arrives *inside the GLB*
   and the deliverable feeds its own build -- callers pass nothing. The build carries it **as it
   stands** (`data_export.lightmaps`, the record's own version and shape: each
   object's `name`, `map`, `scaleOffset` and `hierarchy`; the probe and its highlight copies;
   the lights), and every file it names rides the GLB as the **bufferView named by that file**
   (`SceneRecords.GLB_MEDIA`: joined by file name, lower-cased; the view's `extras.mimeType`
   states its bytes).
3. **Encode.** A lightmap's dynamic range does not fit in a PNG (a real interior bake measured
   0 -> 129.8, mean 0.33 -- emissive fixtures against a dim room). Clamping at 1.0 blows out the
   fixtures and crushes everything else, so the encoder divides by the map's peak, held between
   its 99.5th percentile and four times that (`ImgUtils.encode_hdr_pixels_for_web`), and the
   view states that divisor as `extras.scale`: decoded linear texels times it are the map. A
   WebP delivery re-encodes it as lossless WebP (`image/webp`) where that is smaller, and a KTX2
   delivery UASTC + sRGB (`image/ktx2`) at power-of-two edges, else lossless WebP -- as each does
   an image lightmap, never resampled, never lossy. The probe and its copies ride as OpenEXR
   (`image/x-exr`: RGB, half float, ZIP -- the format of the delivery's other HDR files, and the
   one HDR image a `.usdz` package takes); a file written before states Radiance
   (`image/vnd.radiance`), which the page still decodes.
4. **Bind.** The viewer (`kernel/lightmaps.js`) resolves each `objects` entry to its node in the
   file's own scene by the rule every reader follows (`kernel/resolve.js`, the twin of
   `_Media.resolve_entries`: exact name, then namespace-tolerant, same-named
   objects told apart by `hierarchy`; a tie is left unlit and said), decodes its map off the
   bufferView of its name, and binds it as `material.lightMap` on **UV set 1** in sRGB, at the
   record's `scaleOffset` (V-flipped into glTF's texture space, sampled clamped), with
   `lightMapIntensity` the view's `scale` times pi (drawn as stored: texel x albedo). A material objects share that light alike keeps one
   binding; objects that light differently -- another map or rect, an unbaked wearer, another
   highlight copy -- each take a copy of the material made at load.

No material slot carries a map, so a third-party viewer shows each material as authored, and an
authored occlusion map stays where it is (a material only baked objects wear is exported without
one: the bake holds its occlusion).

### Where the maps are found — and what happens when they are not

The record names each map by **file name** alone: the folder a bake was committed from is
history, not a contract (a reorganized project, a scene migrated to another module, a teammate's
machine). The build resolves each name against, in order: the `search_dirs` the host hands it
(a delivered FBX's own embedded copies first), and the GLB's own folder. Both
DCC hosts pass `LightmapRecords.search_dirs()` — the project's texture folders plus wherever the
bake markers' maps were actually found — so a map that moved into a subfolder still binds. A map
found nowhere is **not guessed at**: its objects are left unbound (they render unlit, exactly like
no bake), the applier logs one line naming the file and the folders searched, and the push result
carries `lightmaps: {"expected", "bound", "unbound": [...]}` which `PreviewBridge.lightmap_summary`
renders for the panel. The fix lives in the DCC, not here: the Texture Path Editor lists lightmap
dependencies beside the textures (Find & Copy relocates them and repoints the markers; Normalize
re-spells the recorded folder workspace-relative so another machine resolves it), and the Scene
Exporter's *Check For Valid Paths* fails on a lightmap the markers name but no folder holds.

A rect needs nothing in the file but the record: the page reads each object's patch of a shared
atlas at its own scale-offset, and gives objects that share a material but light differently --
objects baked into DIFFERENT maps (a secondary material on two machine bodies, a Per-Object bake
of instances), different rects, or an object the bake never saw wearing a baked one's material --
each a copy of the material of its own at load, so none wears another's lighting and an unbaked
wearer stays as authored.

### Why a lightmap and not a fused unlit bake?

The alternative — bake albedo × lighting into `baseColorTexture` and ship
`KHR_materials_unlit` — is cheaper, more portable, and genuinely the right answer for some
deliverables. Both bake tools once had that level and **removed it deliberately**. One question
decides which applies:

> **Does every surface have its own unique albedo texels?**

- **No** — tiling, instancing, shared materials, i.e. most environment art → **lightmap.** Fusing
  is structurally impossible without an albedo explosion: an instance sharing a material would need
  its own copy of a map it currently shares.
- **Yes** — uniquely unwrapped, non-instanced → **fused is viable and often preferable.**

The reason is *frequency*, not texture count. Irradiance is smooth and cheap: a whole environment's
lighting fits one atlas whose canvas **is** the bake resolution, so the bake tier alone sets that
budget. Albedo carries text, decals, seams and grain, wants 2048² per material, and is reused across
many objects. Separate maps let each be sampled at its natural frequency and multiplied at runtime;
fusing forces one resolution and one UV layout on both, so you either pay albedo density for
lighting or accept lighting density for albedo.

Three secondary advantages, all load-bearing here: normal / roughness / specular response survives
(a fused unlit asset cannot show a normal map at all, by construction); the HDR range survives, via
the divisor described above, where an 8-bit fused base color would have to tonemap it away
permanently; and the albedo stays shareable across instances.

**Where fused wins** and is worth reaching for: standalone mobile targets where fragment cost is the
bottleneck (unlit does no lighting maths at all); maximum portability (one texture per material, no
second UV set, no rebind, no manifest — every viewer renders it identically); and texture memory,
where collapsing normal + ORM + lightmap to one map is the largest single reduction available.
Architectural walkthroughs and product turntables are usually fused for exactly these reasons.

It is not a binary, either. The usual middle ground is baked lighting for static geometry plus some
cheap analytic term for everything it cannot cover — here that is the environment's specular term
described in the next section, which plays the reflection-probe role (there is no probe system) and
is what carries specular and normal response. Other points on the spectrum: fuse *indirect* only and
keep direct lighting dynamic, or vertex-bake the low-frequency term.

### Are they combined with the viewer's default lighting?

**Only where the bake has nothing to say, and the details are load-bearing.**

- **The key light goes off.** A baked scene already contains its diffuse lighting. A second
  directional rig leaves the baked shadows in place while everything around them lifts, which reads
  as a washed-out model rather than as double lighting — easy to misdiagnose as a bad bake. It is
  scene-wide (it cannot be withheld per material without render layers), so it goes off the moment
  *anything* is baked; a room is routinely partly baked (measured: 51 of 57 materials).
- **The environment stays at full strength, and a baked material takes only its specular.** A
  lightmap holds the surface's diffuse lighting, every light and the sky included, so adding the
  environment's irradiance on top double-counts it: measured on a production office, a quarter of
  the environment on top of the bake doubled every shadow and lifted every surface — the washed-out
  look that gets reported as "blown out". Switching the environment off instead renders the model
  dead flat: three.js adds lightmap irradiance through `BRDF_Lambert`, which has **no normal
  term**, so with the environment gone *nothing left in the render samples the normal* and every
  normal map, roughness map and specular highlight goes inert (measured: 54 normal maps correctly
  bound, no surface detail visible anywhere). So on a baked material the viewer drops the one line
  of three.js's `lights_fragment_maps` chunk that adds the environment's irradiance and keeps the
  specular term — the role a reflection probe plays for a lightmapped surface in a runtime, and
  what Unity's native lightmap path does with a lightmapped renderer (no ambient, probes for
  specular). It is a shader rule rather than a material setting because three.js scales the
  environment's diffuse and specular with one number (`envMapIntensity`) and no glTF-level
  setting can express the split, which is why the published policy states it as
  `lightmappedMaterials.envMapTerms: "specular"` for a recipient to act on.
- **A baked normal map is relieved along the key light.** Specular alone barely moves a matte
  baked surface (measured: `normalScale` 1 → 4 moved ~1% of pixels by ~0.4/255), so the page
  also scales each baked texel by how the normal-mapped normal faces the key light's direction
  against how the surface's own normal does (half-Lambert) — from the surface's own side of its
  plane: where a surface faces away from the key, the direction is mirrored across that plane
  first, because a bake's light reached it from its front. A flat map is then exactly the pure
  bake on every surface, and a bump reads the same on a ceiling as on the floor. Unmirrored (as
  it first shipped) a face turned straight away from the key rendered black, and one bump moved
  a ceiling 40 levels where it moved the floor 6 — a lighting artifact that reads as broken
  normals. The key light's intensity is off on a baked model; its direction still orients this,
  and the published policy states the rule as `lightmappedMaterials.normalRelief`.
- **A baked material reflects the studio scaled by its own bake.** The studio is not the room the
  bake lit, so taken whole its reflections lift every dark glossy baked surface (measured on a
  production room: the darkest machine surfaces at 0.06 of display baked alone, 0.22 with full
  reflections, 0.11 at a quarter). Each texel's reflection is therefore scaled by how lit its bake
  is (`lightmappedMaterials.reflectionNormalization`), so a shadow reflects next to nothing, and
  the recipe's level, `lightmappedMaterials.envMapIntensity` (1), scales everything the studio
  gives a baked material through one uniform the baked shaders share. The Scene Exporter's Baked
  Reflections row, which set that level, retired on 2026-10-19: its default was already the
  right answer, so every deliverable publishes the recipe's own.
- **A bake's reflection probe replaces the studio.** A lightmap is diffuse irradiance and a metal
  has no diffuse, so a baked metal shows only what it reflects -- and an object the bake left out
  is lit by nothing of the room. mayatk's lightmap bake therefore also captures the room it lit as
  an HDR from one point (`LightmapBaker.bake_probe`), and the GLB carries it
  (`data_export.lightmaps.probe`: its file riding as the OpenEXR bufferView of its name, its capture
  point and the room's box in meters, +Y up, as the record states every length). The page (`kernel/probe.js`) prefilters it as the environment, reads it in the
  model's own axes, box-projects reflections onto the room, and plays it as captured, at
  `environment.probeIntensity` 1; its reflections play whole. The studio is freed while the probe
  lights the model. The Environment menu switches it off and on -- off is the same file shipped
  without one -- and draws where it was captured; Unity gets it too, as a box-projected Reflection
  Probe (unitytk's `Lightmaps.Apply`, at 1 as here). Measured on a production soldering table against
  Arnold's render of the same room, through the bake, its GLB and this page: a metal housing from
  0.12 of Arnold's luminance to 0.62, its trays from 0.4 to 0.89-1.07, the unbaked magnifier's
  parts from up to 2.8x too bright to 0.65-1.45x. The HUD adds "probe" when it is up.
- **One lightmap convention, the one Unity and Arnold draw by.** A texel is a white card's
  radiance (irradiance / pi), drawn as stored: a surface's baked diffuse is texel x albedo. three.js
  reads a lightMap as irradiance (its Lambert term divides by pi), so the page binds every map at
  pi times its scale (`kernel/lightmaps.js` `LIGHTMAP_AS_STORED`, a relight's too) and plays the
  probe at 1. Until 2026-11-07 the page drew the texel as irradiance -- every baked surface pi below
  Unity's Lit and Arnold -- and played the probe at 1/pi to stay in those units; a bake at the
  dial's 1.0 now matches the render in every reader (measured: a white matte face over a 0.5
  texel, 0.159 linear before, 0.500 after).
- **A lightmap is lit with its Fresnel.** The bake enters as an image-based light's irradiance
  (`iblIrradiance`), so the diffuse it lights is weighted by one minus the specular's share, as the
  environment's own diffuse is; added at full weight beside the reflection, a surface was lit
  twice where it reflects most (`lightmappedMaterials.lightMapEnergy`).
- **Un-baked materials in the same asset are ordinary PBR surfaces** and take the full environment,
  diffuse and specular -- the room's own probe when the asset carries one.

There is no page-local lighting mode: the deliverable's own `rendering` record is the one rig, and
this page is one of its readers. The earlier **Light** toggle (`bake only` / `bake + env`) existed
to tell a flat bake from the viewer's lighting; with the environment's diffuse withheld from baked
materials that question no longer arises, and a mode the export cannot express is a preview that
lies about the deliverable.

### Highlights: the bake's lights, drawn into the probe

A lightmap is the diffuse light every light of the bake left on a surface: it has no direction,
so it holds no highlight. Arnold draws each light's highlight on a metal directly. The reflection
probe holds direction, but it is read box-projected (above): a light ON the probe's box -- a ceiling
panel -- reflects where it hangs, while one hanging inside the room is read as if it hung on the
wall behind it. That is why a bright office's ceiling panels lit its metals from the probe alone
and a moody rig of bench lights left them dark (measured on a production soldering table,
2026-10-17: Arnold's render with every light's specular off matched the viewer's dull trays and
puck).

So the delivery draws the bake's lights into its probe -- each as the capture point sees it, so
every surface reflects them -- and into **complete copies of the probe**, one per group of
receivers, each listing the nodes that read it (`probe.highlights`; drawn by `apply_glb_lightmaps`
on the GLB's own geometry and by `embed_fbx_highlight_probes` on the FBX, the same files). The
lights are the bake's, handed to the pass in memory by the export (`lights=`; the record carries
none): each a `LightStatement` and its node's world transform in meters, drawn as UsdLux defines it
(`MeshConvert.drawn_lights`), at most 16, the strongest at the middle of what is baked. The record
names the probe as captured beside the lit one (`probe.environment`), so a reader that relights the
scene builds on the environment alone and never draws the capture's lights twice. For a light and
a focal point F, a copy's
texel whose ray leaves the box at B shows what F sees of the light along F -> B: a reflection from
F that reads B sees the light true -- direction, size and radiance -- and a surface near F nearly
so. Each light gets its own F per group, and a scale that makes the light its proxy gives the
group's surfaces the light's own:

- **the room's shell** (surfaces on the box's faces: walls, floor, ceiling) reads the probe, the
  lights as its capture point sees them -- lights placed for the bench and read from a wall glowed
  where no light shines;
- **an unbaked object** (no lightmap: everything it shows is the probe's) gets a copy of its own,
  an asset's parts one between them: F at the centroid of each light's irradiance on it, the
  irradiance matched;
- **the rest of the interior** shares one: F at each light's highlight hot spot as the eye sees it
  (the start camera `user_pos`, else the probe's capture point), the highlight matched -- a baked
  surface shows a light only through its highlight.

The page prefilters each copy like the probe (`kernel/probe.js`), and the materials its nodes
wear reflect it as their own environment while the probe is up -- one lookup,
as every material reads the probe, so the highlights cost the frame nothing; the copies cost GPU
memory (the interior's at the probe's size, an object's at half: about 9.5 MB beside a desktop
probe). Measured on the production table against the same 15 lights lit live (2026-10-19): the
magnifier, puck, trays and button box read as the live render did, where the live lights had cost
the frame a fifth. The lights never light a baked model: the record names none, and a light the
GLB carries as `KHR_lights_punctual` (a file carries the lights it was exported with) is left off
over the bake, which holds its light already; with no bake, a file's lights light it beside the
studio's key light. The copies
cast no shadow, as the live lights did not, and they are placed for one eye: from far round the
room a highlight sits where the start view would see it. They are copies of the probe, so a bake
with none (a Z-up scene) ships no highlights. A preview builds copies the same way
(`viewer.lighting.relight({..., highlights})`), and `restore()` brings the file's back.

### Are they resource intensive?

**At runtime, no — they are a rounding error.** On the same scene: 5 unique lightmaps totaling
**0.12 MB of a 5.97 MB texture payload**. They are also exempt from the downsizing pass (the bake
sized them deliberately) and re-encode **lossless** — lossy WebP's 4:2:0 chroma blotches
magenta/green on near-black texels and smears color across atlas rect borders.

The cost is **offline**: the bake itself, in the DCC, at production sample counts. That is the
minutes-to-hours step, which is exactly why the bake commits to the scene and every consumer reads
that one commitment rather than re-baking.

Sampling cost is one extra texture fetch on UV2 and one multiply — cheaper than the analytic lights
it replaces.

**The reflection probe is a few MB, paid once.** A desktop probe is a 1024 × 512 OpenEXR image,
about 1.3 MB of the GLB as measured on a real bake (a mobile one half as wide, 0.3 MB). The load decodes it (CPU) and prefilters it (GPU)
-- Inspect's Load section times both -- into one 768 × 1024 half-float map, 6.3 MB of GPU memory,
which takes the studio's place: the studio's own 6.3 MB is freed while the probe lights the model,
and the prefilter's scratch target, as large again, is freed with the generator that made it.
Per frame it adds no draw call and no texture fetch -- it is read where the studio was -- and a few
instructions per pixel for the model-space lookup and the box projection; Inspect's frame time with
the Environment menu's switch on against off is that cost on the device.

### Do we retain the original AO maps?

**Yes — with one deliberate ownership rule for the occlusion slot.**

- The AO map is packed into **R of the ORM** and the packed image is bound as `occlusionTexture`
  too — the spec's own packed-ORM idiom (same image, both slots; glTF reads occlusion *only* from
  that slot, so an unbound R channel would be dead payload). A separate hand-authored AO map
  already sitting in the slot is never displaced by the ORM writer.
- On a **lightmapped** material the lightmap then *takes* the slot. This is the right trade: a bake
  already contains occlusion, computed with real bounce, so re-multiplying a separate AO map on top
  would double-darken every crevice. Displacing the ORM binding is silent (its R channel is the
  same AO the bake supersedes — recognized by the shared texture index); displacing a genuinely
  authored AO map warns.
- That claim is **gated**: `apply_glb_lightmaps(..., replace_authored=False)` keeps an authored
  occlusion (or emissive-carrier) map and stands the lightmap down for that material instead —
  when the authored map is the one you need to review.

So un-baked materials sample their authored AO through the ORM, and baked materials get the
bake's own occlusion — nothing authored is lost, and which one wins is a parameter.

## What the GLB says of itself

A GLB built here says what its FBX says, once. Every material is complete glTF -- the FBX's
`materials` record states each one (factors, maps, alpha mode, unlit), the build applies it, and a
material the record does not name is read from the FBX's own material into the same terms. The
rest of what the scene authored rides as the FBX's does: each record on the node named
`data_export` at the root of the file's hierarchy, under its key, its JSON text at the top of the
node's `extras` (where a stock importer brings it in as a custom property); the GLB's own note,
`handoff`, rides `asset.extras`, at the head of the file. Each is written only when the file has
it. The note, then the records on the node, each shown as its text parses:

```json
"asset": {"extras": {"handoff": {
    "version": 4,
    "instructions": "<how to read this note>",
    "assembly": [{"part": "geometry", "data": [], "spec": "<the file's own content>"},
                 {"part": "materials", "data": [], "spec": "…"},
                 {"part": "lightmaps", "data": ["data_export.lightmaps"], "spec": "…"}, …,
                 {"part": "environment",
                  "data": ["data_export.rendering.environment", "data_export.lightmaps"],
                  "spec": "…"}, …],
    "records": {"lightmaps": 1840, "rendering": 512, …},
    "left_out": [],
    "extras": {"source": {"application": "maya", "version": "2025", "scene": "ROOM.ma"}}
}}}
```

```json
{
  "rendering": {"version": 1, "renderer": {…}, "environment": {…}, "keyLight": {…},
                "lightmappedMaterials": {…}},
  "lightmaps": {"version": 4,
                "objects": [{"name": "<node>", "map": "<stem>_Lightmap.exr",
                             "scaleOffset": [1, 1, 0, 0], "hierarchy": ["<root>", …, "<node>"]}, …],
                "probe": {"map": "<stem>_Lights.exr", "environment": "<stem>_Environment.exr",
                          "position": […], "box": {"min": […], "max": […]},
                          "highlights": […]}},
  "animation": {…}, "shadows": {…}, "articulation": {…}
}
```

The reference -- every record and block, its versions and fields -- is
[`DELIVERABLE_FORMAT.md`](../pythontk/core_utils/engines/scene_export/DELIVERABLE_FORMAT.md),
generated from the declarations the readers enforce.

**Every record keeps one shape:** `version`, its fundamentals at the top, and anything else under
`extras` -- glTF's own convention, so a reader ignores an extra it does not know and adding one
never needs a new version.

**One declaration, every carrier.** The note is declared once (`ptk.HandoffRecord`): its
instructions, the approved scene part by part, each record the file holds by name and size, and
what was left out and why. It describes and changes nothing, and sits at the head of every file:
the FBX header's `SceneInfo` property `handoff`, the GLB's `asset.extras.handoff`, the USD root
layer's `customLayerData.handoff`. Each is `HandoffRecord.block(carrier, …)` -- the same keys and
the same parts (`geometry`, `materials`, then each record by its key -- `lightmaps`, `animation`,
… -- then the lighting), each `data` the address the carrier holds it at: `data_export.lightmaps`
in the FBX and in the GLB alike. A record has one key in every file
(`ptk.SceneRecords`); a GLB carries each record as it stands (`RecordSpec.glb_verbatim`:
`animation`, `audio`, `lightmaps`, `shadows`, `articulation`, `render_effects`, `rendering`), its names resolved
by each reader in the file's own scene -- none is bound to the file's indices, so no pass that
renumbers the nodes follows one -- and a deliverable record a GLB states in its own terms
(`materials`) rides none. A part with no address is the file's own content. Each format is one
`HandoffRecord.CARRIERS` row (FBX, GLB, USD).

**`rendering` holds values; `assembly` says what they mean.** The recipe, the `rendering` record,
is numbers and names a runtime switches on (`toneMappingExposure`, `probeIntensity`, `reflectionNormalization:
"lightmapLuma"`; every colour linear RGB), the same on every carrier; each lighting row's `spec`
carries the formula or the rule, in the carrier's addresses (`HandoffRecord.lighting`).

**One statement of each thing.** Nothing a file states elsewhere is restated: a lightmap binds
no material slot -- the record names each object's map, read through its second UV set, and the
file holds the map as the bufferView of its name, its bytes stated by that view
(`SceneRecords.GLB_MEDIA`); a probe image's size and format are its own OpenEXR header's. The FBX's own account of itself does not ride into the GLB: once every
pass has read them, the records a GLB states in its own terms (`materials`; the FBX's note, which its own replaces), each baked
object's `lightmapInfo` marker and the converter's own `fromFBX` notes leave the nodes and
materials; the records it carries as they stand (`animation`, `audio`, `render_effects` ...) stay
on the carrier, verbatim (one layout, two containers)
(`MeshConvert.strip_fbx_records`); an `extras` left empty goes, and a carrier left holding no
record leaves the scene graph; the FBX deliverable likewise drops the markers its `lightmaps` entries repeat
(`FbxMedia.drop_redundant_properties`). The lightmap record states every length in meters, +Y up,
the GLB's own frame (`ptk.LightmapRecord`), so no reader multiplies a unit back in.

**Every producer, one result.** The FBX route's build finishes its GLB this way; a host's own
exporter (blendertk's native glTF export) finishes the file it wrote with the same pass
(`MeshConvert.finish_glb`), so a record always lands on the carrier, as its JSON text.

The note's `instructions` is the reading contract *as data in the artifact* rather than prose in a doc
the recipient was never given -- a rule that only exists in documentation is not part of the
hand-off. It and `assembly` are declarative about the file and the scene it rebuilds and never name
an action outside the file, so an agent can read them as untrusted content safely.

### How useful is the GLB on its own?

**Fully standalone.** Reading it back needs no side files and no pythontk:

```python
handoff = ptk.MeshConvert.read_glb_handoff("scene.glb")   # or any glTF JSON reader
print(handoff["instructions"])                            # how to read the rest
for part in handoff["assembly"]:                          # the approved scene, part by part
    print(part["part"], part["data"])
```

**What a dev -- or an agent -- holding only the GLB gets:** a complete, standards-compliant scene
(geometry, complete materials, embedded textures, per-instance atlas transforms as standard
`KHR_texture_transform`), the `extras` blocks it carries, and an embedded statement of how to read
them and how the approved scene was lit. Every viewer-specific behavior degrades rather than
breaks: a reader that ignores `data_export.lightmaps` shows the scene as authored, without its bake
(the maps ride as media no material samples, `SceneRecords.GLB_MEDIA`).
`ptk.MeshConvert.verify_glb` checks a file against what it says of itself, from the file alone.

**What it still is not:** the *source scene*. Shader graphs, modifiers, rigs and history do not
travel. Colors are glTF-convention **linear**, and each block is a versioned contract
(`handoff.version`, `lightmaps.version: 3`) a reader checks rather than assumes: every reader
here -- the GLB build, the viewer, the Unity importer -- reads the current schema alone, so a file
written before it is re-exported, never read through a branch for an older shape.

## Preview and export are one deliverable

The preview is the approval gate, so the asset a developer receives has to be the asset the artist
signed off. That is a *shared definition*, not a convention: `MeshConvert.web_delivery_texture_params`
is the one statement of what a web deliverable's textures are (`WEB_DELIVERY_FORMAT`,
`WEB_DELIVERY_MAX_SIZE`), and the Scene Exporter's texture rows **override** it — Texture File Type
the container, Optimize Textures the ceiling, Secondary Map Size and KTX2 RDO the two GLB-only
levers — rather than being the only thing that turns the pass on.

**The preview offers those same rows, and resolves them with the same methods.**
`ExportProfile.GLB_ROWS` declares the rows that decide a GLB deliverable -- its images
(`GLB_TEXTURE_ROWS`; `GLB_LIGHTING_ROWS` has been empty since its one row, Baked Reflections,
retired). `ExportRun.glb_texture_params` resolves them against the policy, and both Scene
Exporters and the preview call it (each exporter used to carry a private copy of the texture
half, and the preview none: it named a container and inherited the web ceiling, so every push was
cut to 2048 px whatever the export was set to). The WebXR Preview panel's **Textures** rows are
built from the same tables with the same labels (`ExportProfile.glb_options`; they start at
`glb_defaults`), and a push
hands their values to the deliverer as `glb_options`, keyed as the export button keys them:

```python
preview.push(glb_options={"optimize_textures": 4096, "texture_file_type": "ktx2"})
```

Set the two panels the same and the GLB texture pass is the same in both: same container, same
ceilings. One row starts apart, and shows it: a push's Texture File Type starts at **WebP**, small
on the wire to a browser, and an export's at **Original**, where each image keeps the container it
has (PNG or JPEG from a scene), a file any importer reads. Original in the preview panel gives the
export's. An export can still do more to its maps BEFORE that pass -- a Texture Template re-authors
the materials, and Optimize Textures corrects each scene map's mode and bit depth -- and those are
export tasks a preview does not run. The panel shows the texture rows only for a push that
re-encodes images (a scene with Include Textures on, or an FBX — never a GLB, published as
authored), and KTX2 RDO only with a KTX2 container, as the exporter shows it. It offers only what a
GLB-only push can honor: the containers a GLB can carry (a TGA or EXR choice means Original
inside a GLB anyway), and no *Template Budget* — that ceiling comes from the export's Texture
Template row, whose material conversion the preview does not run, so pick the template's ceiling
instead. Optimize Textures at **OFF** resizes nothing, in the GLB too: every map keeps its own
resolution, re-encoded to the container. A plain **Optimize** names no ceiling, so the GLB takes
the web ceiling (`WEB_DELIVERY_MAX_SIZE`, 2048 px); *Optimize + Max N* caps at N.

The lighting recipe takes no row: the export publishes the recipe with its own choices as the
`rendering` record (the FBX's and the GLB's, through its `ExportContext`), a host push publishes
the same through the FBX's own record, and the page reads it from the GLB it loaded.

The dependency runs one way. An export reads its own panel and the scene; nothing it needs to be
configured or handed off comes from a preview run.

This is worth stating because the alternative was measured. Running both legs over one production
assembly in one Maya session and diffing 24 observable properties of the two GLBs: geometry,
materials, lightmaps and the sidecar matched exactly, and the textures did not — **8.71 MB of WebP
from the preview against 280.13 MB of full-resolution PNG from the exporter**, with nothing in
either log saying so. Setting the exporter's dials to WebP still gave 22.06 MB, because its ceiling
resolved from an absent template budget to "never resample".

After the fix, the same comparison on the same scene reports **full semantic parity — all 24
properties equal** (8.71 MB vs 8.72 MB, 1925 nodes over 537 instanced meshes, 28 WebP images, 47/47
lightmaps, 13 clips opening on `Shot_2`), `verify_glb` returns an identical report for both, and
both render identically in headless WebXR. Two things had to be pinned to get there beyond the
texture policy: the Maya exporter's FBX write inherits **sticky global plugin state** when no preset
names a configuration (factory is instancing OFF, smoothing groups OFF, embedded media OFF — a
clean session would have shipped an untextured, de-instanced GLB), and cameras, which the preview
mixin drops and the factory keeps.

In hindsight (2026-12-08) one part of that fix was replaced. It made the untouched export take the
web container, and a stock glTF importer without WebP then read no texture of the delivered file.
An export's row now starts at Original and means it; the size the comparison found is each panel's
visible Texture File Type row, and the parity above holds whenever the two rows read the same.

The policy also ships KTX2 **without fallback twins** (`ktx2_fallback=False`). A twin is a PNG/JPEG
copy of a KTX2 image that only a stock glTF importer reads. It used to be each producer's call, the
exporters kept the twins, and a production 4K assembly shipped 145.8 MB of them beside 123.1 MB of
KTX2 — 48% of the GLB. A GLB that must also open in Blender or Unreal asks for the twins
(`ktx2_fallback=True`), which the scene exporters offer as the **KTX2 + PNG/JPEG** Texture File Type.

The other axis to check on a handoff is the **take split**. A scene that declares shots ships
one FBX take per shot, named after it -- the GLB's clips are those takes, one glTF animation each --
or the deliverable carries one continuous clip where the preview showed twelve. `apply_glb_animations` warns with both counts when the shots
record (`animation`) names takes the file has no clips for — that warning is the one to read.

## Watching shots

A deliverable that ships clips grows a picker and a transport. A shot deliverable carries one
clip per shot -- its take, named after it, in the takes' timeline order -- and no whole-timeline
clip. `data_export.animation` is the scene's `animation` record itself, as the FBX carries it (one
layout, two containers): each shot by its clip name with its description and metadata, in timeline
order, and the scene's frame rate (`fps`), which glTF cannot hold. The page joins each shot to the
animation of its clip's NAME, and builds `FULL SEQUENCE` from them: the shots' clips played in
turn, in the record's order. A clip's duration spans *between* its first and last frames, so each
cut holds the clip's last frame for one frame at the record's rate before the next clip's first --
laid end to end on durations alone, every shot after the first played one frame early and its
predecessor's last frame never showed. A file that states no rate plays them end to end. A shot in
which nothing moves still has its clip: the build makes every shot's take (and every clip a push's
overlay states) a clip spanning its window, a still one held by a STEP channel on a scene
root -- glTF cannot carry an empty clip, and FBX2glTF writes none. Only a file built elsewhere hands
the page a shot with an empty clip or none; such a shot has no length to play and is passed over. It is offered first in the picker, the shots after it
and any other clip after them; the page opens on the first shot whose clip plays (else the first
clip that plays), the whole sequence one pick away. The record is version 3 (2 is skipped: it was
the version of the block a GLB carried there before, a different shape under the same key). A
record of another version is not read -- no shot, description or rate -- and the clips play by name,
as in any file whose record the page does not recognize; re-export the file. A scene with no shots
still ships the record when it animates (`shots` empty, its `fps`), so its rate is known too.

The readout beside the playhead names **which shot the playhead is standing in** while the
sequence plays, followed by the time -- no frame number: a shot is named, and need not start at
any frame:

```
  SHOT_B · 3.40 / 4.03s          inside the second shot's clip
```

The picker cannot answer that question -- it is sitting on `FULL SEQUENCE` the whole way through
-- and scrubbing a sequence without it says only how far in you are. A shot's own clip is not
labeled at all, since the picker already names it. A shot's description is read off the record's
shot of the clip's name: the segment's on the sequence, the clip's own when it plays alone.

## Recording a clip

**Export ▸ Playblast…** writes the clip the transport is on to a movie file —
one shot's clip, or `FULL SEQUENCE` (the shots' clips played in turn), which records as one
continuous movie exactly as it plays. Its item
applies whenever the model on screen has a clip, because that is when the clip picker shows: `playblast` is an
`AUTO_SCRIPTS` entry keyed on `animation`, which a GLB with clips activates whether or not it
carries the record (a foreign file may not), so there is no checkbox to have forgotten on the push
a reviewer just watched.

**It is a playblast, not a screen recording.** The page *steps* the clip: pose frame N, render,
hand the pixels over, then ask for N+1. A throttled tab, a headset and a desktop therefore all
produce the same file, at the scene's own rate -- the `animation` record's `fps`, which the
deliverable states because glTF cannot -- with no rate asked; frame *i* is posed at *i* / rate
seconds. That is what makes the result comparable with a viewport playblast of the same shot rather
than merely similar to it. Only a file that states no rate (an older or a foreign GLB) is asked for
one -- **Frame rate**, 24 fps unless chosen (`DEFAULT_RATE`: film's rate, and the one a DCC scene
starts at by default; remembered for the tab).
Sampling the display instead would drop and duplicate frames wherever the device was busy, and the
busiest moment is always the one worth reviewing.

```
  page          poseAt(i / rate) -> render -> snapshot         (main thread, one per frame)
  workers       snapshot -> PNG -> POST /playblast/frame       (several frames at once)
  server        each frame straight to a scratch sequence, numbered from zero
  encode        pythontk.SequenceEncoder -> ffmpeg -> <deliverable>_<clip>.mp4
```

The encode is **the same code Maya's playblast exporter runs**: `pythontk.SequenceEncoder` owns the
target registry, the CRF mapping, the even-dimension rule H.264 needs and the audio mux, and
`mayatk.PlayblastExporter` is a `pythontk.SequenceExporter` — the same core plus the capture plan —
that supplies a viewport and a timeline. So "MP4 (H.264)" means one thing in this toolkit, and a fix
to the encode lands in both tools at once.

Where the movie goes:

| The push was | Lands |
|---|---|
| an exporter's GLB, or one chosen with **External GLB** | beside that file, as `<glb stem>_<clip>.mp4` |
| a scene push | in the serve root, and the page downloads it — a scene push's GLB is the bridge's own scratch and is released the moment it is published, so there is nothing to sit beside |

Either way the finished file is fetchable from the page at `/playblast/<token>` as an attachment,
which is the half that matters in a headset: there is no containing folder to open there.

Details worth knowing:

- The report counts the clip's frames from its first, 0: a shot is named, and need not start at any
  frame. The scratch frames are numbered from zero too, and deleted the moment the movie exists.
- Contiguity is checked before the encode. ffmpeg reads a printf pattern straight through and stops
  at the first gap, so a dropped frame would otherwise encode silently as a short movie.
- **Frames compress on worker threads.** Compressing a frame to PNG is essentially the entire cost of
  a recording — measured per frame, everything else together (pose, render, readback, POST, the
  server's disk write) is under 5% of it — so the page hands each snapshot to a pool of workers and
  gets on with rendering the next one. Measured interleaved on a 151-frame recording from a
  5120x2880 buffer: **~5x** on the capture itself, **2.7x** on the whole button press (39.4s → 14.7s;
  the rest is the server's ffmpeg pass, which did not change). A *single* worker is already 2.7x,
  so most of the win is simply not blocking the render loop. The pool is half the machine's cores,
  clamped to 2–8; past 4 the curve is flat (2 workers 4.4x, 4 workers 5.2x, 8 workers 5.8x).
  A browser without `Worker` or `OffscreenCanvas` falls back to compressing on the main thread.
- **Quality is a preset chosen in the prompt** — `QUALITY_PRESETS` in `features/playblast.js`:

  | Preset | Long edge | CRF (`quality`) |
  |---|---|---|
  | Draft — 720p | 1280 | 23 (70) |
  | Standard — 1080p | 1920 | 20 (85) |
  | **High — 1440p** (default) | 2560 | 16 (100) |
  | Maximum — 4K | 3840 | 16 (100) |

  Before presets every recording was 1280 px at CRF 16. The preset's `quality` travels with
  `POST /playblast/begin` — it describes the recording, as the rate does — and reaches
  `SequenceEncoder.encode_sequence`; a `begin` naming none encodes at the recorder's own `quality`,
  and one outside 0–100 is refused before a frame is sent rather than clamped at the encode. The
  frame is **rendered** at the preset's size, not upscaled to it: a view whose drawing buffer is
  smaller has its pixel ratio raised for the recording and put back as soon as the last frame is
  in, so High from a 1280-wide window is a real 2560-wide render. A larger view is downsampled by
  the capture. The GPU's `MAX_RENDERBUFFER_SIZE` / `MAX_VIEWPORT_DIMS` cap it: a canvas asked for
  more silently allocates less, and the capture would read that stretched. Size is no longer the
  wall-clock dial it was when frames compressed on the main thread (1920 → 1280 then measured 2.1x
  faster); with the pool **1920 and 1280 cost the same** (46.7ms and 45.1ms per frame). What a
  bigger preset still costs is file size and wire time — what a reviewer on a headset over Wi-Fi
  waits for, and what Draft is for. The saved status line states the size that was written.
- **The item opens an export prompt** rather than recording at once. It states what is
  about to be written (clip, frame count, rate — the clip is the picker's to choose and the rate is
  the deliverable's, so the prompt only shows them; a file that states no rate is asked one) and
  offers the quality preset and the two burn-ins below. Cancel,
  Escape or a click on the backdrop writes nothing. The answers are remembered for the tab, so a
  second recording re-offers them rather than the defaults, and they are snapshotted when the
  recording starts — a file is annotated the way the prompt that started it was answered, never
  half of it. A push landing while the prompt is up **dismisses** it: what it was asking about is
  no longer on screen, and a stale summary over a different scene is worse than asking again.
- **Burn-in: shot name and time** draws the **shot name and the clip time** into the recorded
  frames — the shot whose clip plays there on `FULL SEQUENCE`, and the clip's own name on a single
  shot, so the movie says the same thing the transport readout did. No frame number: a shot is
  named, and need not start at any frame.
- **Burn-in: shot description** draws the note the DCC's Shots panel carries for that shot
  (`data_export.animation`'s `description`) on the line above the name — the half of a shot record a
  reviewer watching the movie cannot otherwise see. It follows the playhead across the sequence, and
  a shot that states no description records without one rather than holding a blank line open for
  it. The two burn-ins are independent: with only the description ticked the note lands alone on
  the foot of the frame.
- Both are opt-in and off by default: a burn-in is drawn into the pixels and cannot be taken out
  again, so a recording is what the reviewer saw unless someone asked for the annotation. Left
  text is elided with an ellipsis rather than run under the frame counter, because a description is
  prose and can be longer than the frame.
- A push landing mid-recording **drops** it. Every frame after the swap would be of a different
  scene, and the file would silently be a cut between two versions.
- The frame size is fixed when the recording starts, so resizing the window part way through cannot
  change the movie's dimensions (ffmpeg answers a mixed-size sequence with a garbled encode rather
  than an error). Recording from **inside** an immersive session is refused: `render` targets the XR
  framebuffer there, so a canvas readback would capture the mirror.
- The button doubles as the progress readout (`Recording 42/151 ✕`) and cancels on a second click;
  the status line is left saying what the page is showing.

## Exporting a still

**Export ▸ Image…** saves the current view — the camera where the reviewer
left it, the pose the transport is holding — as a PNG. It is the `snapshot` viewer script, a checkbox on the panel's
Viewer Scripts row; the HUD, the menubar and a caption are page markup over the canvas and are not in it.

```
  page     [raise pixel ratio] -> render -> drawImage onto a pad -> [restore]   (one task)
           pad.toBlob(PNG) -> POST /snapshot
  server   PreviewServer.save_snapshot -> <deliverable>_view_001.png, _002 ...
```

- **Sizes** are the prompt's: *As shown* (the drawing buffer exactly as the page draws it), or
  Standard / High / Maximum at the playblast presets' long edges (1920 / 2560 / 3840 px; High is the
  default and the choice is remembered for the tab). A sized still is **rendered** at that size via
  `viewer.captureSize` — the playblast's rule — never upscaled, and the ratio is put back in the
  same task, with a re-render so the page never composites a blank frame.
- **Render and readback happen in one task**, for the playblast's reason: without
  `preserveDrawingBuffer` the drawing buffer is gone once the browser composites, and a readback
  after an `await` saves an empty canvas without complaint.
- **Where it lands** is the playblast's table, decided by the one rule the server holds for every
  file the page writes: beside the published file when it is on disk, else in the serve root, which
  the page then downloads. Stills
  are **numbered, never overwritten** (`FileUtils.next_version_path`) — the next angle must not
  replace the last — and the name is composed server-side from the deliverable's sanitized stem;
  nothing in the request can name or place the file.
- The route takes **PNG only**, checked by signature as well as by `Content-Type`
  (`PreviewServer.SNAPSHOT_TYPES`), under `MAX_SNAPSHOT_BYTES`, and is held to the Host and Origin
  checks every writing route carries.
- Refused inside an immersive session (the canvas is the mirror, not the device), with a lost GPU
  context (the page's own sticky status says why), and with no model loaded.

## Cost and budget

**Every push reports where its time went.** The result carries `timings` -- seconds per stage, in
the order they ran and never overlapping: `export` (the host's half: the selection, the FBX write),
then the build's own (`GlbPipeline.build` reports the same for the Scene
Exporters' GLB task) -- `takes`, `downsize`, `fbx2gltf` and `passes` (the conversion's two halves:
the converter, and the edit session every repair runs in), `reduce`, `textures` -- then `publish`,
and `total`. `PreviewBridge.timing_summary` renders it, and the panel logs it after every push:

```
Push took 333 s: export 6.7 s, downsize 7.5 s, FBX2glTF 290 s (87%), GLB passes 9.1 s, texture pass 10 s.
```

(The shape of the line, with the stage figures measured on the production assembly below.)

The split matters because the fixes live in different places: FBX2glTF's share moves with what the
scene exports (below), the passes and the texture pass with pythontk. The page's own costs --
frame time, draw calls, GPU memory, download and parse -- are **Inspect**'s (see *Inspect --
what the preview costs*).

Timings, measured end to end on a production assembly (366 MB FBX, 2485 nodes over 757 mesh
transforms and 537 instanced shapes, 98k triangles, one 1591-frame take, 47 baked objects, 353 MB
of embedded 4096² PNG), with the shipped methods wrapped and the machine otherwise idle:

| Stage | Cost | Share |
|---|---|---|
| FBX write (Maya) | 6.7 s | 2% |
| **FBX2glTF conversion** | **~365 s** | **87%** |
| Passes inside the conversion (sidecar incl. ORM repack 17 s; dedupe, fades) | 22 s | 5% |
| Lightmap wiring | 3.1 s | <1% |
| Texture optimize (WebP) | 20.9 s | 5% |
| Publish | 0.03 s | — |
| **Push** | **419 s** | |

**The converter is the push, and its cost is the bake, not the bytes.** FBX2glTF evaluates every
node at every frame of every take (24 fps) whether or not the node is animated. Measured on the
same payload: strip every animation object and it converts in **148 s**; a 12 MB *textureless*
export of the same scene still takes **over 300 s** (it timed out under the old size-derived budget
and lost the push — `MeshConvert.conversion_timeout` now also reads nodes × frames out of the file's
own census, `bake_node_frames`); resize every embedded texture to 2048 *before* the conversion (now the payload pass) and
the converter drops to ~290 s — real, but a fifth. So the larger levers are on the DCC side, in what the
export ships: the take and timeline range (~250 s of this push, ~63 µs per node-frame) and the node
count (602 hidden rig helpers are 24% of the nodes). Both are priced maintainer decisions in
`.claude/BACKLOG.md`.

What each option box row costs on the same scene (ratios rather than absolutes for the last three:
those runs shared the machine with the experiments above):

| Option | Effect |
|---|---|
| Export Preset | the push's tasks, checks, textures and animation are the chosen Scene Exporter preset's rows (2026-09-05; the dials below were the option box's own before that and are kept for the costs they measured) |
| Textures **off** | FBX 366 → 12 MB, no textures, no optimize pass — and the conversion still takes minutes |
| Texture File Type **KTX2** | texture pass 57 s instead of 21 s (`toktx`, UASTC for data maps / ETC1S for color) and 42 MB instead of 35 MB on the wire — the win is GPU memory, not the push |
| Include Animation **on** | push 719 s: Maya's FBX write becomes 84 s (it bakes complex animation), the FBX 482 MB, the conversion 616 s, and the GLB 101 MB — 73 MB of it animation accessors |
| Scope **visible**, both viewer scripts | push 306 s: the hidden rig helpers (24% of the nodes) stay behind, and with them about a quarter of the bake; the two viewer scripts cost nothing measurable |
| External GLB (`publish_file`) | milliseconds: no export, no conversion |

The server half is a rounding error everywhere: publishing a 50 MB GLB is 8 ms moved / 75 ms
copied, a manifest poll round-trips in 1.5 ms, the page re-sync on publish is 0.3 ms, a viewer
script is one file copy, and loopback serves the asset at ~370 MB/s.

Cheaper wins taken on the Python side (~44 s of the push): `dedupe_glb_images` collapses the
byte-identical copies FBX2glTF emits per material before anything pays to encode them; the preview
releases its consumed FBX (and the SDK's extracted `.fbm`) as soon as the GLB exists instead of
leaving ~700 MB per push to the 7-day sweep; `GlbPipeline`'s first stage downsizes the FBX's
embedded textures to the delivery ceiling first (`FbxMedia.downsize`, 7.5 s) so the raw GLB the
converter hands back is 96 MB rather than 340 MB and every later pass reads a 2K file
(re-measured quiet, end to end, the push went from 419 s to 333 s: the converter ~365 → ~290 s, the sidecar's inline passes 17 → 9 s, the optimize pass 21 → 10 s); the lossless-WebP effort is 75 rather than 100 (identical bytes, 14% less of the
optimize pass, whose critical path is one 2K normal map's encode); and the packed ORM the sidecar
embeds is written at PNG level 1, since the texture pass re-encodes it anyway.

**Texture budget is the whole file.** Before the optimize pass a delivery measured 94.7 MB, of which
87.8 MB (93%) was uncompressed source PNG — a 24 MB normal map, a 20 MB character texture — against
2.6 MB of geometry. Downsizing to 2048 and re-encoding WebP took that room to **~15 MB**.

**The remaining constraint is GPU memory, not download — and KTX2 mode is the fix.** Probed on a
delivered preview GLB (a different, larger selection — 57 materials, 514 primitives): **9.5 MB on
the wire, 5.97 MB of it images, which decode to ~555 MB of RGBA and ~740 MB with mipmaps.** Every
one of its 38 images is 2048², because `max_size` is a per-image ceiling and nothing budgets the
total. On a headset that, not the download, is what limits how large a scene can be previewed.

The fix is opt-in and request-scoped: `bridge.push(glb_options={"texture_file_type": "ktx2"})`
— the **Texture File Type** row on the WebXR Preview panel, the Scene Exporter's own — re-encodes
that delivery to
KTX2/Basis (`KHR_texture_basisu`), which the GPU keeps block-compressed — the viewer's `KTX2Loader`
transcodes it to ASTC on a standalone headset, BC7 on desktop. It needs KTX-Software's `toktx` on
the authoring machine (the push raises with the install URL when it is missing, never silently
ships WebP). Codecs are chosen per glTF slot — UASTC for normals and ORM/occlusion data, ETC1S for
base color and emissive — and baked lightmaps deliberately stay on the lossless-WebP path; the
details live on `MeshConvert.optimize_glb_textures`. Two complementary levers ride the same call:
a **secondary ceiling** (`secondary_max_size`) for the packed data maps alone -- a mask reads the
same at half the resolution a normal map needs, so the Scene Exporter's *Secondary Map Size* row
caps metallic-roughness / occlusion below the primary ceiling while color and normals keep it --
and **UASTC RDO** (`uastc_rdo`, the exporter's *KTX2 RDO* row), which steers the UASTC blocks
toward what Zstandard compresses at a measured quality cost (ORM packs -30% at lambda 1; normals
are capped at 0.75). The deliverable's per-frame animation keys are the third lever
(`GlbPipeline.build(key_tolerance=...)`, the exporter's *GLB Key Tolerance* row).

## Gotchas worth knowing

- **The page needs `unpkg.com`.** three.js loads from a CDN. Behind a default-deny outbound
  firewall the module never executes — no error event, just a dark page. A classic-script watchdog
  says so after 8 s rather than leaving it silent -- and says what else stopped the page when it
  was something else: a module that threw (no WebGL context), or a kernel module missing or refused
  for its type, which the browser console names.
- **WebXR needs localhost or HTTPS.** Opened over a plain-HTTP LAN address, `navigator.xr` is
  absent and the VR button simply never appears; the page says which case it is in. Anything
  that is not this machine -- a standalone headset, a reviewer -- gets HTTPS from a share.
- **A VR runtime made active after the browser started is invisible to it until it restarts.**
  Chromium loads the active OpenXR runtime once per XR service and never re-reads the registry,
  and a reload does not restart that service. Virtual Desktop makes its own runtime (VDXR) the
  active one; a browser that loaded Oculus's earlier answers "no device" however long it polls
  (measured 2026-10-18; a fresh Edge answered supported at once). The page names the switch when
  it sees one (the manifest's `xrRuntime` is the runtime's name) -- restart the browser
  (`edge://restart` keeps the tabs).
- **On a hybrid-graphics laptop, start the browser on the GPU the headset uses.** Measured
  2026-10-18 (Iris Xe + RTX 3070 Ti, Virtual Desktop): in a browser started on the integrated GPU,
  Enter VR's session is granted, then `makeXRCompatible` rejects (`InvalidStateError`) while
  Chromium relaunches its GPU process on the RTX. The context comes back a second later, but
  three.js has given up by then, and the session sat open and black. The page now ends such a
  session and presses Enter VR again by itself, once, while the click still counts as a gesture;
  otherwise it asks for the press. Started on the RTX (the browser set to *High performance* in
  Windows Settings > Display > Graphics), the first press presents at once: Edge drew 859 frames
  in 20 s.
- **A first share can need one-time setup, and says which.** A tailnet that has not enabled
  Serve/Funnel, and a firewall that denies outbound by default, both fail the share at once with
  the step to take first (see *Sharing a link*).
- **A missing `TEXCOORD_1` means no lightmap.** The FBX was exported without the lightmap UV set;
  the applier warns per primitive rather than binding something wrong.
- **Per-object maps on a shared material each read their own.** The file binds no lightmap to a
  material; the viewer gives each set of objects that light alike a material of its own at load, so
  objects sharing a material each read their own map and rect, and an UNBAKED object wearing it
  keeps it as authored rather than wearing someone else's lightmap.
- **Draco-compressed GLBs do not load** in the bundled viewer (no decoder wired in). Don't pass
  `--draco`. If that changes it should arrive as a *script*, not a viewer edit.
- **A viewer script that names a hook the page does not emit is inert, silently.** Nothing throws;
  the callback simply never fires. `test_preview_server` checks the packaged scripts against the
  page's `emit()` calls, which is the whole of what can be checked without a JS runtime.
- **A script's own errors are logged, not surfaced.** Deliberate — an optional module must not make
  a good preview look broken on a device where the console is invisible — so check the browser
  console when a script seems to do nothing.
- **Namespaces can disagree.** Manifest and export can differ about `NS:leaf` without either being
  wrong, so matching is exact first, then namespace-stripped — but only when the leaf is
  unambiguous. An ambiguous leaf is skipped rather than guessed.
- **Same-named objects are told apart by where they sit.** FBX carries leaf names only, so two
  objects sharing one (`…|MACHINE_B|BODY|BODY`, `…|MACHINE_A|BODY`) arrive as two `BODY` nodes. The
  manifest publishes each object's `hierarchy`, and a record binds only to the node whose lineage
  it is the unique best match for; a stale record whose node belongs to a better match counts as
  out of scope. A manifest without hierarchies (built before they were published) cannot tell
  them apart, so they are skipped and warned — re-export to publish one.

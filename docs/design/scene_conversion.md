# How the scene converter is built

How a Maya scene and a Blender scene are made from each other, for a contributor finding where a change goes and why the
parts are cut as they are.

## The shape

One translator, in two halves that meet in the text of a `.ma`:

```
 .ma text ── MaText ── MaEval ── MaReading ──────────▶ MaMaking ──▶ Blender scene
   ▲            pythontk, no host        ╲              blendertk            │
   │                                 RigGraph (the rig, neutral)             │
   └── MaLanding, MaParts, MaShading, MaRigBuilder ◀── MaStating ◀───────────┘
```

- **pythontk [`file_utils/ma_file`](../../pythontk/file_utils/ma_file/)** knows the format: it reads a `.ma` into nodes, works out what they
  compute at a frame, and writes them. It runs in any Python and names no application but the one whose file it is.
- **blendertk `env_utils/ma_file`** knows Blender: `MaMaking` makes what a reading holds, `MaStating` states the open
  scene. Each kind of thing (curves, lattices, deformers, skies, settings) has a module that holds both directions.
- **A rig crosses as `RigGraph`**: records of what drives what, that neither application owns. A reader makes records, a
  builder makes that application's constraints, drivers or node trees of them.
- **The bridges run it.** A send, a save as, an import and an open are all this one conversion. mayatk saves and opens
  the `.ma`, states in it what Maya alone works out (a simulation, a plug-in's node), and after an import lands what a plain
  open would not (`ptk.SceneLanding`).

## The decisions

- **The file is what crosses, read as text.** An FBX or a USD between the two applications has no word for a rig, a
  construction input or most settings, so what it drops has to be patched back by a tool on the other side. A `.ma`
  states everything Maya knows, and a file read directly needs no Maya to be installed.
- **The other application's shape, not a picture of the source's.** A joint becomes a bone pointed at its child because
  that is what a person rigging in Blender would have, though Maya's joints point nowhere. What makes the two differ is
  worked out by rule both ways, so a rig made in Blender and one that came from Maya are the same to a user.
- **Nothing remembers the trip.** Keeping the source's own copy, ids or a list of what landed would bring a scene home
  intact while hiding every gap in the mapping, and would break on the first edit or the first file of another's making.
  A mark is written only where the rule alone would land a thing otherwise, which is found by trying the rule.
- **What a tool records is the scene's own node too.** Shots, sounds, emissive groups and materials are written as the
  nodes and attributes Maya keeps them on, so a scene opened in a plain Maya has them, and the note at a file's head says
  only where it came from. A note of another version costs nothing but itself: it never refuses a file.
- **A material is the shader the file holds.** A Principled BSDF is a Standard Surface, and one that came from another
  shader says which. A shader that needs a plug-in is built only where that is said, or a person asks for it.
- **Settings are found, not listed.** Which attributes a node has is asked of Blender's own property declarations, and of a
  snapshot of Maya's node types (`node_types.json.gz`, which mayatk's `_node_type_table.py` takes). A new version of Maya, or
  a renderer's plug-in, needs the snapshot taken again, and no change of code.
- **A formula of Maya's that Blender has no part for is a node group.** It is built of stock nodes from the formula's own
  parts, plays with no Python and no add-on, and its inputs carry Maya's names. A driver holds what fits its 256
  characters; no Python is ever written into a `.blend`.
- **Values that play are replayed, not baked.** A light's strength, a lens or a material's number is a formula of keyed
  values. The keys behind it are carried through that formula at their own times (`MaReplay`), so what a person keyed at
  two frames has two keys on the other side.
- **A setting that plays is said, or its constraint is refused by its name.** What keys or a wire play of a constraint is a
  plug of the node, live wherever Blender has an exact form of it: an offset as the channels of a hidden Empty that stands off
  what is followed, or the turns of a Transformation after an aim; what an aim goes by as inputs of its *Aim Space*. How up is
  found and how turns mix have none, nor has a rest pose, which in Blender is the node's own channels, whose keys would come home
  as its own. One table (`MaRigReading.SETTINGS`) holds them all. It is never left to a build's own check, which looks at a few
  frames and lets a little pass.
- **What sets a limit costs the limit alone.** Its record is a part of a rig apart from what stands the nodes it goes by, so a bound that
  cannot cross is keyed, and the constraint beside it stays live.
- **A scene that plays is measured at one frame, which its content picks.** Its first. Where the size of something is next to
  nothing there, under a tenth of the largest it comes to along any axis (`MaEval.SIZED`), it is the first frame at which the
  fewest are so (`MaEval.measured_at`): under such a size nothing has a place of its own to be told by. Reader and writer both ask
  it, so a scene says one thing of itself whatever frame it was sent at: measured where it stood, a limb came home as long as its
  goal had pulled it there. The frame it was saved at is the person's, and returns as that.
- **One frame for all of it, not one for each thing.** What holds between two things (a constraint, a skin, an IK and its goal) is
  told of a moment at which both stand. Nor is it the first frame whatever is there, with a size read from its keys: both
  applications play that size themselves, so it would have to be laid over in each while a rig is built. The rule has one cost.
  Code that is right only at a scene's first frame (two copies that still coincide, a layer that adds nothing yet) looks right until
  something pops in. So try a change of what is measured with another frame forced on the test scenes too, their middle or their
  last: what then differs is a fault of that code, not of the rule.
- **What a rig plays is not worked out first.** A node its rig drives lands standing as at that frame, and the rig is built over it
  and measured there. Only what a build refuses, or its check takes back, is keyed as the rig plays it, before what follows it is measured (`MaNodes.standing`, `play_solves`). So reading a rig costs its
  records, not its frames times its channels.
- **A record is taken back alone.** Each edit of a build is told as it is made, with its way back (`_rig_graph_undo.py`; a `.ma`
  tells it by its text, `ma_history.py`), so one that does not play as its source is undone while the others stay.
- **What is asked of a scene costs what it is asked of.** While a rig is built, a place is read by one door
  (`RigGraphBuilder._where_now`): what a build touches is noted (`_places_known.py`), and a read evaluates only where something built
  since is among what it stands by. So no record says what it moved, and none reads a place from before. One thing is worked out in
  a scene that holds it alone (`CoreUtils.scene_apart`), shown there though it is hidden, for Blender works out nothing of what is not
  shown; what a driver ties to the scene it is in stays there. Over a run of frames the whole scene is evaluated once a frame, a
  check's own frames too (`RigGraphBuilder.playing`): an object Blender has to evaluate more than once before its drivers settle
  is so in a scene apart (`CoreUtils.frames_played`).
- **Light is stated in physical terms.** Both applications' lights go through one statement in UsdLux's terms, with each
  one's measured factors (`light_factors.json`), so a light looks alike and its settings are the reader's own.

## Known limits of the design

- The rig builders are large classes of mixins. Of the rules that turn a frame between the two applications, the up axis
  and the unit are one declaration (`ptk.SceneCrossing`), so are a bone's axes against its joint's
  (`NodeUtils.joint_turn`) and the axes a channel moves along (`RigUtils.channel_axes`); the point a node turns about and
  its rotate order have their halves in two modules.

## Links

- [The mapping](../reference/formats/scene_conversion.md): what each thing becomes, the marks, and the known issues.
- [The converter's rules](../../pythontk/file_utils/ma_file/AGENTS.md): how a mapping is added and proven.
- [The transfer's rules](../../pythontk/core_utils/handoff/AGENTS.md): the document and the landing order around it.
